"""End-to-end check of scripts/evaluate_test.py on a SYNTHETIC dataset.

The real test split is never touched here: a tiny fake MedIMeta-style folder
(random images, random labels) is built in a temp dir. Git checks are replaced
by stand-ins so the guards can be exercised without a repository.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from retinacare.models import build_model

ROOT = Path(__file__).resolve().parents[1]
K = 4


def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_test", ROOT / "scripts" / "evaluate_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_fake_dataset(root: Path, n_per_split=(12, 8, 10)) -> None:
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    (root / "splits").mkdir()
    (root / "task_labels").mkdir()
    yaml.safe_dump({"tasks": [{"task_name": "disease labels",
                               "labels": {i: c for i, c in enumerate(["DR", "MH", "ODC", "TSLN"])}}]},
                   open(root / "info.yaml", "w"))
    paths, i = [], 0
    for split, n in zip(("train", "val", "test"), n_per_split):
        sp = []
        for _ in range(n):
            p = f"images/{i:06d}.tiff"
            Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(root / p)
            sp.append(p)
            paths.append(p)
            i += 1
        (root / "splits" / f"{split}.txt").write_text("\n".join(sp))
    (root / "annotations.csv").write_text("filepath\n" + "\n".join(paths))
    y = (rng.random((len(paths), K)) < 0.35).astype(np.int64)
    np.save(root / "task_labels" / "disease labels.npy", y)


FIVE = ["E0_baseline_cnn", "E1_densenet_bce", "E2_densenet_aug_bce", "E3_densenet_weighted_bce",
        "E4_densenet_focal"]


def build_setup(tmp_path, monkeypatch, baseline, final, others):
    data = tmp_path / "fundus"
    make_fake_dataset(data)
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "results" / "thresholds").mkdir(parents=True)
    runs = tmp_path / "runs"
    torch.manual_seed(0)
    for rid in dict.fromkeys([baseline, final, *others]):
        ck = runs / rid / "checkpoints" / "best.pt"
        ck.parent.mkdir(parents=True)
        torch.save({"model": build_model("baseline_cnn", K).state_dict(),
                    "config": {"model": {"name": "baseline_cnn"}}}, ck)
        sha = hashlib.sha256(ck.read_bytes()).hexdigest()
        json.dump({"labels": [{"index": j, "threshold": 0.5} for j in range(K)], "checkpoint_sha256": sha},
                  open(repo / "results" / "thresholds" / f"{rid}.json", "w"))
    frozen = {"frozen": True, "baseline_run_id": baseline, "final_run_id": final,
              "other_run_ids": list(others), "min_support": 1, "bootstrap": {"n_boot": 20, "seed": 0}}
    yaml.safe_dump(frozen, open(repo / "configs" / "frozen.yaml", "w"))

    mod = load_script()
    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "require_committed", lambda rel: None)
    monkeypatch.setattr(mod, "git", lambda *a: "")
    out = tmp_path / "out"
    argv = ["evaluate_test.py", "--data-root", str(data), "--runs-root", str(runs), "--out", str(out),
            "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    return mod, repo, runs, out


@pytest.fixture
def setup(tmp_path, monkeypatch):
    return build_setup(tmp_path, monkeypatch, "E0_baseline_cnn", "E9_fake_final", [])


def test_all_five_runs_evaluated_with_paired_cis_against_baseline(tmp_path, monkeypatch):
    """The real plan: E3 final, E0 baseline, E1/E2/E4 as references; one test run covers all five."""
    mod, repo, runs, out = build_setup(tmp_path, monkeypatch, "E0_baseline_cnn", "E3_densenet_weighted_bce",
                                       ["E1_densenet_bce", "E2_densenet_aug_bce", "E4_densenet_focal"])
    mod.main()
    m = json.loads((out / "test_metrics.json").read_text())
    assert set(m["models"]) == set(FIVE)
    assert set(m["bootstrap"]["models"]) == set(FIVE)
    for rid in FIVE[1:]:
        d = m["bootstrap"]["differences"][f"{rid} - E0_baseline_cnn"]
        assert {"macro_pr_auc_supported", "sample_f1"} <= set(d)
    assert len(m["bootstrap"]["differences"]) == 4
    for rid in FIVE:
        assert (out / f"{rid}_per_label.csv").exists() and (out / f"{rid}_summary.json").exists()


def test_committed_frozen_plan_covers_all_five_runs():
    """configs/frozen.yaml as committed: E3 final, E0 baseline, the rest as references."""
    fz = yaml.safe_load(open(ROOT / "configs" / "frozen.yaml"))
    if not fz.get("frozen"):
        pytest.skip("not frozen yet")
    assert fz["baseline_run_id"] == "E0_baseline_cnn" and fz["final_run_id"] == "E3_densenet_weighted_bce"
    assert set([fz["baseline_run_id"], fz["final_run_id"], *fz["other_run_ids"]]) == set(FIVE)
    for rid in FIVE:
        th = json.loads((ROOT / "results" / "thresholds" / f"{rid}.json").read_text())
        assert th["source"] == "validation split only"


def test_full_run_writes_everything_and_refuses_second_run(setup):
    mod, repo, runs, out = setup
    mod.main()
    m = json.loads((out / "test_metrics.json").read_text())
    assert m["n_images"] == 10 and m["evaluated_once"]
    for rid in ("E0_baseline_cnn", "E9_fake_final"):
        ml = m["models"][rid]["multilabel"]
        assert set(ml) >= {"example_based", "by_true_count", "count_confusion", "multi_label_recovery",
                           "cooccurrence"}
        assert (out / f"{rid}_count_confusion.csv").exists()
        assert (out / f"{rid}_test_predictions.npz").exists()
    assert "E9_fake_final - E0_baseline_cnn" in m["bootstrap"]["differences"]
    assert "sample_f1" in m["bootstrap"]["models"]["E0_baseline_cnn"]
    assert (out / "fig_per_label_f1_E0_vs_final.png").exists()
    with pytest.raises(SystemExit, match="already been evaluated"):
        mod.main()


def test_refuses_when_not_frozen(setup):
    mod, repo, runs, out = setup
    fz = yaml.safe_load(open(repo / "configs" / "frozen.yaml"))
    fz["frozen"] = False
    yaml.safe_dump(fz, open(repo / "configs" / "frozen.yaml", "w"))
    with pytest.raises(SystemExit, match="frozen"):
        mod.main()
    assert not out.exists()


def test_refuses_checkpoint_that_thresholds_were_not_tuned_for(setup):
    mod, repo, runs, out = setup
    ck = runs / "E9_fake_final" / "checkpoints" / "best.pt"
    torch.save({"model": build_model("baseline_cnn", K).state_dict(),
                "config": {"model": {"name": "baseline_cnn"}}, "changed": True}, ck)
    with pytest.raises(SystemExit, match="not the checkpoint"):
        mod.main()
    assert not out.exists()
