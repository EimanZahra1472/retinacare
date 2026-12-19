"""Backend API tests. The 'trained model' here is a randomly initialised baseline CNN in a temp
folder: it checks the plumbing only and never appears in the real app."""
import hashlib
import io
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from retinacare.models import build_model

CODES = ["DR", "MH", "ODC"]


def make_run(runs, results, run_id, smoke=False, sha_ok=True):
    d = runs / run_id
    (d / "checkpoints").mkdir(parents=True)
    torch.manual_seed(0)
    ck = d / "checkpoints" / "best.pt"
    torch.save({"model": build_model("baseline_cnn", len(CODES)).state_dict(), "epoch": 3,
                "val_macro_pr_auc": 0.5, "config": {"model": {"name": "baseline_cnn"}},
                "label_codes": CODES}, ck)
    (d / "run_info.json").write_text(json.dumps({"smoke_test": smoke}))
    sha = hashlib.sha256(ck.read_bytes()).hexdigest() if sha_ok else "0" * 64
    (results / "thresholds").mkdir(parents=True, exist_ok=True)
    (results / "thresholds" / f"{run_id}.json").write_text(json.dumps({
        "checkpoint_sha256": sha, "min_val_positives": 5, "shared_threshold": 0.3,
        "labels": [{"index": i, "label": c, "threshold": 0.5, "val_support": 10, "kind": "per_label"}
                   for i, c in enumerate(CODES)]}))


def png_bytes(size=(300, 200)):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (*size[::-1], 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch):
    runs, results = tmp_path / "runs", tmp_path / "results"
    runs.mkdir()
    results.mkdir()
    monkeypatch.setenv("RETINACARE_RUNS_ROOT", str(runs))
    monkeypatch.setenv("RETINACARE_RESULTS_ROOT", str(results))
    monkeypatch.setenv("RETINACARE_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setenv("RETINACARE_FROZEN", str(tmp_path / "frozen.yaml"))   # not the repo's real file
    monkeypatch.delenv("RETINACARE_RUN", raising=False)
    monkeypatch.delenv("RETINACARE_ALLOW_SMOKE", raising=False)
    return runs, results, monkeypatch


def client():
    from backend.app.main import app
    return TestClient(app)


def test_not_available_until_a_model_is_selected(env):
    with client() as c:
        st = c.get("/api/model").json()
        assert st["available"] is False and "no trained model" in st["reason"].lower()
        r = c.post("/api/analyze", files={"file": ("a.png", png_bytes(), "image/png")})
        assert r.status_code == 503 and r.json()["detail"]["available"] is False
        perf = c.get("/api/performance").json()
        assert perf["validation"] is None and perf["test"] is None


def test_analyze_gradcam_report_history(env):
    runs, results, mp = env
    make_run(runs, results, "E1_fake")
    mp.setenv("RETINACARE_RUN", "E1_fake")
    with client() as c:
        st = c.get("/api/model").json()
        assert st["available"] and st["run_id"] == "E1_fake" and st["is_frozen_final"] is False
        assert st["interim"] is True   # real run, not the frozen final model
        assert [l["code"] for l in st["labels"]] == CODES
        r = c.post("/api/analyze", files={"file": ("eye.png", png_bytes(), "image/png")})
        assert r.status_code == 200, r.text
        a = r.json()
        assert len(a["results"]) == 3 and "Not a diagnosis" in a["disclaimer"]
        for x in a["results"]:
            assert 0 <= x["score"] <= 1 and x["above_threshold"] == (x["score"] >= x["threshold"])
        img = c.get(f"/api/analyses/{a['id']}/image")
        assert Image.open(io.BytesIO(img.content)).size == (224, 224)
        g = c.get(f"/api/analyses/{a['id']}/gradcam/DR")
        assert g.status_code == 200 and g.headers["content-type"] == "image/png"
        assert abs(float(g.headers["x-model-score"]) - a["results"][0]["score"]) < 1e-4
        h = c.get(f"/api/analyses/{a['id']}/gradcam/DR?layer=heat")
        assert h.status_code == 200 and Image.open(io.BytesIO(h.content)).size == (224, 224)
        assert h.headers["x-model-score"] == g.headers["x-model-score"] and h.content != g.content
        assert c.get(f"/api/analyses/{a['id']}/gradcam/XYZ").status_code == 404
        rep = c.get(f"/api/analyses/{a['id']}/report").text
        assert "Academic and educational use only. Not a diagnosis." in rep and "E1_fake" in rep
        assert "interim model" in rep
        hist = c.get("/api/analyses").json()
        assert len(hist) == 1 and hist[0]["id"] == a["id"]
        assert c.delete(f"/api/analyses/{a['id']}").status_code == 200
        assert c.get("/api/analyses").json() == []


def test_rejects_non_image_and_wrong_type(env):
    runs, results, mp = env
    make_run(runs, results, "E1_fake")
    mp.setenv("RETINACARE_RUN", "E1_fake")
    with client() as c:
        assert c.post("/api/analyze", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
        assert c.post("/api/analyze", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400


def test_smoke_run_refused_unless_allowed_and_then_flagged(env):
    runs, results, mp = env
    make_run(runs, results, "smoke_x", smoke=True)
    mp.setenv("RETINACARE_RUN", "smoke_x")
    with client() as c:
        assert c.get("/api/model").json()["available"] is False
    mp.setenv("RETINACARE_ALLOW_SMOKE", "1")
    with client() as c:
        st = c.get("/api/model").json()
        assert st["available"] and st["smoke"] is True and st["interim"] is False
        a = c.post("/api/analyze", files={"file": ("e.png", png_bytes(), "image/png")}).json()
        assert a["smoke"] is True
        assert "SMOKE-TEST MODEL" in c.get(f"/api/analyses/{a['id']}/report").text


def test_thresholds_for_another_checkpoint_are_refused(env):
    runs, results, mp = env
    make_run(runs, results, "E1_fake", sha_ok=False)
    mp.setenv("RETINACARE_RUN", "E1_fake")
    with client() as c:
        st = c.get("/api/model").json()
        assert st["available"] is False and "different checkpoint" in st["reason"]


def test_figures_only_from_allowed_folders(env):
    runs, results, mp = env
    (results / "eda").mkdir()
    Image.new("RGB", (4, 4)).save(results / "eda" / "fig.png")
    (results / "secret.png").write_bytes(b"x")
    with client() as c:
        assert c.get("/api/figures/eda/fig.png").status_code == 200
        assert c.get("/api/figures/runs/fig.png").status_code == 404
        assert c.get("/api/figures/eda/..%2Fsecret.png").status_code == 404


def test_learning_center_has_six_sourced_articles(env):
    with client() as c:
        arts = c.get("/api/learn").json()
    assert len(arts) == 6
    for a in arts:
        assert a["sources"] and all(s["url"].startswith("https://") and s["accessed"] for s in a["sources"])
        text = " ".join(s["text"] for s in a["sections"]).lower()
        assert "not medical advice" in text


def test_sample_image_comes_from_train_split(env, monkeypatch, make_fake_dataset):
    runs, results, mp = env
    root = runs.parent / "fundus"
    make_fake_dataset(root)
    mp.setenv("RETINACARE_DATA", str(root))
    with client() as c:
        r = c.get("/api/dataset/sample-image")
        assert r.status_code == 200 and r.headers["x-split"] == "train"
    mp.setenv("RETINACARE_DATA", str(runs.parent / "missing"))
    with client() as c:
        assert c.get("/api/dataset/sample-image").status_code == 404


def test_try_a_sample_serves_listed_validation_images_only(env, make_fake_dataset):
    runs, results, mp = env
    root = runs.parent / "fundus"
    make_fake_dataset(root)
    val = (root / "splits" / "val.txt").read_text().split()
    test = (root / "splits" / "test.txt").read_text().split()
    listed = [{"kind": "a", "caption": "val image", "path": val[0], "filename": val[0].split("/")[-1], "true_labels": []},
              {"kind": "b", "caption": "test image", "path": test[0], "filename": test[0].split("/")[-1], "true_labels": []}]
    samples = runs.parent / "demo_samples.json"
    samples.write_text(json.dumps({"split": "val", "samples": listed}))
    mp.setenv("RETINACARE_DATA", str(root))
    mp.setenv("RETINACARE_SAMPLES", str(samples))
    with client() as c:
        names = [s["filename"] for s in c.get("/api/samples").json()]
        assert names == [listed[0]["filename"]]                     # the test image is dropped
        assert c.get(f"/api/samples/{listed[0]['filename']}/file").content == (root / val[0]).read_bytes()
        assert c.get(f"/api/samples/{listed[1]['filename']}/file").status_code == 404
        assert c.get(f"/api/samples/{listed[1]['filename']}/image").status_code == 404
        assert c.get("/api/samples/..%2Fsplits%2Fval.txt/file").status_code == 404
    samples.write_text(json.dumps({"split": "test", "samples": listed}))
    with client() as c:
        assert c.get("/api/samples").json() == []


def test_learning_center_images_are_training_images_with_their_dataset_labels(env, make_fake_dataset):
    runs, results, mp = env
    root = runs.parent / "fundus"
    make_fake_dataset(root)
    mp.setenv("RETINACARE_DATA", str(root))
    train = set((root / "splits" / "train.txt").read_text().split())
    codes = ["DR", "MH", "ODC", "TSLN"]
    y = np.load(root / "task_labels" / "disease labels.npy")
    rows = {p: i for i, p in enumerate((root / "annotations.csv").read_text().split()[1:])}
    with client() as c:
        arts = {a["id"]: a for a in c.get("/api/learn").json()}
        dr = arts["diabetic-retinopathy"]["image"]
        assert dr is not None and dr["split"] == "train" and "DR" in dr["labels"]
        p = "images/" + dr["filename"]
        assert p in train and dr["labels"] == [codes[j] for j in np.flatnonzero(y[rows[p]])]
        assert c.get("/api/learn/diabetic-retinopathy/image").status_code == 200
        assert arts["macular-hole"]["image"] is None                     # MHL is not in the fake dataset
        assert c.get("/api/learn/macular-hole/image").status_code == 404
        assert all(len(a["key_points"]) == 3 for a in arts.values())


def test_committed_demo_samples_are_validation_images():
    from pathlib import Path
    d = json.loads((Path(__file__).resolve().parents[1] / "configs" / "demo_samples.json").read_text(encoding="utf-8"))
    assert d["split"] == "val" and 4 <= len(d["samples"]) <= 6
    assert any(s["kind"] == "missed" for s in d["samples"])
    data = Path(__file__).resolve().parents[1] / "data" / "fundus" / "splits"
    if data.is_dir():
        val = set((data / "val.txt").read_text().split())
        assert all(s["path"] in val for s in d["samples"])


def test_model_status_reads_saved_scores_and_training_date(env):
    runs, results, mp = env
    make_run(runs, results, "E1_fake")
    (runs / "E1_fake" / "status.json").write_text(json.dumps({"finished": True, "finished_at": "2026-12-19 10:00:00"}))
    (results / "val").mkdir()
    (results / "val" / "val_comparison.json").write_text(json.dumps({"runs": [{
        "run_id": "E1_fake", "val_macro_pr_auc_all": 0.4, "n_labels_all": 39,
        "val_macro_f1_supported": 0.3, "val_sample_f1": 0.5}]}))
    mp.setenv("RETINACARE_RUN", "E1_fake")
    with client() as c:
        st = c.get("/api/model").json()
    assert st["trained_at"] == "2026-12-19 10:00:00"
    assert st["val_scores"]["macro_pr_auc"] == 0.4 and st["test_scores"] is None


def test_frozen_final_model_is_served_as_final_not_interim(env, tmp_path):
    runs, results, mp = env
    make_run(runs, results, "E3_fake")
    (tmp_path / "frozen.yaml").write_text("frozen: true\nfinal_run_id: E3_fake\n")
    with client() as c:
        st = c.get("/api/model").json()
        assert st["available"] and st["run_id"] == "E3_fake" and st["source"] == "configs/frozen.yaml"
        assert st["is_frozen_final"] is True and st["interim"] is False


def test_report_notes_a_gradcam_for_a_label_below_its_threshold():
    from backend.app import report
    res = [{"code": "DR", "name": "Diabetic retinopathy", "score": 0.2, "threshold": 0.66, "above_threshold": False}]
    a = {"id": "x", "created": "2026-12-19", "filename": "f.png", "run_id": "E3", "smoke": False, "results": res}
    st = {"labels": [], "is_frozen_final": True}
    png = b"fake image bytes"
    assert report.BELOW_NOTE in report.render(a, st, png, ("DR", png))
    res[0].update(score=0.9, above_threshold=True)
    assert report.BELOW_NOTE not in report.render(a, st, png, ("DR", png))
