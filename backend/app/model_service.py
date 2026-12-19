"""Loads the served model once and answers predictions and Grad-CAM requests.

Preprocessing is `retinacare.data.preprocessing.preprocess_image`, the same function the
evaluation uses, so served scores match evaluated ones for the same image. Decision thresholds
come from results/thresholds/<run_id>.json (tuned on the validation split only).
"""
from __future__ import annotations

import hashlib
import io
import json
import threading
from dataclasses import dataclass, field

import numpy as np
import torch
import yaml
from PIL import Image

from retinacare.data.labels import full_name
from retinacare.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, preprocess_image, to_model_pil
from retinacare.explain.gradcam import GradCAM, heatmap_rgb, overlay
from retinacare.models import build_model

from .settings import Settings


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ModelStatus:
    available: bool
    reason: str = ""
    run_id: str | None = None
    source: str | None = None            # "RETINACARE_RUN" or "configs/frozen.yaml"
    is_frozen_final: bool = False
    smoke: bool = False
    architecture: str | None = None
    best_epoch: int | None = None
    val_macro_pr_auc: float | None = None
    threshold_rule: str | None = None
    labels: list[dict] = field(default_factory=list)
    trained_at: str | None = None        # status.json "finished_at" of the training run
    val_scores: dict | None = None       # from results/val/val_comparison.json (validation split)
    test_scores: dict | None = None      # from results/test/test_metrics.json (test split), if evaluated
    interim: bool = False                # a real trained model served before the final choice is frozen


class ModelService:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.model = None
        self.codes: list[str] = []
        self.thresholds: np.ndarray | None = None
        self.lock = threading.Lock()      # Grad-CAM hooks and autograd are not re-entrant
        self.status = self._load()

    # ------------------------------------------------------------------ loading
    def _choose_run(self) -> tuple[str | None, str | None, bool]:
        frozen_path = self.s.frozen_path
        fz = yaml.safe_load(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else {}
        final = fz.get("final_run_id") if fz.get("frozen") else None
        if self.s.run_override:
            return self.s.run_override, "RETINACARE_RUN", self.s.run_override == final
        if final:
            return final, "configs/frozen.yaml", True
        return None, None, False

    def _load(self) -> ModelStatus:
        run_id, source, is_final = self._choose_run()
        if run_id is None:
            return ModelStatus(False, "No trained model selected yet. The final model is chosen on "
                                      "validation results after training (configs/frozen.yaml).")
        run_dir = self.s.runs_root / run_id
        ckpt = run_dir / "checkpoints" / "best.pt"
        info_path = run_dir / "run_info.json"
        th_path = self.s.results_root / "thresholds" / f"{run_id}.json"
        if not ckpt.exists():
            return ModelStatus(False, f"Model {run_id} has no trained checkpoint yet.", run_id, source)
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        smoke = bool(info.get("smoke_test")) or run_id.startswith("smoke")
        if smoke and not self.s.allow_smoke:
            return ModelStatus(False, f"{run_id} is a smoke test, never served as a model.", run_id, source)
        if not th_path.exists():
            return ModelStatus(False, f"Thresholds for {run_id} not computed yet "
                                      "(run scripts/evaluate_val.py).", run_id, source, smoke=smoke)
        th = json.loads(th_path.read_text())
        if th.get("checkpoint_sha256") != _sha256(ckpt):
            return ModelStatus(False, f"Thresholds for {run_id} belong to a different checkpoint; "
                                      "re-run scripts/evaluate_val.py.", run_id, source, smoke=smoke)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.codes = list(ck["label_codes"])
        arch = ck["config"]["model"]["name"]
        model = build_model(arch, len(self.codes), pretrained=False)
        model.load_state_dict(ck["model"])
        self.model = model.eval()
        rows = sorted(th["labels"], key=lambda r: r["index"])
        if [r["label"] for r in rows] != self.codes:
            return ModelStatus(False, "Threshold labels do not match the model's labels.", run_id, source)
        self.thresholds = np.array([r["threshold"] for r in rows], dtype=np.float64)
        status_path = run_dir / "status.json"
        trained_at = json.loads(status_path.read_text()).get("finished_at") if status_path.exists() else None
        return ModelStatus(
            True, "", run_id, source, is_final, smoke, arch, int(ck.get("epoch", -1)),
            float(ck["val_macro_pr_auc"]) if "val_macro_pr_auc" in ck else None,
            f"per-label F1-optimal on validation if >= {th['min_val_positives']} val positives, "
            f"otherwise one shared threshold ({th['shared_threshold']:.2f})",
            [{"code": c, "name": full_name(c), "threshold": float(t), "val_support": int(r["val_support"]),
              "threshold_kind": r["kind"]} for c, t, r in zip(self.codes, self.thresholds, rows)],
            trained_at, *self._saved_scores(run_id), interim=not is_final and not smoke,
        )

    def _saved_scores(self, run_id: str) -> tuple[dict | None, dict | None]:
        """Scores written by the evaluation scripts; nothing is computed here."""
        val = test = None
        vp = self.s.results_root / "val" / "val_comparison.json"
        if vp.exists():
            row = next((r for r in json.loads(vp.read_text())["runs"] if r["run_id"] == run_id), None)
            if row:
                val = {"macro_pr_auc": row["val_macro_pr_auc_all"], "n_labels": row["n_labels_all"],
                       "macro_f1_supported": row["val_macro_f1_supported"], "sample_f1": row["val_sample_f1"]}
        tp = self.s.results_root / "test" / "test_metrics.json"
        if tp.exists():
            m = json.loads(tp.read_text())["models"].get(run_id)
            if m:
                lw, ex = m["label_wise"], m["multilabel"]["example_based"]
                test = {"macro_pr_auc": lw.get("macro_pr_auc_all"), "n_labels_all": lw.get("macro_pr_auc_all_n"),
                        "macro_pr_auc_supported": lw["macro_pr_auc_supported"],
                        "n_labels": lw["macro_pr_auc_supported_n"],
                        "macro_f1_supported": lw["macro_f1_supported"], "sample_f1": ex["sample_f1"]}
        return val, test

    # ------------------------------------------------------------------ inference
    def model_input_image(self, data: bytes) -> Image.Image:
        """The 224x224 RGB image the model actually sees (crop + resize), for display."""
        return to_model_pil(data)

    def predict(self, data: bytes) -> list[dict]:
        if not self.status.available:
            raise RuntimeError(self.status.reason)
        x = preprocess_image(data)[None]
        with self.lock, torch.no_grad():
            scores = torch.sigmoid(self.model(x))[0].numpy().astype(np.float64)
        return [{"code": c, "name": full_name(c), "score": float(s), "threshold": float(t),
                 "above_threshold": bool(s >= t)}
                for c, s, t in zip(self.codes, scores, self.thresholds)]

    def gradcam_png(self, data: bytes, code: str, heat_only: bool = False) -> tuple[bytes, float]:
        """Grad-CAM overlay (default), or with heat_only the colour map alone for client-side blending."""
        if not self.status.available:
            raise RuntimeError(self.status.reason)
        if code not in self.codes:
            raise KeyError(code)
        x = preprocess_image(data)[None]
        with self.lock:
            cam, logit = GradCAM(self.model)(x, self.codes.index(code))
        # display image = the same normalised tensor, un-normalised (exactly what the model saw)
        mean = np.array(IMAGENET_MEAN)[:, None, None]
        std = np.array(IMAGENET_STD)[:, None, None]
        img = ((x[0].numpy() * std + mean).clip(0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(heatmap_rgb(cam) if heat_only else overlay(img, cam)).save(buf, format="PNG")
        return buf.getvalue(), float(1 / (1 + np.exp(-logit)))
