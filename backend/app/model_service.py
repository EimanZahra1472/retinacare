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
from retinacare.explain.gradcam import GradCAM, overlay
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
        frozen_path = self.s.repo / "configs" / "frozen.yaml"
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
        return ModelStatus(
            True, "", run_id, source, is_final, smoke, arch, int(ck.get("epoch", -1)),
            float(ck["val_macro_pr_auc"]) if "val_macro_pr_auc" in ck else None,
            f"per-label F1-optimal on validation if >= {th['min_val_positives']} val positives, "
            f"otherwise one shared threshold ({th['shared_threshold']:.2f})",
            [{"code": c, "name": full_name(c), "threshold": float(t), "val_support": int(r["val_support"]),
              "threshold_kind": r["kind"]} for c, t, r in zip(self.codes, self.thresholds, rows)],
        )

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

    def gradcam_png(self, data: bytes, code: str) -> tuple[bytes, float]:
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
        Image.fromarray(overlay(img, cam)).save(buf, format="PNG")
        return buf.getvalue(), float(1 / (1 + np.exp(-logit)))
