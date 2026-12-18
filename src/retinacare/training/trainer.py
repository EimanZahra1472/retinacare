"""Training loop driven by one YAML config.

Features needed for free Colab:
- mixed precision (AMP) on GPU;
- after EVERY epoch, `checkpoints/last.pt` holds model, optimizer, scheduler,
  scaler, epoch, history, RNG states and early-stopping state, written
  atomically to the run folder (on Drive);
- re-running the same command resumes from `last.pt`; a run whose
  `status.json` says finished is skipped.

Stages (DenseNet only): first `freeze.epochs` epochs train only the new
classifier head with the backbone frozen (and its BatchNorm in eval mode, so
running statistics stay at their ImageNet values); then everything is
fine-tuned at a lower learning rate with weight decay, ReduceLROnPlateau on
the validation metric, and early stopping. The baseline (E0) has one stage:
plain Adam, lr 1e-3, no weight decay, no scheduler, all epochs run.

Only train and val splits are loaded here. Model selection: best validation
macro PR-AUC (labels with >= 1 val positive).
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ..data.dataset import FundusDataset, read_label_info
from ..evaluation.metrics import per_label_metrics, selection_metric, sigmoid, summarize
from ..losses import build_loss
from ..models import build_model
from ..utils import atomic_torch_save, env_info, git_info, nan_to_none, set_seed, write_json


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _stage(cfg: dict, epoch: int) -> str:
    return "head" if epoch < cfg.get("freeze", {}).get("epochs", 0) else "full"


def _make_optimizer(cfg: dict, model: torch.nn.Module, stage: str) -> torch.optim.Optimizer:
    opt = cfg["optim"]
    if stage == "head":
        for p in model.backbone_parameters():
            p.requires_grad = False
        params = list(model.head_parameters())
        lr = float(cfg["freeze"]["lr"])
    else:
        for p in model.parameters():
            p.requires_grad = True
        params = list(model.parameters())
        lr = float(opt["lr"])
    wd = float(opt.get("weight_decay", 0.0))
    if opt["name"] == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if opt["name"] == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(opt["name"])


def _make_scheduler(cfg: dict, optimizer, stage: str):
    sch = cfg.get("scheduler") or {"name": "none"}
    if stage == "head" or sch["name"] == "none":
        return None
    if sch["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=float(sch["factor"]), patience=int(sch["patience"]))
    raise ValueError(sch["name"])


@torch.no_grad()
def predict_logits(model, loader, device, amp: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, labels, rows = [], [], []
    for x, y, r in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        logits.append(out.float().cpu().numpy())
        labels.append(y.numpy())
        rows.append(r.numpy())
    return np.concatenate(logits), np.concatenate(labels).astype(np.int64), np.concatenate(rows)


def train(cfg: dict, data_root: str | Path, runs_root: str | Path, device_name: str | None = None,
          max_train_samples: int | None = None, max_val_samples: int | None = None,
          max_epochs: int | None = None, num_workers: int | None = None) -> Path:
    run_id = cfg["run_id"]
    run_dir = Path(runs_root) / run_id
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("finished"):
        print(f"[{run_id}] already finished, skipping. Delete {status_path} to retrain.")
        return run_dir

    smoke = bool(cfg.get("smoke", False))
    epochs = int(max_epochs or cfg["epochs"])
    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    nw = int(num_workers if num_workers is not None else cfg["data"].get("num_workers", 2))

    labels = read_label_info(data_root)
    k = labels.num_labels
    train_ds = FundusDataset(data_root, "train", augment=bool(cfg["data"]["augment"]),
                             max_samples=max_train_samples)
    val_ds = FundusDataset(data_root, "val", augment=False, max_samples=max_val_samples)
    g = torch.Generator().manual_seed(seed)
    bs = int(cfg["data"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, generator=g,
                              pin_memory=device.type == "cuda", drop_last=False,
                              persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=nw,
                            pin_memory=device.type == "cuda", persistent_workers=nw > 0)

    model = build_model(cfg["model"]["name"], k, pretrained=bool(cfg["model"].get("pretrained", False)))
    model.to(device)
    criterion = build_loss(cfg["loss"], train_ds.labels).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # ---- run metadata (written once, kept on resume)
    meta_path = run_dir / "run_info.json"
    if not meta_path.exists():
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        write_json({"run_id": run_id, "smoke_test": smoke,
                    "note": "SMOKE TEST - pipeline check only, NOT a result" if smoke else "",
                    "seed": seed, "git": git_info(Path(__file__).resolve().parents[3]),
                    "env": env_info(), "device": str(device), "amp": amp,
                    "num_labels": k, "label_codes": labels.codes,
                    "n_train": len(train_ds), "n_val": len(val_ds),
                    "loss_pos_weight": getattr(criterion, "pos_weight", None).tolist()
                    if getattr(criterion, "pos_weight", None) is not None else None,
                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}, meta_path)

    # ---- resume
    start_epoch, history = 0, []
    best_metric, best_epoch, bad_epochs = -math.inf, -1, 0
    stage = _stage(cfg, 0)
    optimizer = _make_optimizer(cfg, model, stage)
    scheduler = _make_scheduler(cfg, optimizer, stage)
    last_path = ckpt_dir / "last.pt"
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_epoch = ck["epoch"] + 1
        history = ck["history"]
        best_metric, best_epoch, bad_epochs = ck["best_metric"], ck["best_epoch"], ck["bad_epochs"]
        stage = _stage(cfg, start_epoch)
        optimizer = _make_optimizer(cfg, model, stage)
        scheduler = _make_scheduler(cfg, optimizer, stage)
        if ck["stage"] == stage:  # optimizer state belongs to the same stage
            optimizer.load_state_dict(ck["optimizer"])
            if scheduler is not None and ck["scheduler"] is not None:
                scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        g.set_state(ck["rng"]["loader"])
        print(f"[{run_id}] resumed at epoch {start_epoch} (best {best_metric:.4f} @ {best_epoch})")

    patience = (cfg.get("early_stopping") or {}).get("patience")
    for epoch in range(start_epoch, epochs):
        new_stage = _stage(cfg, epoch)
        if new_stage != stage:  # head -> full: unfreeze, fresh optimizer at the fine-tune lr
            stage = new_stage
            optimizer = _make_optimizer(cfg, model, stage)
            scheduler = _make_scheduler(cfg, optimizer, stage)
        t0 = time.time()
        model.train()
        if stage == "head":
            model.features.eval()  # keep ImageNet BatchNorm statistics while frozen
        total, n_seen = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)  # loss in float32 for stability
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * x.size(0)
            n_seen += x.size(0)
        train_loss = total / max(n_seen, 1)

        val_logits, val_y, val_rows = predict_logits(model, val_loader, device, amp)
        with torch.no_grad():
            val_loss = float(criterion(torch.from_numpy(val_logits).to(device),
                                       torch.from_numpy(val_y).float().to(device)).item())
        val_scores = sigmoid(val_logits)
        sel, n_sel = selection_metric(val_y, val_scores)
        summ = summarize(val_y, val_scores, 0.5)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(sel)
        improved = sel > best_metric
        if improved:
            best_metric, best_epoch, bad_epochs = sel, epoch, 0
            atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "val_macro_pr_auc": sel,
                               "config": cfg, "label_codes": labels.codes}, ckpt_dir / "best.pt")
            np.savez(run_dir / "val_predictions.npz", logits=val_logits, labels=val_y, rows=val_rows,
                     epoch=epoch)
        elif stage == "full":
            bad_epochs += 1
        row = {"epoch": epoch, "stage": stage, "lr": lr_now, "train_loss": train_loss,
               "val_loss": val_loss, "val_macro_pr_auc": sel, "val_macro_pr_auc_n_labels": n_sel,
               "val_macro_roc_auc": summ["macro_roc_auc_all"], "val_macro_f1@0.5": summ["macro_f1_all"],
               "val_micro_f1@0.5": summ["micro_f1"], "seconds": round(time.time() - t0, 1),
               "is_best": improved}
        history.append(nan_to_none(row))
        print(f"[{run_id}] ep {epoch:02d} {stage:4s} lr {lr_now:.1e} train {train_loss:.4f} "
              f"val {val_loss:.4f} PR-AUC {sel:.4f} ({n_sel} labels) {'*' if improved else ''} "
              f"{row['seconds']}s", flush=True)

        atomic_torch_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(), "epoch": epoch, "stage": stage, "history": history,
            "best_metric": best_metric, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(), "loader": g.get_state()},
        }, last_path)
        write_json(history, run_dir / "history.json")

        if patience is not None and stage == "full" and bad_epochs >= int(patience):
            print(f"[{run_id}] early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # ---- final validation metrics of the selected (best) checkpoint at threshold 0.5
    vp = np.load(run_dir / "val_predictions.npz")
    vscores = sigmoid(vp["logits"])
    per_label_metrics(vp["labels"], vscores, 0.5, labels.codes).to_csv(
        run_dir / "val_per_label@0.5.csv", index=False)
    write_json(nan_to_none({"run_id": run_id, "smoke_test": smoke, "split": "val",
                            "best_epoch": int(vp["epoch"]), "selection_metric": "val macro PR-AUC",
                            "val_macro_pr_auc": best_metric,
                            "summary@0.5": summarize(vp["labels"], vscores, 0.5)}),
               run_dir / "val_metrics.json")
    write_json({"finished": True, "best_epoch": best_epoch, "best_val_macro_pr_auc": best_metric,
                "epochs_run": len(history), "smoke_test": smoke,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, status_path)
    print(f"[{run_id}] done. best val macro PR-AUC {best_metric:.4f} at epoch {best_epoch}")
    return run_dir
