"""Sanity check: can the model drive the loss on ONE small training batch to ~0?

If a model cannot memorise 8-16 images, something is wrong in the pipeline
(labels misaligned, loss on wrong tensor, frozen parameters, lr bug). This is
a check, not a result.

  python scripts/overfit_batch.py --data-root data/fundus --model baseline_cnn
"""
from __future__ import annotations

import argparse

import torch
from torch import nn

from retinacare.data.dataset import FundusDataset, read_label_info
from retinacare.models import build_model
from retinacare.utils import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", default="baseline_cnn", choices=["baseline_cnn", "densenet121"])
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    set_seed(0)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    k = read_label_info(args.data_root).num_labels
    ds = FundusDataset(args.data_root, "train", augment=False, max_samples=args.batch)
    x = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    y = torch.stack([ds[i][1] for i in range(len(ds))]).to(device)
    model = build_model(args.model, k, pretrained=args.pretrained).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    first = None
    for step in range(args.steps):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
        if step % max(args.steps // 10, 1) == 0 or step == args.steps - 1:
            print(f"step {step:4d} loss {loss.item():.5f}", flush=True)
    model.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(model(x)) >= 0.5).float()
    acc = (pred == y).float().mean().item()
    exact = (pred == y).all(dim=1).float().mean().item()
    print(f"\n{args.model}: loss {first:.4f} -> {loss.item():.5f}; element accuracy {acc:.3f}; "
          f"exact-match {exact:.3f} on {len(ds)} images")
    print("PASS" if loss.item() < 0.05 * first else "FAIL: loss did not drop by 95%")


if __name__ == "__main__":
    main()
