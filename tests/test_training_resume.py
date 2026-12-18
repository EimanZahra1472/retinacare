"""Smoke test of checkpoint/resume on CPU with a tiny subset (not a result)."""
import json

from retinacare.training.trainer import train

CFG = {
    "run_id": "smoke_resume", "smoke": True, "seed": 0, "epochs": 3, "amp": False,
    "model": {"name": "baseline_cnn", "pretrained": False},
    "data": {"augment": False, "batch_size": 4, "num_workers": 0},
    "loss": {"name": "bce"},
    "optim": {"name": "adam", "lr": 0.001, "weight_decay": 0.0},
    "scheduler": {"name": "none"}, "early_stopping": None,
}


def test_resume_continues_and_finished_run_is_skipped(data_root, tmp_path):
    run_dir = train(CFG, data_root, tmp_path, device_name="cpu", max_train_samples=8,
                    max_val_samples=8, max_epochs=2, num_workers=0)
    # simulate a disconnect after epoch 2: run not finished
    (run_dir / "status.json").unlink()
    train(CFG, data_root, tmp_path, device_name="cpu", max_train_samples=8, max_val_samples=8,
          num_workers=0)
    hist = json.loads((run_dir / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [0, 1, 2]       # resumed at 2, did not restart
    status = json.loads((run_dir / "status.json").read_text())
    assert status["finished"] and status["smoke_test"]
    mtime = (run_dir / "history.json").stat().st_mtime
    train(CFG, data_root, tmp_path, device_name="cpu", max_train_samples=8, max_val_samples=8,
          num_workers=0)                                  # finished: skipped
    assert (run_dir / "history.json").stat().st_mtime == mtime
