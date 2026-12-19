"""Unpack a results zip downloaded from Colab into runs/ (laptop side).

  python scripts/import_runs.py path/to/retinacare_runs_YYYYMMDD_HHMM.zip

Safety:
- only members under runs/ are extracted; absolute paths and '..' are refused;
- a run folder that already exists locally with a finished status.json is not
  overwritten unless --overwrite is given (so a later, partial zip cannot
  silently replace a finished run);
- smoke-test runs (run ids smoke_*) are skipped: they are never results.
Prints a summary read from each imported status.json. Nothing is invented: a
run without status.json is reported as "not finished".
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def safe_member(name: str) -> PurePosixPath | None:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or len(p.parts) < 3 or p.parts[0] != "runs":
        return None
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    with zipfile.ZipFile(args.zip) as zf:
        by_run: dict[str, list[tuple[zipfile.ZipInfo, PurePosixPath]]] = {}
        refused = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = safe_member(info.filename)
            if p is None:
                refused.append(info.filename)
                continue
            by_run.setdefault(p.parts[1], []).append((info, p))
        if refused:
            print("refused (outside runs/ or unsafe path):", refused[:10], "..." if len(refused) > 10 else "")

        for run_id, members in sorted(by_run.items()):
            if run_id == "_logs":  # console logs of the training cells
                for info, p in members:
                    if p.name.startswith("smoke"):
                        continue
                    target = runs_root.joinpath(*p.parts[1:])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(info))
                print(f"{'_logs':28s} console logs imported")
                continue
            if run_id.startswith("smoke"):
                print(f"{run_id:28s} skipped (smoke test, never a result)")
                continue
            dest = runs_root / run_id
            st = dest / "status.json"
            if st.exists() and json.loads(st.read_text()).get("finished") and not args.overwrite:
                print(f"{run_id:28s} already finished locally, kept (use --overwrite to replace)")
                continue
            for info, p in members:
                target = runs_root.joinpath(*p.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    out.write(src.read())
            if st.exists():
                s = json.loads(st.read_text())
                print(f"{run_id:28s} imported: finished={s.get('finished')} best_epoch={s.get('best_epoch')} "
                      f"val_macro_PR-AUC={s.get('best_val_macro_pr_auc')} epochs_run={s.get('epochs_run')}")
            else:
                print(f"{run_id:28s} imported: not finished (no status.json)")
            if not (dest / "checkpoints" / "best.pt").exists():
                print(f"{'':28s} warning: no checkpoints/best.pt (needed for test evaluation and the app)")


if __name__ == "__main__":
    main()
