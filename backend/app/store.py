"""Analysis history in SQLite (stdlib sqlite3; one file, no server).

Each analysis stores: id, time, original filename, the uploaded image (on disk, under
backend/storage/uploads, gitignored), the model run id, and the scores as JSON.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    created TEXT NOT NULL,
    filename TEXT NOT NULL,
    image_path TEXT NOT NULL,
    run_id TEXT NOT NULL,
    smoke INTEGER NOT NULL DEFAULT 0,
    results_json TEXT NOT NULL
)"""


class Store:
    def __init__(self, db_path: Path, uploads: Path) -> None:
        self.db_path, self.uploads = db_path, uploads
        uploads.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        return c

    def add(self, filename: str, data: bytes, run_id: str, smoke: bool, results: list[dict]) -> dict:
        aid = uuid.uuid4().hex[:12]
        path = self.uploads / f"{aid}.img"
        path.write_bytes(data)
        row = {"id": aid, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "filename": filename[:200],
               "image_path": str(path), "run_id": run_id, "smoke": int(smoke),
               "results_json": json.dumps(results)}
        with self._conn() as c:
            c.execute("INSERT INTO analyses VALUES (:id,:created,:filename,:image_path,:run_id,:smoke,:results_json)",
                      row)
        return self._public(row)

    def get(self, aid: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM analyses WHERE id = ?", (aid,)).fetchone()
        return self._public(dict(r)) if r else None

    def image_bytes(self, aid: str) -> bytes | None:
        with self._conn() as c:
            r = c.execute("SELECT image_path FROM analyses WHERE id = ?", (aid,)).fetchone()
        return Path(r["image_path"]).read_bytes() if r and Path(r["image_path"]).exists() else None

    def list(self, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM analyses ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = self._public(dict(r))
            d["above_threshold"] = [x["code"] for x in d.pop("results") if x["above_threshold"]]
            out.append(d)
        return out

    def delete(self, aid: str) -> bool:
        with self._conn() as c:
            r = c.execute("SELECT image_path FROM analyses WHERE id = ?", (aid,)).fetchone()
            if not r:
                return False
            c.execute("DELETE FROM analyses WHERE id = ?", (aid,))
        Path(r["image_path"]).unlink(missing_ok=True)
        return True

    @staticmethod
    def _public(row: dict) -> dict:
        return {"id": row["id"], "created": row["created"], "filename": row["filename"],
                "run_id": row["run_id"], "smoke": bool(row["smoke"]),
                "results": json.loads(row["results_json"])}
