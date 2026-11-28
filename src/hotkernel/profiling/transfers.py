"""Read CUDA copy volumes and times from an Nsight Systems SQLite export."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def memory_transfers(sqlite_file: str) -> dict[str, Any]:
    """Group CUDA memcpy events in an Nsight Systems SQLite export by GPU and direction.

    Total copy time sums individual event durations, including any overlap.
    """
    path = Path(sqlite_file).expanduser().resolve()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            tables = {
                name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "CUPTI_ACTIVITY_KIND_MEMCPY" not in tables:
                if "TARGET_INFO_SESSION_START_TIME" in tables:
                    return {"sqlite_file": str(path), "copies": []}
                return {
                    "error": "Expected an Nsight Systems SQLite export",
                    "sqlite_file": str(path),
                }
            labels = {}
            if "ENUM_CUDA_MEMCPY_OPER" in tables:
                labels = dict(db.execute("SELECT id, label FROM ENUM_CUDA_MEMCPY_OPER"))
            rows = db.execute("""
                SELECT deviceId, copyKind, count(*), sum(bytes), sum(end - start)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY
                GROUP BY deviceId, copyKind ORDER BY sum(bytes) DESC, deviceId, copyKind
            """)
            copies = [
                {
                    "device_id": dev,
                    "kind": kind,
                    "direction": labels.get(kind),
                    "events": count,
                    "bytes": size,
                    "sum_duration_ms": round(ns / 1e6, 6),
                }
                for dev, kind, count, size, ns in rows
            ]
    except (OSError, sqlite3.Error) as error:
        return {"error": str(error), "sqlite_file": str(path)}
    return {"sqlite_file": str(path), "copies": copies}
