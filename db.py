"""Inspection record persistence: Supabase via REST, local SQLite fallback.

2026-12-25: every capture is stored, including RETAKE, with category,
category confidence, detection score/reason, all-class probabilities,
manual/auto note and a small JPEG thumbnail (base64 text). Local SQLite
migrates in place (ADD COLUMN). Supabase needs the extra columns from
SETUP_DATABASE.md; if they are missing, saving falls back to the legacy
field subset and reports it, so history is never lost mid-shift.

No secrets hardcoded: Supabase only when SUPABASE_URL + SUPABASE_KEY are
in Streamlit secrets or environment. Local SQLite on Streamlit Cloud is
ephemeral (lost on reboot).
"""
from __future__ import annotations

import base64
import json
import os
import sqlite3
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

TABLE = "inspections"
FIELDS = ("created_at", "karkhana", "source", "filename", "verdict",
          "defect_type", "confidence", "mode", "category",
          "category_confidence", "detection_score", "detection_reason",
          "probabilities", "note", "thumbnail_b64")
LEGACY_FIELDS = FIELDS[:8]
_COLUMN_TYPES = {"confidence": "REAL", "category_confidence": "REAL",
                 "detection_score": "REAL"}


def get_config(secrets=None) -> dict:
    url = key = None
    if secrets is not None:
        try:
            url = secrets.get("SUPABASE_URL")
            key = secrets.get("SUPABASE_KEY")
        except Exception:
            url = key = None
    url = url or os.environ.get("SUPABASE_URL")
    key = key or os.environ.get("SUPABASE_KEY")
    if url and key:
        return {"url": str(url).rstrip("/"), "key": str(key)}
    return {}


def make_record(result: dict, source: str, karkhana: str) -> dict:
    thumb = result.get("crop_jpeg")
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "karkhana": (karkhana or "").strip(),
        "source": source,
        "filename": result.get("filename", ""),
        "verdict": result.get("verdict", "REVIEW"),
        "defect_type": result.get("defect_type", ""),
        "confidence": result.get("confidence"),
        "mode": result.get("note", ""),
        "category": result.get("category") or "",
        "category_confidence": result.get("category_confidence"),
        "detection_score": result.get("detection_score"),
        "detection_reason": result.get("detection_reason", ""),
        "probabilities": json.dumps(result.get("class_probabilities", {})),
        "note": result.get("note", ""),
        "thumbnail_b64": base64.b64encode(thumb).decode() if thumb else "",
    }


def _supabase_request(config, method, path, body=None):
    req = urllib.request.Request(
        f"{config['url']}/rest/v1/{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"apikey": config["key"],
                 "Authorization": f"Bearer {config['key']}",
                 "Content-Type": "application/json",
                 "Prefer": "return=representation"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read().decode()
        return json.loads(raw) if raw else []


def _local_db_path() -> Path:
    override = os.environ.get("INSPECTIONS_DB")
    if override:
        return Path(override)
    here = Path(__file__).resolve().parent / "inspections_local.db"
    try:
        here.parent.mkdir(parents=True, exist_ok=True)
        with open(here.parent / ".write_test", "w") as fh:
            fh.write("ok")
        (here.parent / ".write_test").unlink()
        return here
    except Exception:
        return Path("/tmp/inspections_local.db")


def _local_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_local_db_path())
    conn.row_factory = sqlite3.Row
    cols = ", ".join(f"{f} {_COLUMN_TYPES.get(f, 'TEXT')}" for f in FIELDS)
    conn.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} "
                 f"(id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
    existing = {r[1] for r in conn.execute(f"PRAGMA table_info({TABLE})")}
    for f in FIELDS:
        if f not in existing:
            conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN {f} "
                         f"{_COLUMN_TYPES.get(f, 'TEXT')}")
    conn.commit()
    return conn


def _save_local(record):
    with _local_conn() as conn:
        conn.execute(
            f"INSERT INTO {TABLE} ({','.join(FIELDS)}) "
            f"VALUES ({','.join('?' * len(FIELDS))})",
            [record.get(f) for f in FIELDS])


def _fetch_local(limit):
    with _local_conn() as conn:
        rows = conn.execute(
            f"SELECT id,{','.join(FIELDS)} FROM {TABLE} "
            "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def backend_name(config):
    return "supabase" if config else "local"


def save_record(record, config):
    """Returns (ok, backend_used, error_or_None)."""
    if config:
        try:
            _supabase_request(config, "POST", TABLE, record)
            return True, "supabase", None
        except Exception as exc:
            # Missing new columns in Supabase table: retry legacy subset.
            try:
                _supabase_request(config, "POST", TABLE,
                                  {k: record.get(k) for k in LEGACY_FIELDS})
                return True, "supabase", (
                    "Saved without new history fields; run the updated "
                    f"SQL in SETUP_DATABASE.md. ({exc})")
            except Exception:
                pass
            try:
                _save_local(record)
                return True, "local", f"Supabase save failed ({exc}); kept locally."
            except Exception as local_exc:
                return False, "none", f"Supabase: {exc}; local: {local_exc}"
    try:
        _save_local(record)
        return True, "local", None
    except Exception as exc:
        return False, "none", str(exc)


def fetch_records(config, limit=1000):
    if config:
        try:
            query = urllib.parse.urlencode(
                {"select": "*", "order": "created_at.desc",
                 "limit": str(limit)})
            rows = _supabase_request(config, "GET", f"{TABLE}?{query}")
            return (rows if isinstance(rows, list) else []), "supabase", None
        except Exception as exc:
            try:
                return _fetch_local(limit), "local", \
                    f"Supabase read failed ({exc}); showing local records."
            except Exception:
                return [], "none", f"Supabase read failed: {exc}"
    try:
        return _fetch_local(limit), "local", None
    except Exception as exc:
        return [], "none", str(exc)


def delete_record(config, record_id):
    """Delete one history row by id (local) / created_at match (Supabase)."""
    if config:
        try:
            q = urllib.parse.urlencode({"id": f"eq.{record_id}"})
            _supabase_request(config, "DELETE", f"{TABLE}?{q}")
            return True, "supabase", None
        except Exception as exc:
            return False, "supabase", str(exc)
    try:
        with _local_conn() as conn:
            conn.execute(f"DELETE FROM {TABLE} WHERE id=?", (record_id,))
        return True, "local", None
    except Exception as exc:
        return False, "local", str(exc)


def clear_records(config):
    if config:
        try:
            _supabase_request(config, "DELETE",
                              f"{TABLE}?created_at=gte.1970-01-01")
            return True, "supabase", None
        except Exception as exc:
            return False, "supabase", str(exc)
    try:
        with _local_conn() as conn:
            conn.execute(f"DELETE FROM {TABLE}")
        return True, "local", None
    except Exception as exc:
        return False, "local", str(exc)
