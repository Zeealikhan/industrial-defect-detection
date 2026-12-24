"""Inspection record persistence: Supabase (free tier) via REST, with a
graceful local SQLite fallback.

No secrets are hardcoded. Supabase is used only when both SUPABASE_URL and
SUPABASE_KEY are present (Streamlit st.secrets or environment variables).
Otherwise records go to a local SQLite file, which on Streamlit Cloud is
ephemeral (lost on reboot) but keeps the app fully working for a demo/pilot.

Setup steps for the owner: see SETUP_DATABASE.md.

Record fields: created_at (ISO-8601 UTC), karkhana, source
(camera/upload/sample), filename, verdict, defect_type, confidence, mode.
"""
from __future__ import annotations

import json
import os
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

TABLE = "inspections"
FIELDS = ("created_at", "karkhana", "source", "filename",
          "verdict", "defect_type", "confidence", "mode")


def get_config(secrets=None) -> dict:
    """Return {'url':..., 'key':...} from st.secrets-like mapping or env.

    Empty dict means Supabase is not configured -> local fallback.
    """
    url = key = None
    if secrets is not None:
        try:
            url = secrets.get("SUPABASE_URL")
            key = secrets.get("SUPABASE_KEY")
        except Exception:
            url = key = None  # no secrets file at all: fall through to env
    url = url or os.environ.get("SUPABASE_URL")
    key = key or os.environ.get("SUPABASE_KEY")
    if url and key:
        return {"url": str(url).rstrip("/"), "key": str(key)}
    return {}


def make_record(result: dict, source: str, karkhana: str) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "karkhana": (karkhana or "").strip(),
        "source": source,
        "filename": result.get("filename", ""),
        "verdict": result.get("verdict", "REVIEW"),
        "defect_type": result.get("defect_type", ""),
        "confidence": result.get("confidence"),
        "mode": result.get("mode", ""),
    }


# ---------------------------------------------------------------- Supabase
def _supabase_request(config: dict, method: str, path: str, body=None):
    req = urllib.request.Request(
        f"{config['url']}/rest/v1/{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "apikey": config["key"],
            "Authorization": f"Bearer {config['key']}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read().decode()
        return json.loads(raw) if raw else []


def _save_supabase(config: dict, record: dict) -> None:
    _supabase_request(config, "POST", TABLE, record)


def _fetch_supabase(config: dict, limit: int) -> list:
    query = urllib.parse.urlencode({
        "select": ",".join(FIELDS),
        "order": "created_at.desc",
        "limit": str(limit),
    })
    rows = _supabase_request(config, "GET", f"{TABLE}?{query}")
    return rows if isinstance(rows, list) else []


# ------------------------------------------------------------------- local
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
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "created_at TEXT, karkhana TEXT, source TEXT, filename TEXT, "
        "verdict TEXT, defect_type TEXT, confidence REAL, mode TEXT)")
    return conn


def _save_local(record: dict) -> None:
    with _local_conn() as conn:
        conn.execute(
            f"INSERT INTO {TABLE} ({','.join(FIELDS)}) "
            f"VALUES ({','.join('?' * len(FIELDS))})",
            [record.get(f) for f in FIELDS])


def _fetch_local(limit: int) -> list:
    with _local_conn() as conn:
        rows = conn.execute(
            f"SELECT {','.join(FIELDS)} FROM {TABLE} "
            "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ public
def backend_name(config: dict) -> str:
    return "supabase" if config else "local"


def save_record(record: dict, config: dict) -> tuple:
    """Save one record. Returns (ok, backend_used, error_or_None).

    If Supabase is configured but unreachable, the record is still kept in
    the local fallback so an inspection is never lost mid-shift.
    """
    if config:
        try:
            _save_supabase(config, record)
            return True, "supabase", None
        except Exception as exc:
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


def fetch_records(config: dict, limit: int = 1000) -> tuple:
    """Return (records_newest_first, backend_used, error_or_None)."""
    if config:
        try:
            return _fetch_supabase(config, limit), "supabase", None
        except Exception as exc:
            try:
                return _fetch_local(limit), "local", f"Supabase read failed ({exc}); showing local records."
            except Exception:
                return [], "none", f"Supabase read failed: {exc}"
    try:
        return _fetch_local(limit), "local", None
    except Exception as exc:
        return [], "none", str(exc)
