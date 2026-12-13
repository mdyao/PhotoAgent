#!/usr/bin/env python3
"""PhotoAgent Studio — Hardened Toonflow-style Infinite Canvas Server.

Upgrades in v2:
  - Canvas versioning (`canvas_version`) + atomic node-level ops (`/canvas/ops`)
    so user drags & background PhotoAgent jobs never overwrite each other
  - Independent HMAC-signed session cookie (never puts raw access token in cookie)
  - Query-string redaction in access logs so tokens never appear in server.log
  - Strict ID validation, project-asset ownership checks, 25MB upload cap, 0600 media perms
  - Cached 640px JPEG thumbnails (`/api/assets/<id>/thumb`) for smooth infinite canvas
  - Bounded job worker pool, cooperative cancellation (`/api/jobs/<id>/cancel`),
    and startup recovery of interrupted jobs
  - Prompt/Seed override re-runs, fail-closed winner handling, and no silent wrong-photo chat fallback
"""
import base64
import concurrent.futures
import gzip
import hashlib
import hmac
import http.cookies
import ipaddress
import tempfile
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import socket
import sqlite3
import sys
import threading
import time
import urllib.parse
import urllib.request
import random
import uuid
import zipfile
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import photoagent_engine as engine
import switch_hub
from research.mcts_planner import MCTSConfig, PAPER_MCTS_LIMITS

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
STATE_DIR = switch_hub.STATE_DIR
LOGS_DIR = STATE_DIR / "logs"
DATA_DIR = Path(os.environ.get("PHOTOAGENT_DATA_DIR") or (STATE_DIR.parent / "data"))
ASSETS_DIR = DATA_DIR / "assets"
THUMBS_DIR = DATA_DIR / "thumbs"
TESTSET_DIR = DATA_DIR / "testset"
TESTSET_THUMBS_DIR = TESTSET_DIR / "thumbs"
TESTSET_THUMBS_SM_DIR = TESTSET_DIR / "thumbs_sm"
TESTSET_MANIFEST_PATH = TESTSET_DIR / "manifests" / "all_1026.jsonl"
TESTSET_ORIGIN_URL = os.environ.get("PHOTOAGENT_TESTSET_URL", "").rstrip("/")
DB_PATH = STATE_DIR / "photoagent_web.db"
TOKEN_PATH = STATE_DIR / "access_token.txt"
SESSION_SECRET_PATH = STATE_DIR / "session_secret.txt"

HOST = os.environ.get("PHOTOAGENT_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("PHOTOAGENT_WEB_PORT", "8805"))
PUBLIC_PREFIX = "/photoagent"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_GENERATED_ASSET_BYTES = max(
    MAX_UPLOAD_BYTES,
    int(os.environ.get("PHOTOAGENT_MAX_GENERATED_MB", "120")) * 1024 * 1024,
)
MAX_JSON_BYTES = 34 * 1024 * 1024
SESSION_TTL_SEC = 30 * 24 * 3600
REQUIRE_AUTH = os.environ.get("PHOTOAGENT_REQUIRE_AUTH", "1").strip() != "0"
OWNER_ADMIN_TOKEN = os.environ.get("PHOTOAGENT_OWNER_ADMIN_TOKEN", "").strip()
ALLOW_OWNER_ADMIN = os.environ.get("PHOTOAGENT_ALLOW_OWNER_ADMIN") == "1"
MAX_EXPORT_BYTES = 250 * 1024 * 1024
ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,48}$")

_TESTSET_CACHE_LOCK = threading.Lock()
_TESTSET_CACHE: Optional[Tuple[List[dict], Dict[str, int]]] = None
_TESTSET_INLINE_CACHE: Dict[int, str] = {}


def get_testset_inline_thumb(idx: int) -> str:
    cached = _TESTSET_INLINE_CACHE.get(idx)
    if cached is not None:
        return cached
    sm = TESTSET_THUMBS_SM_DIR / f"{idx:04d}.webp"
    if sm.is_file():
        b64 = base64.b64encode(sm.read_bytes()).decode("ascii")
        uri = f"data:image/webp;base64,{b64}"
    else:
        lg = TESTSET_THUMBS_DIR / f"{idx:04d}.jpg"
        if not lg.is_file():
            return ""
        b64 = base64.b64encode(lg.read_bytes()).decode("ascii")
        uri = f"data:image/jpeg;base64,{b64}"
    _TESTSET_INLINE_CACHE[idx] = uri
    return uri

TESTSET_CATEGORY_LABELS = {
    "all": "全部",
    "human_obj": "人像/物体",
    "indoor": "室内",
    "nature": "自然",
    "night": "夜景",
    "outdoor": "户外",
}


def get_testset_catalog() -> Tuple[List[dict], Dict[str, int]]:
    global _TESTSET_CACHE
    with _TESTSET_CACHE_LOCK:
        if _TESTSET_CACHE is not None:
            return _TESTSET_CACHE
        items: List[dict] = []
        counts: Dict[str, int] = {"all": 0}
        if TESTSET_MANIFEST_PATH.is_file():
            for idx, line in enumerate(TESTSET_MANIFEST_PATH.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cat = str(rec.get("category") or "other")
                img_path = str(rec.get("image_path") or "")
                filename = Path(img_path).name or f"sample_{idx:04d}.jpg"
                items.append({
                    "idx": idx,
                    "sample_id": str(rec.get("sample_id") or f"{cat}/{idx:04d}"),
                    "category": cat,
                    "category_label": TESTSET_CATEGORY_LABELS.get(cat, cat),
                    "filename": filename,
                    "image_bytes": int(rec.get("image_bytes") or 0),
                    "thumb_url": f"api/testset/thumb/{idx}",
                })
                counts["all"] += 1
                counts[cat] = counts.get(cat, 0) + 1
        _TESTSET_CACHE = (items, counts)
        return _TESTSET_CACHE


def fetch_testset_original(idx: int) -> Tuple[bytes, str]:
    items, _ = get_testset_catalog()
    if idx < 0 or idx >= len(items):
        raise ValueError(f"测试集样本索引越界: {idx}")
    item = items[idx]
    if not TESTSET_ORIGIN_URL:
        raise ValueError("未配置测试集服务")
    url = f"{TESTSET_ORIGIN_URL}/sample/{idx}"
    headers = {"Accept": "*/*"}
    tok = engine._load_gpu_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with switch_hub.open_outbound(req, timeout=30.0, allow_private=True) as resp:
        data = switch_hub.read_bounded(resp, switch_hub.MAX_IMAGE_BYTES)
    if not data:
        raise RuntimeError(f"测试集原图为空: {item['sample_id']}")
    return data, item["filename"]


def _load_or_create_secret(path: Path, nbytes: int = 24) -> str:
    if path.exists():
        tok = path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = secrets.token_urlsafe(nbytes)
    path.write_text(tok + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return tok


# Importing the HTTP handler should never initialize or recover a live installation.
ACCESS_TOKEN = secrets.token_urlsafe(24)
SESSION_SECRET = secrets.token_bytes(32)

DB_LOCK = threading.Lock()
CANVAS_LOCK = threading.Lock()
JOB_SUBMIT_LOCK = threading.Lock()
CLUSTER_CACHE = {"ts": 0.0, "data": None}
JOB_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="pa-job")
# Serialize cancellation, event publication and final canvas/job commits.
CANCEL_LOCK = threading.RLock()
CANCEL_EVENTS: Dict[str, threading.Event] = {}
PROJECT_LIFE_COND = threading.Condition()
DELETING_PROJECTS: set = set()
ACTIVE_PROJECT_WORKERS: Dict[str, int] = {}
LOGIN_RATE_LOCK = threading.Lock()
LOGIN_FAILURES: Dict[str, List[float]] = {}


def _is_project_deleting(pid: str) -> bool:
    with PROJECT_LIFE_COND:
        return pid in DELETING_PROJECTS


def _check_login_rate_limit(client_key: str) -> bool:
    now = time.time()
    with LOGIN_RATE_LOCK:
        recent = [t for t in LOGIN_FAILURES.get(client_key, []) if now - t < 60.0]
        if recent:
            LOGIN_FAILURES[client_key] = recent
        else:
            LOGIN_FAILURES.pop(client_key, None)
        return len(recent) < 8


def _record_login_result(client_key: str, ok: bool) -> None:
    now = time.time()
    with LOGIN_RATE_LOCK:
        if ok:
            LOGIN_FAILURES.pop(client_key, None)
            return
        recent = [t for t in LOGIN_FAILURES.get(client_key, []) if now - t < 60.0]
        recent.append(now)
        if len(LOGIN_FAILURES) > 512:
            LOGIN_FAILURES.clear()
        LOGIN_FAILURES[client_key] = recent


class RateLimitError(RuntimeError):
    """Raised when global or per-project active job limit is exceeded (HTTP 429)."""


def sign_session_cookie() -> str:
    exp = int(time.time()) + SESSION_TTL_SEC
    nonce = secrets.token_hex(8)
    payload = f"v1.{exp}.{nonce}"
    sig = hmac.new(SESSION_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_session_cookie(val: str) -> bool:
    try:
        parts = val.strip().split(".")
        if len(parts) != 4 or parts[0] != "v1":
            return False
        exp = int(parts[1])
        if exp < int(time.time()):
            return False
        payload = ".".join(parts[:3])
        expected = hmac.new(SESSION_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(parts[3], expected)
    except Exception:
        return False


def validate_id(val: Any, label: str = "id") -> str:
    s = str(val or "").strip()
    if not ID_RE.fullmatch(s):
        raise ValueError(f"非法 {label}")
    return s


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    for d in (STATE_DIR, LOGS_DIR, DATA_DIR, ASSETS_DIR, THUMBS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    with DB_LOCK:
        conn = _db()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    canvas_json TEXT NOT NULL,
                    canvas_version INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    mime TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    rel_path TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'upload',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    source_node_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                """
            )
            # Migrate canvas_version & assets.judge_status columns if upgrading existing DB
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(projects)").fetchall()}
            if "canvas_version" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN canvas_version INTEGER NOT NULL DEFAULT 1")
            acols = {row["name"] for row in conn.execute("PRAGMA table_info(assets)").fetchall()}
            if "judge_status" not in acols:
                conn.execute("ALTER TABLE assets ADD COLUMN judge_status TEXT NOT NULL DEFAULT ''")

            # Startup recovery: mark stale running jobs as interrupted
            now = time.time()
            conn.execute(
                "UPDATE jobs SET status = 'interrupted', stage = 'interrupted', error = '服务重启导致任务中断', updated_at = ? WHERE status = 'running'",
                (now,),
            )

            cur = conn.execute("SELECT COUNT(*) FROM projects")
            if cur.fetchone()[0] == 0:
                default_canvas = {"viewport": {"x": 80, "y": 80, "zoom": 0.9}, "nodes": [], "edges": []}
                conn.execute(
                    "INSERT INTO projects (id, name, canvas_json, canvas_version, created_at, updated_at) VALUES (?, ?, ?, 1, ?, ?)",
                    ("proj_default", "默认修图画布", json.dumps(default_canvas, ensure_ascii=False), now, now),
                )
            conn.commit()
        finally:
            conn.close()



def sniff_image_format_and_size(data: bytes) -> Tuple[str, int, int]:
    fmt, width, height = switch_hub.validate_image_bytes(data)
    return {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[fmt], width, height


def _build_asset_dict(row_dict: dict) -> dict:
    d = dict(row_dict)
    d["url"] = f"api/assets/{d['id']}/file"
    d["thumb_url"] = f"api/assets/{d['id']}/thumb"
    d["abs_path"] = str((ASSETS_DIR / d["rel_path"]).resolve())
    d.setdefault("judge_status", "")
    return d


def set_asset_judge_status(asset_id: str, status: str) -> None:
    if not ID_RE.fullmatch(str(asset_id or "")):
        return
    with DB_LOCK:
        conn = _db()
        try:
            conn.execute("UPDATE assets SET judge_status = ? WHERE id = ?", (str(status), asset_id))
            conn.commit()
        finally:
            conn.close()


def save_asset(project_id: str, data: bytes, filename: str, source_type: str = "upload") -> dict:
    pid = validate_id(project_id, "project_id")
    if _is_project_deleting(pid) or not get_project(pid):
        raise ValueError(f"画布 {pid} 不存在或正在删除")
    max_bytes = MAX_GENERATED_ASSET_BYTES if source_type == "generated" else MAX_UPLOAD_BYTES
    if len(data) == 0 or len(data) > max_bytes:
        raise ValueError(f"图片大小须在 1B – {max_bytes // (1024 * 1024)}MB 之间")
    ext, w, h = sniff_image_format_and_size(data)
    mime = "image/jpeg" if ext == ".jpg" else ("image/webp" if ext == ".webp" else "image/png")
    aid = f"ast_{uuid.uuid4().hex[:12]}"
    proj_dir = (ASSETS_DIR / pid).resolve()
    if ASSETS_DIR.resolve() not in proj_dir.parents:
        raise ValueError("非法资产目录")
    if _is_project_deleting(pid) or not get_project(pid):
        raise ValueError(f"画布 {pid} 已被删除")
    proj_dir.mkdir(parents=True, exist_ok=True)
    disk_name = f"{aid}{ext}"
    abs_path = proj_dir / disk_name
    abs_path.write_bytes(data)
    os.chmod(abs_path, 0o600)
    rel_path = f"{pid}/{disk_name}"
    now = time.time()
    safe_name = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", Path(filename).name)[:80] or f"photo{ext}"
    with DB_LOCK:
        conn = _db()
        try:
            conn.execute(
                """
                INSERT INTO assets (id, project_id, filename, mime, size_bytes, width, height, rel_path, source_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, pid, safe_name, mime, len(data), w, h, rel_path, source_type, now),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": aid,
        "project_id": pid,
        "filename": safe_name,
        "mime": mime,
        "size_bytes": len(data),
        "width": w,
        "height": h,
        "url": f"api/assets/{aid}/file",
        "thumb_url": f"api/assets/{aid}/thumb",
        "abs_path": str(abs_path),
        "source_type": source_type,
        "judge_status": "",
        "created_at": now,
    }


def get_asset(asset_id: str) -> Optional[dict]:
    if not ID_RE.fullmatch(str(asset_id or "")):
        return None
    with DB_LOCK:
        conn = _db()
        try:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        finally:
            conn.close()
    return _build_asset_dict(dict(row)) if row else None


def get_or_build_thumbnail(asset: dict) -> Path:
    src = Path(asset["abs_path"])
    if not src.is_file():
        return src
    # Small files don't need recompression
    if asset.get("size_bytes", 0) <= 180_000 and max(asset.get("width", 0), asset.get("height", 0)) <= 768:
        return src
    tdir = (THUMBS_DIR / asset["project_id"]).resolve()
    tdir.mkdir(parents=True, exist_ok=True)
    tpath = tdir / f"{asset['id']}.jpg"
    if tpath.is_file():
        return tpath
    resized = engine.resize_via_helper(src.read_bytes(), max_side=640, fmt="jpeg", quality=82)
    if resized:
        out_bytes, _, _, _ = resized
        tmp = tdir / f".{asset['id']}.{uuid.uuid4().hex[:6]}.tmp"
        tmp.write_bytes(out_bytes)
        os.chmod(tmp, 0o600)
        tmp.replace(tpath)
        return tpath
    return src


def list_project_assets(project_id: str) -> List[dict]:
    with DB_LOCK:
        conn = _db()
        try:
            rows = conn.execute(
                "SELECT * FROM assets WHERE project_id = ? ORDER BY created_at DESC LIMIT 200",
                (project_id,),
            ).fetchall()
        finally:
            conn.close()
    out = []
    for row in rows:
        d = dict(row)
        d["url"] = f"api/assets/{d['id']}/file"
        d["thumb_url"] = f"api/assets/{d['id']}/thumb"
        out.append(d)
    return out


def get_project(project_id: str) -> Optional[dict]:
    if not ID_RE.fullmatch(str(project_id or "")):
        return None
    with DB_LOCK:
        conn = _db()
        try:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        finally:
            conn.close()
    if not row:
        return None
    d = dict(row)
    d["canvas"] = json.loads(d.pop("canvas_json"))
    d["canvas_version"] = int(d.get("canvas_version") or 1)
    return d


def update_project_canvas(project_id: str, mutator, expected_version: Optional[int] = None) -> Tuple[dict, int]:
    """Atomic canvas mutation with optimistic version bump."""
    if _is_project_deleting(project_id):
        raise KeyError(f"Project {project_id} is being deleted")
    with CANVAS_LOCK:
        proj = get_project(project_id)
        if not proj:
            raise KeyError(f"Project {project_id} not found")
        cur_ver = int(proj["canvas_version"])
        if expected_version is not None and int(expected_version) != cur_ver:
            raise ValueError(f"VERSION_CONFLICT:{cur_ver}")
        canvas = proj["canvas"]
        mutator(canvas)
        new_ver = cur_ver + 1
        now = time.time()
        with DB_LOCK:
            conn = _db()
            try:
                conn.execute(
                    "UPDATE projects SET canvas_json = ?, canvas_version = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(canvas, ensure_ascii=False), new_ver, now, project_id),
                )
                conn.commit()
            finally:
                conn.close()
        return canvas, new_ver


def list_projects() -> List[dict]:
    with DB_LOCK:
        conn = _db()
        try:
            rows = conn.execute(
                "SELECT id, name, canvas_json, canvas_version, created_at, updated_at FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        finally:
            conn.close()
    out = []
    for r in rows:
        c = json.loads(r["canvas_json"])
        out.append({
            "id": r["id"],
            "name": r["name"],
            "node_count": len(c.get("nodes", [])),
            "edge_count": len(c.get("edges", [])),
            "canvas_version": int(r["canvas_version"] or 1),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        })
    return out


def add_chat_message(project_id: str, role: str, content: str, meta: Optional[dict] = None) -> dict:
    mid = f"msg_{uuid.uuid4().hex[:12]}"
    now = time.time()
    meta = meta or {}
    if _is_project_deleting(project_id) or not get_project(project_id):
        return {"id": mid, "project_id": project_id, "role": role, "content": content, "meta": meta, "created_at": now}
    with DB_LOCK:
        conn = _db()
        try:
            conn.execute(
                "INSERT INTO chat_messages (id, project_id, role, content, meta_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (mid, project_id, role, content, json.dumps(meta, ensure_ascii=False), now),
            )
            conn.commit()
        finally:
            conn.close()
    return {"id": mid, "project_id": project_id, "role": role, "content": content, "meta": meta, "created_at": now}


def list_chat_messages(project_id: str) -> List[dict]:
    with DB_LOCK:
        conn = _db()
        try:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE project_id = ? ORDER BY created_at DESC LIMIT 120",
                (project_id,),
            ).fetchall()
        finally:
            conn.close()
    return [
        {
            "id": r["id"],
            "project_id": r["project_id"],
            "role": r["role"],
            "content": r["content"],
            "meta": json.loads(r["meta_json"] or "{}"),
            "created_at": r["created_at"],
        }
        for r in reversed(rows)
    ]


def update_job_row(job_id: str, *, status=None, stage=None, events=None, result=None, error=None):
    fields = ["updated_at = ?"]
    vals: List[Any] = [time.time()]
    if status is not None:
        fields.append("status = ?")
        vals.append(status)
    if stage is not None:
        fields.append("stage = ?")
        vals.append(stage)
    if events is not None:
        fields.append("events_json = ?")
        vals.append(json.dumps(events, ensure_ascii=False))
    if result is not None:
        fields.append("result_json = ?")
        vals.append(json.dumps(result, ensure_ascii=False))
    if error is not None:
        fields.append("error = ?")
        vals.append(error)
    vals.append(job_id)
    with DB_LOCK:
        conn = _db()
        try:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ? AND status = 'running'", vals)
            conn.commit()
        finally:
            conn.close()


def get_job(job_id: str) -> Optional[dict]:
    if not ID_RE.fullmatch(str(job_id or "")):
        return None
    with DB_LOCK:
        conn = _db()
        try:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        finally:
            conn.close()
    if not row:
        return None
    return {
        "id": row["id"],
        "project_id": row["project_id"],
        "source_node_id": row["source_node_id"],
        "status": row["status"],
        "stage": row["stage"],
        "params": json.loads(row["params_json"]),
        "events": json.loads(row["events_json"]),
        "result": json.loads(row["result_json"] or "{}"),
        "error": row["error"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_project_jobs(project_id: str) -> List[dict]:
    with DB_LOCK:
        conn = _db()
        try:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT 30",
                (project_id,),
            ).fetchall()
        finally:
            conn.close()
    return [
        {
            "id": r["id"],
            "project_id": r["project_id"],
            "source_node_id": r["source_node_id"],
            "status": r["status"],
            "stage": r["stage"],
            "params": json.loads(r["params_json"]),
            "events": json.loads(r["events_json"]),
            "result": json.loads(r["result_json"] or "{}"),
            "error": r["error"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def cancel_job(job_id: str, project_id: Optional[str] = None) -> dict:
    with CANCEL_LOCK:
        job = get_job(job_id)
        if not job or (project_id is not None and job["project_id"] != project_id):
            raise KeyError("任务不存在")
        if job["status"] != "running" or job["stage"] == "cancelling":
            return job
        ev = CANCEL_EVENTS.get(job_id)
        if ev:
            ev.set()
        events = [*job["events"], {"ts": time.time(), "type": "cancelling",
                                  "message": "已请求停止本地任务，上游停止与计费状态待确认"}]
        update_job_row(job_id, stage="cancelling", events=events)
        return get_job(job_id)


def _get_running_job_ids(project_id: str) -> set:
    with DB_LOCK:
        conn = _db()
        try:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE project_id = ? AND status = 'running'",
                (project_id,),
            ).fetchall()
        finally:
            conn.close()
    return {r["id"] for r in rows}


def resolve_source_node_and_asset(pid: str, source_node_id: str, asset_id: str) -> Tuple[dict, Optional[dict], dict]:
    """Validate project, source_node_id <-> asset_id binding, and asset ownership."""
    if _is_project_deleting(pid):
        raise ValueError(f"画布 {pid} 正在删除中")
    proj = get_project(pid)
    if not proj:
        raise KeyError("project not found")
    src_node = None
    source_node_id = str(source_node_id or "").strip()
    asset_id = str(asset_id or "").strip()
    if source_node_id:
        src_node = next((n for n in proj["canvas"].get("nodes", []) if n.get("id") == source_node_id), None)
        if not src_node:
            raise ValueError("选中的源照片节点不存在或已被删除，请重新选择")
        node_aid = str(src_node.get("asset_id") or "").strip()
        if not node_aid:
            raise ValueError("请选中原图或精修图片节点（对比节点不可直接作为源图）")
        if asset_id and asset_id != node_aid:
            raise ValueError("源节点与图片资产 ID 不匹配")
        asset_id = node_aid
    if not asset_id:
        raise ValueError("请先在画布中明确选中一张照片节点")
    asset = get_asset(asset_id)
    if not asset:
        raise KeyError("源照片资产不存在")
    if asset["project_id"] != pid:
        raise ValueError("源照片不属于当前画布")
    return proj, src_node, asset
def _require_local_tools(body):
    config = body.get("switch_config")
    if isinstance(config, dict) and config.get("local_enabled", True) is not True:
        raise engine.EditorUnavailable(["pil_light"])


def _routing_health(ctx):
    if not (ctx or {}).get("local_enabled", True):
        return {}
    status = get_cached_cluster_status()
    return get_cached_cluster_status(force=True) if status.get("warming") else status


def _cost_label(result):
    if result.get("zero_api_cost") is None:
        return "远程服务费用未知"
    if result.get("zero_api_cost") is True:
        return "本地 · 0 API 成本"
    return "已调用云端 API，费用以供应商账单为准"


def launch_retouch_job(
    project_id: str,
    source_node_id: str,
    asset_id: str,
    *,
    ref_asset_ids: Optional[List[str]] = None,
    mode: str = "fast",
    instruction: str = "",
    gear: str = "standard",
    style: str = "auto",
    lut: str = "auto",
    lut_strength: float = 0.80,
    quality: str = "balanced",
    editors: Optional[List[str]] = None,
    auto_route: bool = False,
    override_prompt: str = "",
    override_seed: Optional[int] = None,
    paper_params: Optional[Dict[str, Any]] = None,
    switch_config: Optional[Dict[str, Any]] = None,
    usage: Optional[engine.ProviderUsage] = None,
) -> dict:
    pid = validate_id(project_id, "project_id")
    project, source, asset = resolve_source_node_and_asset(pid, source_node_id, asset_id)
    asset_id = asset["id"]
    if source is None:
        matches = [n for n in project["canvas"]["nodes"] if n.get("asset_id") == asset_id]
        if len(matches) != 1:
            raise ValueError("请明确选择源照片节点")
        source = matches[0]
    source_node_id = source["id"]

    mode = "paper" if str(mode).lower() == "paper" else "fast"
    valid_ref_paths: List[Path] = []
    valid_ref_ids: List[str] = []
    ignored_paper_refs = False
    for rid in (ref_asset_ids or [])[:3]:
        if not rid or rid == asset_id:
            continue
        rast = get_asset(str(rid))
        if rast and rast["project_id"] == pid:
            if mode == "paper":
                ignored_paper_refs = True
            else:
                valid_ref_paths.append(Path(rast["abs_path"]))
                valid_ref_ids.append(rast["id"])

    raw_pc = {"max_simulations": 20, "exploration_weight": 1.8, **(paper_params or {})} if mode == "paper" else {}
    # Reject out-of-range values before enqueueing. Never silently shrink a search.
    config = MCTSConfig(**{k: raw_pc[k] for k in PAPER_MCTS_LIMITS if k in raw_pc},
                        seed=raw_pc.get("seed", MCTSConfig.seed),
                        allow_cloud=raw_pc.get("allow_cloud", False))
    paper_cfg = {key: getattr(config, key) for key in PAPER_MCTS_LIMITS}
    paper_cfg.update(seed=config.seed, use_vlm=raw_pc.get("use_vlm") is True,
                     allow_cloud=config.allow_cloud)
    lut_strength = max(0.0, min(1.0, float(lut_strength)))

    sctx = switch_hub.hydrate_switch_config(switch_config)
    has_cloud_active = bool(sctx and (sctx.get("profiles") or []))
    usage = usage or engine.ProviderUsage()
    if mode == "paper":
        if editors and editors not in (["auto"], "auto"):
            raise ValueError("论文模式不支持指定其他编辑器")
    else:
        health = _routing_health(sctx)
        editors, auto_route = engine.resolve_editors(editors, auto_route, sctx, health)
        if auto_route:
            editors = ["auto"]

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    now = time.time()
    params = {
        "mode": mode,
        "asset_id": asset_id,
        "ref_asset_ids": valid_ref_ids,
        "instruction": instruction[:2000],
        "gear": gear,
        "style": style,
        "lut": lut,
        "lut_strength": lut_strength,
        "quality": quality,
        "editors": editors or [],
        "auto_route": bool(auto_route),
        "override_prompt": override_prompt[:4000],
        "override_seed": override_seed,
        "paper_params": paper_cfg,
        "switch_summary": switch_hub.summarize_switch_for_db(sctx),
    }
    queue_label = "多源并发队列（Switch）" if has_cloud_active else "本地队列"
    init_events = [{"ts": now, "type": "queued", "message": f"任务已提交到{queue_label}…"}]
    if ignored_paper_refs:
        init_events.append({
            "ts": now,
            "type": "warning",
            "message": "提示：论文 MCTS 仅针对单张主图搜索，已自动忽略多选的参考图。",
        })

    # Atomic queue/concurrency check + DB insert to prevent public overload
    with JOB_SUBMIT_LOCK:
        with PROJECT_LIFE_COND:
            if pid in DELETING_PROJECTS:
                raise ValueError(f"画布 {pid} 正在删除中，无法提交新任务")
            ACTIVE_PROJECT_WORKERS[pid] = ACTIVE_PROJECT_WORKERS.get(pid, 0) + 1
        try:
            with DB_LOCK:
                conn = _db()
                try:
                    proj_active = conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE project_id = ? AND status = 'running'", (pid,)
                    ).fetchone()[0]
                    if proj_active >= 4:
                        raise RateLimitError("当前画布已有 4 个任务在运行，请等待完成或先取消后再提交")
                    global_active = conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE status = 'running'"
                    ).fetchone()[0]
                    if global_active >= 8:
                        raise RateLimitError("本地集群当前并发队列已满（8/8），请稍候再试")
                    conn.execute(
                        """
                        INSERT INTO jobs (id, project_id, source_node_id, status, stage, params_json, events_json, created_at, updated_at)
                        VALUES (?, ?, ?, 'running', 'queued', ?, ?, ?, ?)
                        """,
                        (
                            job_id,
                            pid,
                            source_node_id,
                            json.dumps(params, ensure_ascii=False),
                            json.dumps(init_events, ensure_ascii=False),
                            now,
                            now,
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()
        except Exception:
            with PROJECT_LIFE_COND:
                rem = ACTIVE_PROJECT_WORKERS.get(pid, 1) - 1
                if rem <= 0:
                    ACTIVE_PROJECT_WORKERS.pop(pid, None)
                    if not get_project(pid):
                        DELETING_PROJECTS.discard(pid)
                else:
                    ACTIVE_PROJECT_WORKERS[pid] = rem
                PROJECT_LIFE_COND.notify_all()
            raise
        cancel_ev = threading.Event()
        with CANCEL_LOCK:
            CANCEL_EVENTS[job_id] = cancel_ev

    def _worker():
        events = list(init_events)

        def require_running():
            job = get_job(job_id)
            if not job or job["status"] != "running" or job["stage"] == "cancelling" or cancel_ev.is_set():
                raise engine.JobCancelledError("任务已停止")

        def require_node(nodes, nid, expected_asset=None):
            node = next((n for n in nodes if n["id"] == nid), None)
            if (not node or not node.get("asset_id")
                    or (expected_asset and node["asset_id"] != expected_asset)
                    or (nid != source_node_id and node.get("job_id") != job_id)):
                raise engine.JobCancelledError("任务节点已删除或资产已变更")
            return node

        def mutate_job_canvas(fn):
            def checked(canvas):
                require_node(canvas["nodes"], source_node_id, asset_id)
                fn(canvas)
            update_project_canvas(pid, checked)

        round_spawn_counts: Dict[int, int] = {}
        latest_plan: Dict[int, dict] = {}
        cand_node_map: Dict[str, str] = {}

        def _push_event(ev: dict):
            ev_record = {"ts": time.time(), **ev}
            if "candidate" in ev_record and isinstance(ev_record["candidate"], dict):
                c = ev_record["candidate"]
                ev_record["candidate_summary"] = {
                    "node_id": c.get("node_id"),
                    "round": c.get("round"),
                    "editor": c.get("editor"),
                    "editor_short": c.get("editor_short"),
                    "asset_id": c.get("asset", {}).get("id"),
                    "elapsed_sec": c.get("meta", {}).get("elapsed_sec"),
                    "seed": c.get("meta", {}).get("seed"),
                    "judge": c.get("judge"),
                }
                ev_record.pop("candidate", None)
            if "winner" in ev_record and isinstance(ev_record["winner"], dict):
                w = ev_record["winner"]
                ev_record["winner_summary"] = {
                    "node_id": w.get("node_id"),
                    "round": w.get("round"),
                    "editor_short": w.get("editor_short"),
                    "asset_id": w.get("asset", {}).get("id"),
                    "judge": w.get("judge"),
                }
                ev_record.pop("winner", None)
            events.append(ev_record)
            if ev_record.get("type") in ("done", "error", "cancelled"):
                return
            update_job_row(job_id, stage=str(ev.get("stage") or ev.get("type") or ""), events=events)

        def on_event(ev: dict):
            with CANCEL_LOCK:
                require_running()
                publish_event(ev)

        def publish_event(ev):
            etype = ev.get("type")
            if etype == "plan":
                latest_plan[int(ev.get("round", 1))] = ev.get("plan") or {}
            elif etype == "candidate_created":
                cand = ev["candidate"]
                r_idx = int(cand["round"])
                idx_in_round = round_spawn_counts.get(r_idx, 0)
                round_spawn_counts[r_idx] = idx_in_round + 1
                parent_id = cand.get("parent_node_id") or source_node_id
                nid = f"node_{uuid.uuid4().hex[:10]}"
                cand["node_id"] = nid
                cand_node_map[cand["asset"]["id"]] = nid
                plan_info = latest_plan.get(r_idx, {})
                cmeta = cand.get("meta") or {}

                def _mutate(canvas: dict):
                    nodes = canvas.setdefault("nodes", [])
                    edges = canvas.setdefault("edges", [])
                    parent = require_node(nodes, parent_id)
                    px, py = parent["x"], parent["y"]
                    x = px + 440
                    y = py + (idx_in_round - 0.5) * 440
                    while any(abs(n.get("x", 0) - x) < 260 and abs(n.get("y", 0) - y) < 360 for n in nodes):
                        y += 420
                    nodes.append({
                        "id": nid,
                        "type": "edit",
                        "title": f"R{r_idx} · {cand['editor_short']}",
                        "x": round(x),
                        "y": round(y),
                        "width": 296,
                        "asset_id": cand["asset"]["id"],
                        "image_url": cand["asset"]["url"],
                        "thumb_url": cand["asset"]["thumb_url"],
                        "parent_id": parent_id,
                        "root_source_id": source_node_id,
                        "root_asset_id": asset_id,
                        "job_id": job_id,
                        "meta": {
                            "round": r_idx,
                            "editor": cand["editor"],
                            "editor_label": cand["editor_label"],
                            "editor_short": cand["editor_short"],
                            "gear": gear,
                            "style": plan_info.get("chosen_style") or style,
                            "style_label": plan_info.get("chosen_style_label") or style,
                            "scene_category": plan_info.get("scene_category") or "general",
                            "scene_type": plan_info.get("scene_type") or "",
                            "subject_lock": plan_info.get("subject_lock") or "",
                            "issues": plan_info.get("issues") or [],
                            "plan_summary": plan_info.get("plan_summary") or "",
                            "prompt": cand["prompt"],
                            "seed": cmeta.get("seed"),
                            "steps": cmeta.get("steps"),
                            "infer_width": cmeta.get("infer_width"),
                            "infer_height": cmeta.get("infer_height"),
                            "restored_to_orig": bool(cmeta.get("restored_to_orig", False)),
                            "elapsed_sec": cmeta.get("elapsed_sec"),
                            "width": cand["asset"].get("width"),
                            "height": cand["asset"].get("height"),
                            "judge": None,
                            "pairwise_note": "",
                            "is_winner": False,
                            "is_round_winner": False,
                        },
                    })
                    edges.append({
                        "id": f"edge_{uuid.uuid4().hex[:10]}",
                        "source": parent_id,
                        "target": nid,
                        "label": f"R{r_idx} {cand['editor_short']}",
                        "animated": False,
                    })

                mutate_job_canvas(_mutate)

            elif etype == "candidate_judged":
                cand = ev["candidate"]
                aid = cand.get("asset", {}).get("id")
                j = cand.get("judge") or {}
                nid = cand.get("node_id") or cand_node_map.get(aid)

                def _mutate_judge(canvas):
                    node = require_node(canvas["nodes"], nid, aid)
                    node.setdefault("meta", {})["judge"] = j

                mutate_job_canvas(_mutate_judge)
                set_asset_judge_status(aid, "passed" if engine.passes_vetting(j) else "vetoed")

            elif etype == "round_winner":
                winner = ev["winner"]
                nid = winner.get("node_id")
                def _mutate_rw(canvas):
                    node = require_node(canvas["nodes"], nid, winner["asset"]["id"])
                    node["meta"]["is_round_winner"] = True
                    if winner.get("pairwise_note"):
                        node["meta"]["pairwise_note"] = winner["pairwise_note"]

                mutate_job_canvas(_mutate_rw)

            elif etype == "paper_round":
                rd = ev["round_data"]
                r_idx = int(rd["round"])
                parent_id = rd.get("parent_node_id") or source_node_id
                nid = f"node_{uuid.uuid4().hex[:10]}"
                rd["node_id"] = nid
                tool = str(rd.get("editor_tool") or "paper")
                m_after = rd.get("metrics_after") or {}
                proxy = "proxy_cpu" in (rd.get("evaluator_backends") or {}).values()
                if proxy:
                    m_after = {"proxy_" + k: v for k, v in m_after.items()}

                def _mutate_paper(canvas: dict):
                    nodes = canvas.setdefault("nodes", [])
                    edges = canvas.setdefault("edges", [])
                    parent = require_node(nodes, parent_id)
                    px, py = parent["x"], parent["y"]
                    x = px + 390
                    y = py
                    while any(abs(n.get("x", 0) - x) < 120 and abs(n.get("y", 0) - y) < 120 for n in nodes):
                        y += 140
                    score_after = rd.get("score_after", 0.0)
                    score_before = rd.get("score_before", 0.0)
                    gain = rd.get("improvement", 0.0)
                    nodes.append({
                        "id": nid,
                        "type": "edit",
                        "title": f"MCTS R{r_idx} · {tool}",
                        "x": round(x),
                        "y": round(y),
                        "width": 310,
                        "asset_id": rd["asset"]["id"],
                        "image_url": rd["asset"]["url"],
                        "thumb_url": rd["asset"]["thumb_url"],
                        "parent_id": parent_id,
                        "root_source_id": source_node_id,
                        "root_asset_id": asset_id,
                        "job_id": job_id,
                        "meta": {
                            "mode": "paper",
                            "round": r_idx,
                            "editor": tool,
                            "editor_label": f"论文 MCTS · {tool}",
                            "editor_short": tool,
                            "prompt": rd.get("instruction") or "",
                            "paper_score_before": score_before,
                            "paper_score_after": score_after,
                            "paper_improvement": gain,
                            "paper_metrics": m_after,
                            "tool_note": "CPU 近似评分 · 0–10" if proxy else "MCTS 服务评分 · 0–10",
                            "paper_topk": rd.get("topk") or [],
                            "width": rd["asset"].get("width"),
                            "height": rd["asset"].get("height"),
                            "judge": {
                                "faithfulness_ok": rd["faithfulness_ok"] is True,
                                "better_than_original": gain > 0,
                                "aesthetic_score": round(float(score_after), 3),
                                "critique_zh": f"MCTS 综合分 {score_before:.3f} → {score_after:.3f}（{gain:+.3f}）· 指令：{str(rd.get('instruction') or '')[:120]}",
                            },
                            "is_winner": False,
                            "is_round_winner": True,
                        },
                    })
                    edges.append({
                        "id": f"edge_{uuid.uuid4().hex[:10]}",
                        "source": parent_id,
                        "target": nid,
                        "label": f"R{r_idx} {tool} ({gain:+.3f})",
                        "animated": False,
                    })

                mutate_job_canvas(_mutate_paper)
                set_asset_judge_status(rd["asset"]["id"], "passed")
                ev = {k: v for k, v in ev.items() if k != "round_data"}

            _push_event(ev)

        def finish_paper(res):
            winner = res.get("winner")
            compare_node_id = None
            if winner and winner.get("node_id"):
                win_nid = winner["node_id"]
                cmp_id = f"node_{uuid.uuid4().hex[:10]}"
                compare_node_id = cmp_id

                def _finalize_paper(canvas: dict):
                    nodes = canvas.setdefault("nodes", [])
                    edges = canvas.setdefault("edges", [])
                    win_node = require_node(nodes, win_nid, winner["asset"]["id"])
                    win_node["meta"]["is_winner"] = True
                    wx, wy = win_node["x"] + 390, win_node["y"]
                    nodes.append({
                        "id": cmp_id,
                        "type": "compare",
                        "title": "论文 MCTS · Before / After",
                        "x": round(wx),
                        "y": round(wy),
                        "width": 360,
                        "before_asset_id": asset_id,
                        "before_url": asset["url"],
                        "before_thumb_url": asset["thumb_url"],
                        "before_node_id": source_node_id,
                        "after_asset_id": winner["asset"]["id"],
                        "after_url": winner["asset"]["url"],
                        "after_thumb_url": winner["asset"]["thumb_url"],
                        "after_node_id": win_nid,
                        "job_id": job_id,
                        "meta": {
                            "mode": "paper",
                            "score": round(float(res.get("final_score") or 0.0), 3),
                            "critique_zh": (
                                f"论文 MCTS 完成：接受 {res.get('edits_applied', 0)} 轮，"
                                f"综合分 {res.get('initial_score', 0):.3f} → {res.get('final_score', 0):.3f}"
                                f"（{res.get('improvement', 0):+.3f}）"
                            ),
                            "editor_short": winner.get("editor_tool", "paper"),
                            "width": winner["asset"].get("width"),
                            "height": winner["asset"].get("height"),
                            "total_sec": res.get("total_sec"),
                        },
                    })
                    edges.append({
                        "id": f"edge_{uuid.uuid4().hex[:10]}",
                        "source": win_nid,
                        "target": cmp_id,
                        "label": "论文终稿对比",
                        "animated": True,
                    })

                mutate_job_canvas(_finalize_paper)
                add_chat_message(
                    pid,
                    "assistant",
                    (
                        f"📄 **论文 MCTS 完成**（耗时 {res['total_sec']}s · {_cost_label(res)}）\n"
                        f"- 综合分：**{res.get('initial_score', 0):.3f} → {res.get('final_score', 0):.3f}**（`{res.get('improvement', 0):+.3f}`）\n"
                        f"- 接受编辑轮次：{res.get('edits_applied', 0)} 轮（工具：`{winner.get('editor_tool', '-')}`）\n"
                        f"- 已在画布生成 MCTS 演进链与 Before/After 对比节点。"
                    ),
                    meta={
                        "job_id": job_id,
                        "winner_node_id": win_nid,
                        "winner_asset_id": winner["asset"]["id"],
                        "winner_url": winner["asset"]["thumb_url"],
                        "compare_node_id": compare_node_id,
                    },
                )
            else:
                add_chat_message(
                    pid,
                    "assistant",
                    (
                        f"📄 **论文 MCTS 完成（保留原图）**（耗时 {res['total_sec']}s · {_cost_label(res)}）\n"
                        f"- 初始综合分 `{res.get('initial_score', 0):.3f}`，本轮搜索未接受任何候选，保留原图。"
                    ),
                    meta={"job_id": job_id, "all_reverted": True},
                )

            summary_result = {
                "mode": "paper",
                "total_sec": res["total_sec"],
                "initial_score": res.get("initial_score"),
                "final_score": res.get("final_score"),
                "improvement": res.get("improvement"),
                "edits_applied": res.get("edits_applied", 0),
                "winner_node_id": winner.get("node_id") if winner else None,
                "winner_asset_id": winner["asset"]["id"] if winner else None,
                "compare_node_id": compare_node_id,
                "all_reverted": bool(res.get("all_reverted")),
                **{k: res[k] for k in ("effective_params", "paper_mcts_engine", "evaluator_backends",
                                       "session_exit_kind", "tree_summary", "action_memory") if k in res},
                **{k: res[k] for k in ("zero_api_cost", "used_cloud_api", "providers_used")},
            }
            _push_event({
                "type": "done",
                "message": (
                    f"论文 MCTS 完成（{res['total_sec']}s，综合分 {res.get('initial_score', 0):.3f} → {res.get('final_score', 0):.3f}）"
                ),
            })
            update_job_row(job_id, status="done", stage="done", events=events, result=summary_result)

        def finish_fast(res):
            winner = res.get("winner")
            compare_node_id = None
            if winner and winner.get("node_id"):
                win_nid = winner["node_id"]
                cmp_id = f"node_{uuid.uuid4().hex[:10]}"
                compare_node_id = cmp_id
                wmeta = winner.get("meta") or {}

                def _finalize_canvas(canvas: dict):
                    nodes = canvas.setdefault("nodes", [])
                    edges = canvas.setdefault("edges", [])
                    win_node = require_node(nodes, win_nid, winner["asset"]["id"])
                    win_node["meta"]["is_winner"] = True
                    if winner.get("pairwise_note"):
                        win_node["meta"]["pairwise_note"] = winner["pairwise_note"]
                    wx, wy = win_node["x"] + 380, win_node["y"]
                    nodes.append({
                        "id": cmp_id,
                        "type": "compare",
                        "title": "Before / After 对比",
                        "x": round(wx),
                        "y": round(wy),
                        "width": 360,
                        "before_asset_id": asset_id,
                        "before_url": asset["url"],
                        "before_thumb_url": asset["thumb_url"],
                        "before_node_id": source_node_id,
                        "after_asset_id": winner["asset"]["id"],
                        "after_url": winner["asset"]["url"],
                        "after_thumb_url": winner["asset"]["thumb_url"],
                        "after_node_id": win_nid,
                        "job_id": job_id,
                        "meta": {
                            "score": (winner.get("judge") or {}).get("aesthetic_score"),
                            "critique_zh": (winner.get("judge") or {}).get("critique_zh", ""),
                            "pairwise_note": winner.get("pairwise_note", ""),
                            "editor_short": winner.get("editor_short", ""),
                            "infer_width": wmeta.get("infer_width"),
                            "infer_height": wmeta.get("infer_height"),
                            "width": winner["asset"].get("width"),
                            "height": winner["asset"].get("height"),
                            "total_sec": res.get("total_sec"),
                        },
                    })
                    edges.append({
                        "id": f"edge_{uuid.uuid4().hex[:10]}",
                        "source": win_nid,
                        "target": cmp_id,
                        "label": "最终对比",
                        "animated": True,
                    })

                mutate_job_canvas(_finalize_canvas)

                j = winner.get("judge") or {}
                pair_line = f"\n- 两两对比：{winner['pairwise_note']}" if winner.get("pairwise_note") else ""
                src_badge = _cost_label(res)
                add_chat_message(
                    pid,
                    "assistant",
                    (
                        f"✨ **精修完成**（{src_badge} · 耗时 {res['total_sec']}s）\n"
                        f"- 胜出模型：`{winner['editor_label']}`（评分 **{j.get('aesthetic_score', '-')}/10**，Seed `{wmeta.get('seed', '-')}`）\n"
                        f"- 评判说明：{j.get('critique_zh', '画面光影与色彩层次明显提升')}{pair_line}\n"
                        f"- 已在画布生成探索分支并自动创建 Before/After 滑块对比节点。"
                    ),
                    meta={
                        "job_id": job_id,
                        "winner_node_id": win_nid,
                        "winner_asset_id": winner["asset"]["id"],
                        "winner_url": winner["asset"]["thumb_url"],
                        "compare_node_id": compare_node_id,
                    },
                )
            else:
                # Strict fail-closed: all candidates vetoed
                add_chat_message(
                    pid,
                    "assistant",
                    (
                        f"⚠️ **严格保真拦截**（耗时 {res['total_sec']}s · {_cost_label(res)}）\n"
                        f"- 本次生成的 {len(res.get('candidates', []))} 个候选均未通过保真检查，已按严格规则**保留原图**，不标为胜出成片。\n"
                        f"- 你仍可在画布上点开各候选查看具体否决原因，或改用「轻精修 / 无损调色」再试。"
                    ),
                    meta={"job_id": job_id, "all_vetoed": True},
                )

            summary_result = {
                "total_sec": res["total_sec"],
                "rounds_completed": res["rounds_completed"],
                "winner_node_id": winner.get("node_id") if winner else None,
                "winner_asset_id": winner["asset"]["id"] if winner else None,
                "compare_node_id": compare_node_id,
                "candidate_count": len(res.get("candidates", [])),
                "all_vetoed": bool(res.get("all_vetoed")),
                **{k: res[k] for k in ("zero_api_cost", "used_cloud_api", "providers_used")},
            }
            _push_event({
                "type": "done",
                "message": "全部候选未通过保真检查，已保留原图" if res.get("all_vetoed") else f"全部完成（{res['total_sec']}s）",
            })
            update_job_row(job_id, status="done", stage="done", events=events, result=summary_result)

        def finish_failure(exc):
            with CANCEL_LOCK:
                job = get_job(job_id)
                if not job or job["status"] != "running":
                    return
                cancelled = (isinstance(exc, engine.JobCancelledError) or cancel_ev.is_set()
                             or job["stage"] == "cancelling")
                status = "cancelled" if cancelled else "error"
                error = switch_hub.sanitize_response(str(exc), [
                    p.get("api_key") for p in (sctx or {}).get("profiles", [])
                ])
                events[:] = job["events"]
                _push_event({"type": status, "message": "任务已停止" if cancelled else f"任务失败：{error}"})

                def remove_pending(canvas):
                    ids = [node["id"] for node in canvas["nodes"] if node.get("job_id") == job_id
                           and node.get("type") == "edit" and not node.get("meta", {}).get("judge")]
                    apply_canvas_op(canvas, {"op": "delete_nodes", "ids": ids}, pid)

                try:
                    if cand_node_map:
                        update_project_canvas(pid, remove_pending)
                except KeyError:
                    pass  # Project deletion also removes the graph.
                finally:
                    update_job_row(job_id, status=status, stage=status, events=events,
                                   result=usage.summary(), error=error)

        ctx_tok = switch_hub.set_switch_context(sctx)
        usage_token = engine.USAGE.set(usage)
        try:
            with CANCEL_LOCK:
                require_running()
            # A queued source can disappear before any provider is called.
            resolve_source_node_and_asset(pid, source_node_id, asset_id)
            if mode == "paper":
                res = engine.run_paper_mcts(
                    Path(asset["abs_path"]),
                    save_image_fn=lambda img_bytes, fname: save_asset(pid, img_bytes, fname, source_type="generated"),
                    on_event=on_event,
                    user_instruction=instruction,
                    **paper_cfg,
                    source_node_id=source_node_id,
                    cancel_event=cancel_ev,
                )
            else:
                res = engine.run_photoagent_pipeline(
                    Path(asset["abs_path"]),
                    save_image_fn=lambda img_bytes, fname: save_asset(pid, img_bytes, fname, source_type="generated"),
                    on_event=on_event,
                    ref_image_paths=valid_ref_paths or None,
                    user_instruction=instruction,
                    gear=gear,
                    style=style,
                    lut=lut,
                    lut_strength=lut_strength,
                    quality=quality,
                    editors=editors,
                    auto_route=bool(auto_route),
                    source_node_id=source_node_id,
                    override_prompt=override_prompt,
                    override_seed=override_seed,
                    cancel_event=cancel_ev,
                    cached_health=health,
                )
            # No network or inference under this lock. Cancellation and completion
            # compete here before any winner, comparison or completion message.
            with CANCEL_LOCK:
                require_running()
                if mode == "paper":
                    finish_paper(res)
                else:
                    finish_fast(res)
        except Exception as exc:
            finish_failure(exc)
        finally:
            engine.USAGE.reset(usage_token)
            switch_hub.reset_switch_context(ctx_tok)
            with CANCEL_LOCK:
                CANCEL_EVENTS.pop(job_id, None)
            with PROJECT_LIFE_COND:
                rem = ACTIVE_PROJECT_WORKERS.get(pid, 1) - 1
                if rem <= 0:
                    ACTIVE_PROJECT_WORKERS.pop(pid, None)
                    if not get_project(pid):
                        DELETING_PROJECTS.discard(pid)
                else:
                    ACTIVE_PROJECT_WORKERS[pid] = rem
                PROJECT_LIFE_COND.notify_all()

    JOB_EXECUTOR.submit(_worker)
    return get_job(job_id)


_CLUSTER_REFRESH_LOCK = threading.Lock()
_CLUSTER_REFRESHING = False
_STATIC_MEM_CACHE: Dict[str, Tuple[int, int, str, bytes, Optional[bytes]]] = {}
_STATIC_CACHE_LOCK = threading.Lock()
_COMPRESSIBLE_EXTS = {".css", ".js", ".html", ".svg", ".json", ".txt"}


def _cold_cluster_placeholder() -> dict:
    return {
        "ts": 0.0,
        "vlm": {"id": engine.VLM_MODEL, "label": engine.VLM_MODEL, "online": False},
        "paper_mcts_engine": "remote" if engine.PAPER_MCTS_URL else "builtin_inprocess",
        "paper": {"id": "paper_mcts", "label": "PhotoAgent MCTS" if engine.PAPER_MCTS_URL else "MCTS · CPU proxies",
                  "online": not engine.PAPER_MCTS_URL},
        "editors": [engine.public_editor(ed) for ed in engine.LOCAL_EDITORS.values()],
        "ready_editors": ["pil_light"],
        "all_online": False,
        "warming": True,
    }


def _trigger_cluster_refresh_async() -> None:
    global _CLUSTER_REFRESHING
    with _CLUSTER_REFRESH_LOCK:
        if _CLUSTER_REFRESHING:
            return
        _CLUSTER_REFRESHING = True

    def _bg():
        global _CLUSTER_REFRESHING
        try:
            data = engine.probe_local_services()
            CLUSTER_CACHE["ts"] = time.time()
            CLUSTER_CACHE["data"] = data
        except Exception:
            pass
        finally:
            with _CLUSTER_REFRESH_LOCK:
                _CLUSTER_REFRESHING = False

    threading.Thread(target=_bg, name="cluster-probe-bg", daemon=True).start()


def get_cached_cluster_status(force: bool = False) -> dict:
    now = time.time()
    cached = CLUSTER_CACHE.get("data")
    age = now - float(CLUSTER_CACHE.get("ts") or 0.0)
    if not force:
        if cached:
            if age >= 25.0:
                _trigger_cluster_refresh_async()
            return cached
        _trigger_cluster_refresh_async()
        return _cold_cluster_placeholder()
    data = engine.probe_local_services()
    CLUSTER_CACHE["ts"] = time.time()
    CLUSTER_CACHE["data"] = data
    return data


def parse_multipart_single_file(content_type: str, body: bytes) -> Tuple[str, bytes, Dict[str, str]]:
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header + body)
    filename = "upload.png"
    file_bytes = b""
    fields: Dict[str, str] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            disp = part.get_content_disposition()
            name = part.get_param("name", header="content-disposition") or ""
            fname = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if fname or (disp == "form-data" and name == "file"):
                filename = fname or filename
                file_bytes = payload
            elif name:
                fields[name] = payload.decode("utf-8", errors="replace")
    return filename, file_bytes, fields


def _clean_finite_float(val: Any, lo: float = -1e9, hi: float = 1e9, ndigits: Optional[int] = 4) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    fv = max(lo, min(hi, fv))
    return round(fv, ndigits) if ndigits is not None else fv


def _clean_int(val: Any, lo: int = -1_000_000_000, hi: int = 1_000_000_000) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return None
        iv = int(round(fv))
    except (TypeError, ValueError):
        return None
    return max(lo, min(hi, iv))


def _sanitize_judge_dict(raw_j: Any) -> Optional[dict]:
    if not isinstance(raw_j, dict):
        return None
    if not isinstance(raw_j.get("faithfulness_ok"), bool):
        return None
    score = engine._parse_strict_float(raw_j.get("aesthetic_score"), 0, 10)
    if score is None:
        return None
    out: Dict[str, Any] = {
        "faithfulness_ok": raw_j["faithfulness_ok"],
        "aesthetic_score": score,
        "critique_zh": str(raw_j.get("critique_zh") or "")[:400],
        "veto_reason": str(raw_j.get("veto_reason") or "")[:300],
        "next_refinement_hint": str(raw_j.get("next_refinement_hint") or "")[:300],
    }
    if isinstance(raw_j.get("better_than_original"), bool):
        out["better_than_original"] = raw_j["better_than_original"]
    for fk, (lo, hi) in (
        ("improvement_delta", (-10.0, 10.0)),
        ("ugc_score", (-10.0, 20.0)),
        ("ugc_orig", (-10.0, 20.0)),
        ("ugc_delta", (-20.0, 20.0)),
    ):
        fv = _clean_finite_float(raw_j.get(fk), lo, hi, 3)
        if fv is not None:
            out[fk] = fv
    for ik in ("people_count_orig", "people_count_edit"):
        iv = engine._parse_strict_int(raw_j.get(ik), 0, 10000)
        if iv is not None:
            out[ik] = iv
    return out


def _sanitize_node_meta(raw_meta: Any) -> dict:
    """Whitelist and type-validate every node.meta field to eliminate stored XSS."""
    if not isinstance(raw_meta, dict):
        return {}
    out: Dict[str, Any] = {}
    str_limits = {
        "mode": 24,
        "editor": 128,
        "editor_label": 80,
        "editor_short": 128,
        "gear": 24,
        "style": 48,
        "style_label": 80,
        "scene_category": 32,
        "scene_type": 64,
        "subject_lock": 200,
        "plan_summary": 400,
        "prompt": 4000,
        "lut": 48,
        "pairwise_note": 300,
        "critique_zh": 400,
        "tool_note": 400,
    }
    for k, max_len in str_limits.items():
        if k in raw_meta and raw_meta[k] is not None:
            if k == "editor" and len(str(raw_meta[k])) > max_len:
                raise ValueError("编辑器标识过长")
            out[k] = str(raw_meta[k])[:max_len]

    int_limits = {
        "round": (0, 50),
        "seed": (0, 2**53),
        "steps": (1, 500),
        "infer_width": (1, 32768),
        "infer_height": (1, 32768),
        "width": (1, 65536),
        "height": (1, 65536),
        "size_bytes": (0, 10**10),
    }
    for k, (lo, hi) in int_limits.items():
        iv = _clean_int(raw_meta.get(k), lo, hi)
        if iv is not None:
            out[k] = iv

    float_limits = {
        "elapsed_sec": (0.0, 86400.0, 3),
        "lut_strength": (0.0, 1.0, 3),
        "score": (0.0, 10.0, 3),
        "total_sec": (0.0, 86400.0, 3),
        "rotate_deg": (-180.0, 180.0, 2),
        "paper_score_before": (-10.0, 20.0, 4),
        "paper_score_after": (-10.0, 20.0, 4),
        "paper_improvement": (-20.0, 20.0, 4),
        "ugc_score": (-10.0, 20.0, 3),
        "ugc_delta": (-20.0, 20.0, 3),
    }
    for k, (lo, hi, nd) in float_limits.items():
        fv = _clean_finite_float(raw_meta.get(k), lo, hi, nd)
        if fv is not None:
            out[k] = fv

    for bk in ("restored_to_orig", "masked", "is_winner", "is_round_winner", "starred", "manual_tool"):
        if bk in raw_meta and raw_meta[bk] is not None:
            out[bk] = engine._parse_strict_bool(raw_meta[bk], False)

    if isinstance(raw_meta.get("issues"), list):
        out["issues"] = [str(x)[:200] for x in raw_meta["issues"][:8] if x is not None]

    if isinstance(raw_meta.get("crop_box"), list) and len(raw_meta["crop_box"]) == 4:
        cbox = [_clean_finite_float(v, -100000.0, 100000.0, 2) for v in raw_meta["crop_box"]]
        if all(v is not None for v in cbox):
            out["crop_box"] = cbox

    if isinstance(raw_meta.get("adjustments"), dict):
        adj_clean: Dict[str, Any] = {}
        for ak, av in list(raw_meta["adjustments"].items())[:20]:
            sk = re.sub(r"[^A-Za-z0-9_]", "", str(ak))[:32]
            if not sk:
                continue
            if isinstance(av, bool):
                adj_clean[sk] = av
            elif isinstance(av, (int, float)):
                fv = _clean_finite_float(av, -1000.0, 1000.0, 3)
                if fv is not None:
                    adj_clean[sk] = fv
            elif isinstance(av, str):
                adj_clean[sk] = av[:64]
        if adj_clean:
            out["adjustments"] = adj_clean

    if isinstance(raw_meta.get("testset"), dict):
        ts = raw_meta["testset"]
        ts_idx = _clean_int(ts.get("idx"), 0, 100000)
        if ts_idx is not None:
            out["testset"] = {
                "idx": ts_idx,
                "sample_id": str(ts.get("sample_id") or "")[:80],
                "category": str(ts.get("category") or "")[:40],
                "category_label": str(ts.get("category_label") or "")[:40],
            }

    if isinstance(raw_meta.get("paper_metrics"), dict):
        pm_clean = {}
        for mk, mv in list(raw_meta["paper_metrics"].items())[:12]:
            sk = re.sub(r"[^A-Za-z0-9_]", "", str(mk))[:32]
            fv = _clean_finite_float(mv, -100.0, 100.0, 4)
            if sk and fv is not None:
                pm_clean[sk] = fv
        if pm_clean:
            out["paper_metrics"] = pm_clean

    if isinstance(raw_meta.get("paper_topk"), list):
        tk_list = []
        for item in raw_meta["paper_topk"][:10]:
            if not isinstance(item, dict):
                continue
            ms = _clean_finite_float(item.get("mean_score"), -100.0, 100.0, 4)
            gn = _clean_finite_float(item.get("gain"), -100.0, 100.0, 4)
            tk_list.append({
                "tool": str(item.get("tool") or "")[:40],
                "mean_score": ms if ms is not None else 0.0,
                "gain": gn if gn is not None else 0.0,
                "description": str(item.get("description") or "")[:240],
            })
        if tk_list:
            out["paper_topk"] = tk_list

    clean_judge = _sanitize_judge_dict(raw_meta.get("judge"))
    out["judge"] = clean_judge
    if not engine.passes_vetting(clean_judge):
        for key in ("is_winner", "is_round_winner"):
            if key in out:
                out[key] = False
    return out


def _sanitize_canvas_node(node: dict, project_id: str) -> Optional[dict]:
    """Neutralize stored XSS by whitelisting node fields, meta, and verified DB asset URLs."""
    if not isinstance(node, dict) or not node.get("id"):
        return None
    nid = re.sub(r"[^A-Za-z0-9_-]", "", str(node["id"]))[:64]
    if not nid:
        return None
    ntype = node.get("type") if node.get("type") in ("source", "edit", "compare") else "source"
    x_val = _clean_finite_float(node.get("x", 100), -500000.0, 500000.0, 0)
    y_val = _clean_finite_float(node.get("y", 100), -500000.0, 500000.0, 0)
    w_val = _clean_int(node.get("width"), 200, 640)
    clean: Dict[str, Any] = {
        "id": nid,
        "type": ntype,
        "title": str(node.get("title") or "")[:120],
        "x": int(x_val if x_val is not None else 100),
        "y": int(y_val if y_val is not None else 100),
        "width": w_val if w_val is not None else (360 if ntype == "compare" else 296),
        "meta": _sanitize_node_meta(node.get("meta")),
    }
    for opt_id_key in ("parent_id", "root_source_id", "root_asset_id", "job_id", "before_node_id", "after_node_id"):
        raw_v = str(node.get(opt_id_key) or "").strip()
        if raw_v and ID_RE.fullmatch(raw_v):
            clean[opt_id_key] = raw_v

    def _safe_urls(aid_val: Any) -> Tuple[str, str, str]:
        aid = str(aid_val or "").strip()
        if not aid:
            return "", "", ""
        ast = get_asset(aid)
        if not ast or ast["project_id"] != project_id:
            return "", "", ""
        return ast["id"], f"api/assets/{ast['id']}/file", f"api/assets/{ast['id']}/thumb"

    if ntype == "compare":
        b_id, b_url, b_thumb = _safe_urls(node.get("before_asset_id"))
        a_id, a_url, a_thumb = _safe_urls(node.get("after_asset_id"))
        if not b_id or not a_id:
            return None
        clean["before_asset_id"], clean["before_url"], clean["before_thumb_url"] = b_id, b_url, b_thumb
        clean["after_asset_id"], clean["after_url"], clean["after_thumb_url"] = a_id, a_url, a_thumb
    else:
        aid, url, thumb = _safe_urls(node.get("asset_id"))
        if not aid:
            return None
        clean["asset_id"], clean["image_url"], clean["thumb_url"] = aid, url, thumb
    return clean


def _restore_presentation(node, current):
    # Layout snapshots are untrusted. A live node owns its asset, ancestry and
    # verdict. A deleted node without a live binding can only restore a copy.
    if current:
        clean = dict(current)
        for key in ("title", "x", "y", "width"):
            clean[key] = node[key]
        clean["meta"] = {**(current.get("meta") or {}), "starred": node["meta"].get("starred", False)}
        return clean
    node.pop("job_id", None)
    for key in ("judge", "is_winner", "is_round_winner", "pairwise_note", "score", "critique_zh",
                "paper_score_before", "paper_score_after", "paper_improvement", "paper_metrics",
                "paper_topk", "ugc_score", "ugc_delta"):
        node["meta"].pop(key, None)
    return node


def _extract_pref_fields(node: dict) -> Optional[dict]:
    """Extract preference-learning attributes from an edited canvas node."""
    if not isinstance(node, dict):
        return None
    meta = node.get("meta") if isinstance(node.get("meta"), dict) else {}
    ntype = str(node.get("type") or "").strip().lower()
    style = meta.get("style") or meta.get("chosen_style")
    lut = meta.get("lut") or meta.get("recommended_lut")
    adjustments = meta.get("lossless_adjustments") or meta.get("adjustments")
    if not lut and isinstance(adjustments, dict):
        lut = adjustments.get("lut")
    gear = meta.get("gear")
    editor = meta.get("editor_id") or meta.get("editor_tool") or meta.get("editor")
    prompt = meta.get("prompt") or meta.get("instruction") or ""
    if ntype == "original" and not any((style, lut, gear, editor, adjustments, prompt)):
        return None
    if not any((style, lut, gear, editor, adjustments, prompt)):
        return None
    return {
        "scene": str(meta.get("scene_category") or meta.get("scene") or "general"),
        "style": str(style) if style else None,
        "lut": str(lut) if lut else None,
        "gear": str(gear) if gear else None,
        "editor": str(editor) if editor else None,
        "prompt": str(prompt) if prompt else "",
        "adjustments": adjustments if isinstance(adjustments, dict) else None,
    }


def _record_pref_from_node(
    node: dict,
    action: str,
    *,
    sibling_nodes: Optional[List[dict]] = None,
) -> None:
    try:
        fields = _extract_pref_fields(node)
        if not fields:
            return
        rejected_siblings = []
        for sib in sibling_nodes or []:
            if not isinstance(sib, dict) or sib.get("id") == node.get("id"):
                continue
            sf = _extract_pref_fields(sib)
            if sf:
                rejected_siblings.append(sf)
        upm = engine.get_user_pref_memory()
        upm.record_feedback(
            action,
            scene=fields["scene"],
            style=fields["style"],
            lut=fields["lut"],
            gear=fields["gear"],
            editor=fields["editor"],
            prompt=fields["prompt"],
            adjustments=fields["adjustments"],
            rejected_siblings=rejected_siblings or None,
        )
    except Exception:
        pass


def apply_canvas_op(canvas: dict, op: dict, project_id: str) -> None:
    kind = str(op.get("op") or "").strip()
    nodes = canvas.setdefault("nodes", [])
    edges = canvas.setdefault("edges", [])

    if kind == "move_node":
        nid = str(op.get("id") or "")
        for n in nodes:
            if n["id"] == nid:
                n["x"] = round(float(op["x"]))
                n["y"] = round(float(op["y"]))
                return
    elif kind == "batch_move":
        moves = op.get("moves") or {}
        if isinstance(moves, dict):
            for n in nodes:
                if n["id"] in moves and isinstance(moves[n["id"]], dict):
                    n["x"] = round(float(moves[n["id"]]["x"]))
                    n["y"] = round(float(moves[n["id"]]["y"]))
    elif kind == "resize_nodes":
        widths = op.get("widths") or {}
        if isinstance(widths, dict):
            for n in nodes:
                if n["id"] in widths:
                    n["width"] = max(200, min(640, int(round(float(widths[n["id"]])))))
    elif kind == "star_nodes":
        stars = op.get("stars") or {}
        if isinstance(stars, dict):
            for n in nodes:
                if n["id"] in stars:
                    n.setdefault("meta", {})["starred"] = bool(stars[n["id"]])
    elif kind == "delete_nodes":
        del_ids = {str(i) for i in (op.get("ids") or [])}
        if del_ids:
            canvas["nodes"] = [n for n in nodes if n["id"] not in del_ids]
            canvas["edges"] = [e for e in edges if e.get("source") not in del_ids and e.get("target") not in del_ids]
    elif kind == "add_node":
        node = _sanitize_canvas_node(op.get("node"), project_id)
        if node and not any(n["id"] == node["id"] for n in nodes):
            nodes.append(_restore_presentation(node, None))
    elif kind == "add_compare":
        src_id = str(op.get("before_node_id") or "")
        dst_id = str(op.get("after_node_id") or "")
        n_before = next((n for n in nodes if n["id"] == src_id), None)
        n_after = next((n for n in nodes if n["id"] == dst_id), None)
        if not n_before or not n_after or not n_before.get("asset_id") or not n_after.get("asset_id"):
            raise ValueError("对比节点必须连接两个有效的图片节点")
        cmp_id = validate_id(op["id"]) if op.get("id") else f"node_{uuid.uuid4().hex[:10]}"
        if any(n["id"] == cmp_id for n in nodes):
            raise ValueError("节点编号重复")
        x = round(max(n_before["x"], n_after["x"]) + 380)
        y = round((n_before["y"] + n_after["y"]) / 2)
        nodes.append({
            "id": cmp_id,
            "type": "compare",
            "title": f"对比 · {n_before.get('title', 'A')} vs {n_after.get('title', 'B')}",
            "x": x,
            "y": y,
            "width": 360,
            "before_asset_id": n_before["asset_id"],
            "before_url": n_before.get("image_url") or f"api/assets/{n_before['asset_id']}/file",
            "before_thumb_url": n_before.get("thumb_url") or f"api/assets/{n_before['asset_id']}/thumb",
            "before_node_id": src_id,
            "after_asset_id": n_after["asset_id"],
            "after_url": n_after.get("image_url") or f"api/assets/{n_after['asset_id']}/file",
            "after_thumb_url": n_after.get("thumb_url") or f"api/assets/{n_after['asset_id']}/thumb",
            "after_node_id": dst_id,
            "meta": {
                "score": (n_after.get("meta") or {}).get("judge", {}).get("aesthetic_score") if isinstance((n_after.get("meta") or {}).get("judge"), dict) else None,
                "critique_zh": (n_after.get("meta") or {}).get("judge", {}).get("critique_zh", "") if isinstance((n_after.get("meta") or {}).get("judge"), dict) else "",
                "editor_short": (n_after.get("meta") or {}).get("editor_short", ""),
            },
        })
        edges.append({
            "id": f"edge_{uuid.uuid4().hex[:10]}",
            "source": dst_id,
            "target": cmp_id,
            "label": "手动对比",
            "animated": False,
        })
    elif kind == "update_viewport":
        vp = op.get("viewport")
        if isinstance(vp, dict):
            canvas["viewport"] = {
                "x": round(float(vp.get("x", 80)), 1),
                "y": round(float(vp.get("y", 80)), 1),
                "zoom": max(0.15, min(3.0, round(float(vp.get("zoom", 0.9)), 3))),
            }
    elif kind == "restore_snapshot":
        snap = op.get("canvas")
        if isinstance(snap, dict) and isinstance(snap.get("nodes"), list) and isinstance(snap.get("edges"), list):
            cur_by_id = {n["id"]: n for n in nodes if isinstance(n, dict) and n.get("id")}
            raw_known = op.get("known_ids")
            if not isinstance(raw_known, list):
                raw_known = snap.get("known_ids")
            known_ids = {str(x) for x in raw_known} if isinstance(raw_known, list) else None

            sanitized_nodes = []
            snap_ids = set()
            for raw_n in snap["nodes"]:
                cn = _sanitize_canvas_node(raw_n, project_id)
                if cn and cn["id"] not in snap_ids:
                    cur_n = cur_by_id.get(cn["id"])
                    if not cur_n and cn.get("job_id") and cn["type"] == "edit" and not cn["meta"].get("judge"):
                        continue  # Never resurrect a cancelled placeholder.
                    sanitized_nodes.append(_restore_presentation(cn, cur_n))
                    snap_ids.add(cn["id"])

            # Only an ID recorded in the snapshot base may be removed by undo.
            preserved = set()
            for cur_n in nodes:
                cid = cur_n.get("id")
                if cid and cid not in snap_ids and (known_ids is None or cid not in known_ids):
                    sanitized_nodes.append(cur_n)
                    preserved.add(cid)
                    snap_ids.add(cid)

            sanitized_edges = []
            seen_e = set()
            for e in snap["edges"]:
                if not isinstance(e, dict):
                    continue
                src = str(e.get("source") or "")
                tgt = str(e.get("target") or "")
                if src in snap_ids and tgt in snap_ids:
                    eid = re.sub(r"[^A-Za-z0-9_-]", "", str(e.get("id") or ""))[:64] or f"edge_{uuid.uuid4().hex[:10]}"
                    if eid not in seen_e:
                        sanitized_edges.append({
                            "id": eid,
                            "source": src,
                            "target": tgt,
                            "label": str(e.get("label") or "")[:80],
                            "animated": bool(e.get("animated", False)),
                        })
                        seen_e.add(eid)
            for cur_e in edges:
                if cur_e.get("id") not in seen_e and cur_e.get("source") in snap_ids and cur_e.get("target") in snap_ids:
                    if (cur_e.get("source") in preserved or cur_e.get("target") in preserved
                            or cur_by_id.get(cur_e.get("target"), {}).get("job_id")):
                        sanitized_edges.append(cur_e)
                        seen_e.add(cur_e.get("id"))
            canvas["nodes"] = sanitized_nodes
            canvas["edges"] = sanitized_edges
            vp = snap.get("viewport")
            if isinstance(vp, dict):
                vx = _clean_finite_float(vp.get("x", 80), -500000.0, 500000.0, 1)
                vy = _clean_finite_float(vp.get("y", 80), -500000.0, 500000.0, 1)
                vz = _clean_finite_float(vp.get("zoom", 0.9), 0.15, 3.0, 3)
                canvas["viewport"] = {
                    "x": vx if vx is not None else 80.0,
                    "y": vy if vy is not None else 80.0,
                    "zoom": vz if vz is not None else 0.9,
                }
    else:
        raise ValueError(f"Unsupported canvas op: {kind}")


class ExportTooLarge(ValueError):
    pass


class _CappedExport(tempfile.SpooledTemporaryFile):
    def write(self, data):
        # Includes local headers, file data and the ZIP central directory.
        if self.tell() + len(data) > MAX_EXPORT_BYTES:
            raise ExportTooLarge("导出文件超过大小限制")
        return super().write(data)


def build_export(buf, pid, nodes):
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as archive:
        for idx, node in enumerate(nodes[:60], 1):
            asset = get_asset(node["asset_id"])
            if not asset or asset["project_id"] != pid:
                continue
            path = Path(asset["abs_path"])
            if not path.is_file():
                continue
            if path.stat().st_size + buf.tell() > MAX_EXPORT_BYTES:
                raise ExportTooLarge("导出文件超过大小限制")
            title = re.sub(r"[^a-zA-Z0-9._一-鿿-]+", "_", str(node.get("title") or ""))[:48]
            archive.write(path, arcname=f"{idx:02d}_{title or 'photo'}{path.suffix}")
    size = buf.tell()
    buf.seek(0)
    return size


class PhotoAgentHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30.0

    def setup(self):
        super().setup()
        try:
            self.request.settimeout(self.timeout)
        except Exception:
            pass

    def log_message(self, fmt, *args):
        # Never log query strings, arbitrary paths, headers or request bodies.
        print(f"[photoagent-web] {self.address_string()} {getattr(self, 'command', '-')}", flush=True)

    def _norm_path(self) -> Tuple[str, str, Dict[str, List[str]]]:
        parsed = urllib.parse.urlsplit(self.path)
        raw_path = parsed.path
        norm = raw_path
        if norm == PUBLIC_PREFIX:
            norm = "/"
        elif norm.startswith(PUBLIC_PREFIX + "/"):
            norm = norm[len(PUBLIC_PREFIX) :]
        qs = urllib.parse.parse_qs(parsed.query)
        return raw_path, norm, qs

    def _cookie_header(self, value: str, max_age: int = SESSION_TTL_SEC, cpath: str = "/") -> str:
        proto = self.headers.get("X-Forwarded-Proto", "")
        host = self.headers.get("X-Forwarded-Host", "") or self.headers.get("Host", "")
        sec = "; Secure" if (proto == "https" or ".ts.net" in host) else ""
        return f"pa_studio_session={value}; Path={cpath}; Max-Age={max_age}; HttpOnly; SameSite=Lax{sec}"

    def _client_rate_key(self) -> str:
        xff = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        return xff or (self.client_address[0] if self.client_address else "local")

    def _has_bearer(self):
        auth = self.headers.get("Authorization", "").strip()
        return (auth.lower().startswith("bearer ") and bool(ACCESS_TOKEN)
                and hmac.compare_digest(auth[7:].strip().encode(), ACCESS_TOKEN.encode()))

    def _has_session(self):
        return any(verify_session_cookie(value) for value in re.findall(
            r"(?:^|;\s*)pa_studio_session=([^;\s]+)", self.headers.get("Cookie", "")
        ))

    def _is_authenticated(self) -> bool:
        return not REQUIRE_AUTH or self._has_bearer() or self._has_session()

    def _has_owner_token(self):
        return bool(OWNER_ADMIN_TOKEN) and hmac.compare_digest(
            self.headers.get("X-Owner-Token", "").encode(), OWNER_ADMIN_TOKEN.encode()
        )

    def _check_csrf(self):
        if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
            return True
        host = (self.headers.get("X-Forwarded-Host") or self.headers.get("Host", "")).strip().lower()
        matched = False
        for name in ("Origin", "Referer"):
            if name not in self.headers:
                continue
            if len(self.headers.get_all(name)) != 1:
                return False
            try:
                src = urllib.parse.urlsplit(self.headers[name])
                proto = self.headers.get("X-Forwarded-Proto", "").strip().lower()
                if (not host or src.scheme not in ("http", "https") or src.username is not None
                        or (proto and proto != src.scheme)
                        or src.netloc.lower() != host or "\\" in src.netloc):
                    return False
            except ValueError:
                return False
            matched = True
        if matched or self._has_bearer() or self._has_owner_token() or not self._has_session():
            return True
        return bool(self.headers.get("X-Requested-With") or self.headers.get("X-PhotoAgent-CSRF")
                    or self.headers.get("Content-Type", "").split(";")[0].strip().lower() == "application/json")

    def _authorize(self, norm):
        owner_route = norm == "/api/switch/owner_profiles" or norm.startswith("/api/switch/owner_profiles/")
        public = norm in ("/api/auth/login", "/api/auth/logout")
        if not public and (REQUIRE_AUTH or owner_route) and not (self._has_session() or self._has_bearer()):
            status, message = 401, "Unauthorized"
        elif owner_route and not (self._has_owner_token() or (ALLOW_OWNER_ADMIN and not OWNER_ADMIN_TOKEN)):
            status, message = 403, "Owner authorization required"
        elif not self._check_csrf():
            status, message = 403, "CSRF check failed"
        else:
            return True
        self.close_connection = True
        self._send_json({"error": message}, status, {"Connection": "close"})
        return False

    def _accepts_gzip(self) -> bool:
        ae = self.headers.get("Accept-Encoding", "")
        return "gzip" in ae.lower()

    def _send_json(self, payload: Any, status: int = 200, extra_headers: Optional[Dict[str, str]] = None):
        def public(value):
            if isinstance(value, dict):
                return {k: public(v) for k, v in value.items() if k not in ("abs_path", "rel_path", "api_key")}
            if isinstance(value, list):
                return [public(item) for item in value]
            return value
        raw = json.dumps(public(payload), ensure_ascii=False).encode("utf-8")
        use_gz = len(raw) >= 512 and self._accepts_gzip()
        body = gzip.compress(raw, compresslevel=5) if use_gz else raw
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_file(self, path: Path, cache_control: str = "private, max-age=300"):
        if not path.is_file():
            self._send_json({"error": "Not found"}, 404)
            return
        st = path.stat()
        ext = path.suffix.lower()
        key = str(path)
        etag = f'W/"{st.st_size:x}-{st.st_mtime_ns:x}"'
        inm = (self.headers.get("If-None-Match") or "").strip()
        if inm and inm == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            return

        compressible = ext in _COMPRESSIBLE_EXTS and st.st_size >= 512
        use_gz = compressible and self._accepts_gzip()

        data: Optional[bytes] = None
        gz_data: Optional[bytes] = None
        if st.st_size <= 2 * 1024 * 1024:
            with _STATIC_CACHE_LOCK:
                hit = _STATIC_MEM_CACHE.get(key)
                if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
                    _, _, etag, data, gz_data = hit
            if data is None:
                data = path.read_bytes()
                gz_data = gzip.compress(data, compresslevel=6) if compressible else None
                with _STATIC_CACHE_LOCK:
                    if len(_STATIC_MEM_CACHE) > 96:
                        _STATIC_MEM_CACHE.clear()
                    _STATIC_MEM_CACHE[key] = (st.st_mtime_ns, st.st_size, etag, data, gz_data)
        else:
            data = path.read_bytes()
            gz_data = gzip.compress(data, compresslevel=5) if use_gz else None

        ctype, _ = mimetypes.guess_type(key)
        if ext == ".css":
            ctype = "text/css; charset=utf-8"
        elif ext == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif ext == ".html":
            ctype = "text/html; charset=utf-8"
        elif ext == ".svg":
            ctype = "image/svg+xml"
        elif ext == ".webp":
            ctype = "image/webp"
        ctype = ctype or "application/octet-stream"

        body = gz_data if (use_gz and gz_data is not None) else data
        if not (use_gz and gz_data is not None):
            rng_hdr = (self.headers.get("Range") or "").strip()
            m_rng = re.fullmatch(r"bytes=(\d*)-(\d*)", rng_hdr) if rng_hdr else None
            if m_rng and len(body) > 0:
                total_len = len(body)
                s_raw, e_raw = m_rng.group(1), m_rng.group(2)
                if s_raw == "" and e_raw != "":
                    suffix = int(e_raw)
                    start = max(0, total_len - suffix)
                    end = total_len - 1
                else:
                    start = int(s_raw) if s_raw != "" else 0
                    end = int(e_raw) if e_raw != "" else (total_len - 1)
                end = min(end, total_len - 1)
                if start <= end and start < total_len:
                    chunk = body[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("ETag", etag)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Cache-Control", cache_control)
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("ETag", etag)
        if use_gz and gz_data is not None:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        else:
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self, max_bytes: int = MAX_JSON_BYTES) -> bytes:
        clen = int(self.headers.get("Content-Length", "0") or "0")
        if clen < 0:
            raise ValueError("invalid Content-Length")
        if clen > max_bytes:
            self.close_connection = True
            raise ValueError(f"请求体积超限（上限 {max_bytes // (1024 * 1024)} MB）")
        return self.rfile.read(clen) if clen > 0 else b""

    def _read_json(self) -> dict:
        raw = self._read_body(MAX_JSON_BYTES)
        value = json.loads(raw.decode("utf-8") or "{}") if raw else {}
        if not isinstance(value, dict):
            raise ValueError("JSON 请求体必须是对象")
        return value

    def do_HEAD(self):
        _, norm, _ = self._norm_path()
        if norm.startswith("/static/") or norm in ("/", "/index.html", "/api/health", "/api/auth/status", "/api/auth/me"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if norm != "/api/health" else "application/json")
            self.end_headers()
            return
        if self._authorize(norm):
            self.send_response(200)
            self.end_headers()

    def do_GET(self):
        raw_path, norm, qs = self._norm_path()

        if norm == "/api/health":
            self._send_json({"ok": True, "service": "photoagent-web", "port": PORT,
                             "paper_mcts_engine": "remote" if engine.PAPER_MCTS_URL else "builtin_inprocess",
                             "paper_mcts_limits": PAPER_MCTS_LIMITS})
            return

        # Root page shell (serves login gate UI; optional ?token= sets session cookie & redirects cleanly)
        if norm in ("/", "/index.html"):
            host = self.headers.get("X-Forwarded-Host", "") or self.headers.get("Host", "")
            if not re.fullmatch(r"[a-zA-Z0-9.\[\]:_-]+", host):
                host = ""
            under_prefix = (".ts.net" in host) or raw_path.startswith(PUBLIC_PREFIX)
            q_tok = (qs.get("token") or [""])[0].strip()
            if q_tok and hmac.compare_digest(q_tok.encode(), ACCESS_TOKEN.encode()):
                target = f"{PUBLIC_PREFIX}/" if under_prefix else "/"
                self.send_response(302)
                self.send_header("Set-Cookie", self._cookie_header(sign_session_cookie()))
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
            proto = self.headers.get("X-Forwarded-Proto", "").strip() or ("https" if ".ts.net" in host else "http")
            proto = "https" if proto == "https" else "http"
            base_url = f"{proto}://{host}{PUBLIC_PREFIX if under_prefix else ''}/" if host else ""
            if under_prefix:
                html = html.replace("<head>", '<head>\n  <base href="/photoagent/" />', 1)
            if base_url:
                og_img_abs = f"{base_url}static/showcase/og-cover.png"
                html = html.replace('content="static/showcase/og-cover.png"', f'content="{og_img_abs}"')
                html = re.sub(
                    r'(<meta property="og:type" content="[^"]+" />)',
                    rf'\1\n  <meta property="og:url" content="{base_url}" />',
                    html,
                    count=1,
                )
            raw = html.encode("utf-8")
            use_gz = self._accepts_gzip()
            body = gzip.compress(raw, compresslevel=5) if use_gz else raw
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            if use_gz:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return

        if norm.startswith("/static/"):
            rel = norm[len("/static/") :]
            if ".." in rel or rel.startswith("/"):
                self._send_json({"error": "invalid path"}, 400)
                return
            has_ver = bool((qs.get("v") or [""])[0].strip())
            if rel == "app.js":
                cc = "no-cache"
            elif rel.startswith("showcase/") or rel == "favicon.svg":
                cc = "public, max-age=86400"
            elif has_ver:
                cc = "public, max-age=31536000, immutable"
            else:
                cc = "no-cache"
            target = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() not in target.parents:
                self._send_json({"error": "invalid path"}, 400)
                return
            self._send_file(target, cache_control=cc)
            return

        if norm in ("/api/auth/me", "/api/auth/status"):
            self._send_json({
                "authenticated": self._is_authenticated(),
                "auth_required": REQUIRE_AUTH,
            })
            return

        if not self._authorize(norm):
            return

        if norm == "/api/home/summary":
            projs = list_projects()
            active_nodes = int(projs[0]["node_count"]) if projs else 0
            c = get_cached_cluster_status(force=False)
            self._send_json({
                "ok": True,
                "project_count": len(projs),
                "active_node_count": active_nodes,
                "cluster": c,
                "owner_profiles": switch_hub.load_owner_profiles(include_secrets=False),
                "switch_presets": switch_hub.SWITCH_PRESETS,
            })
            return

        if norm == "/api/bootstrap":
            projs = list_projects()
            active_id = (qs.get("project_id") or [projs[0]["id"] if projs else "proj_default"])[0]
            proj = get_project(active_id) or (get_project(projs[0]["id"]) if projs else None)
            pid = proj["id"] if proj else "proj_default"
            cluster = get_cached_cluster_status(force=False)
            self._send_json({
                "projects": projs,
                "active_project": proj,
                "assets": list_project_assets(pid),
                "jobs": list_project_jobs(pid),
                "chat": list_chat_messages(pid),
                "gears": list(engine.GEARS.values()),
                "styles": list(engine.STYLES.values()),
                "luts": list(engine.LUT_PRESETS.values()),
                "editors": cluster["editors"],
                "cluster": cluster,
                "switch_presets": switch_hub.SWITCH_PRESETS,
                "owner_profiles": switch_hub.load_owner_profiles(include_secrets=False),
            })
            return

        if norm == "/api/switch/owner_profiles":
            self._send_json({
                "ok": True,
                "presets": switch_hub.SWITCH_PRESETS,
                "profiles": switch_hub.load_owner_profiles(include_secrets=False),
            })
            return

        if norm == "/api/preferences":
            scene = ((qs.get("scene") or ["general"])[0] or "general").strip()
            upm = engine.get_user_pref_memory()
            self._send_json({
                "ok": True,
                "preferences": upm.snapshot(),
                "guidance": upm.format_for_planner(scene=scene),
            })
            return

        if norm == "/api/cluster/status":
            force = (qs.get("force") or ["0"])[0] in ("1", "true", "yes")
            self._send_json(get_cached_cluster_status(force=force))
            return

        if norm == "/api/testset":
            items, counts = get_testset_catalog()
            cat = ((qs.get("category") or ["all"])[0] or "all").strip()
            q = ((qs.get("q") or [""])[0] or "").strip().lower()
            offset = max(0, int((qs.get("offset") or ["0"])[0] or "0"))
            limit = max(1, min(60, int((qs.get("limit") or ["18"])[0] or "18")))
            seed_raw = ((qs.get("seed") or [""])[0] or "").strip()
            inline = ((qs.get("inline") or ["1"])[0] or "1") not in ("0", "false", "no")

            filtered = items
            if cat and cat != "all":
                filtered = [x for x in filtered if x["category"] == cat]
            if q:
                filtered = [
                    x for x in filtered
                    if q in x["filename"].lower() or q in x["sample_id"].lower() or q in x["category"].lower()
                ]
            if seed_raw and seed_raw != "0":
                filtered = list(filtered)
                random.Random(seed_raw).shuffle(filtered)

            page_raw = filtered[offset: offset + limit]
            if inline:
                page = []
                for it in page_raw:
                    rec = dict(it)
                    rec["thumb_data"] = get_testset_inline_thumb(it["idx"])
                    page.append(rec)
            else:
                page = page_raw
            self._send_json({
                "ok": True,
                "total": counts.get("all", 0),
                "filtered": len(filtered),
                "offset": offset,
                "limit": limit,
                "has_more": (offset + len(page)) < len(filtered),
                "categories": [
                    {"id": cid, "label": TESTSET_CATEGORY_LABELS.get(cid, cid), "count": counts.get(cid, 0)}
                    for cid in ("all", "human_obj", "indoor", "nature", "night", "outdoor")
                ],
                "items": page,
            })
            return

        m = re.fullmatch(r"/api/testset/thumb/(\d+)", norm)
        if m:
            idx = int(m.group(1))
            items, _ = get_testset_catalog()
            if idx < 0 or idx >= len(items):
                self._send_json({"error": "testset sample not found"}, 404)
                return
            sm_path = TESTSET_THUMBS_SM_DIR / f"{idx:04d}.webp"
            thumb_path = sm_path if sm_path.is_file() else (TESTSET_THUMBS_DIR / f"{idx:04d}.jpg")
            if not thumb_path.is_file():
                self._send_json({"error": "testset thumbnail missing"}, 404)
                return
            self._send_file(thumb_path, cache_control="private, max-age=86400")
            return

        if norm == "/api/projects":
            self._send_json({"projects": list_projects()})
            return

        m = re.fullmatch(r"/api/projects/([A-Za-z0-9_-]+)", norm)
        if m:
            pid = m.group(1)
            proj = get_project(pid)
            if not proj:
                self._send_json({"error": "project not found"}, 404)
                return
            since_ver = int((qs.get("since_version") or ["0"])[0] or "0")
            unchanged = since_ver > 0 and proj.get("canvas_version", 0) <= since_ver
            if unchanged:
                self._send_json({
                    "unchanged": True,
                    "canvas_version": proj.get("canvas_version", 1),
                    "jobs": list_project_jobs(pid),
                })
                return
            self._send_json({
                "project": proj,
                "assets": list_project_assets(pid),
                "jobs": list_project_jobs(pid),
                "chat": list_chat_messages(pid),
            })
            return

        m = re.fullmatch(r"/api/assets/([A-Za-z0-9_-]+)/file", norm)
        if m:
            ast = get_asset(m.group(1))
            if not ast:
                self._send_json({"error": "asset not found"}, 404)
                return
            self._send_file(Path(ast["abs_path"]), cache_control="private, max-age=86400")
            return

        m = re.fullmatch(r"/api/assets/([A-Za-z0-9_-]+)/thumb", norm)
        if m:
            ast = get_asset(m.group(1))
            if not ast:
                self._send_json({"error": "asset not found"}, 404)
                return
            self._send_file(get_or_build_thumbnail(ast), cache_control="private, max-age=86400")
            return

        m = re.fullmatch(r"/api/jobs/([A-Za-z0-9_-]+)", norm)
        if m:
            job = get_job(m.group(1))
            if not job:
                self._send_json({"error": "job not found"}, 404)
                return
            self._send_json({"job": job})
            return

        self._send_json({"error": "not found"}, 404)

    def do_PUT(self):
        if self._authorize(self._norm_path()[1]):
            self.close_connection = True
            self._send_json({"error": "Method not allowed"}, 405)

    do_PATCH = do_PUT

    def do_POST(self):
        _, norm, _ = self._norm_path()
        if not self._authorize(norm):
            return

        try:
            if norm == "/api/auth/login":
                ckey = self._client_rate_key()
                if not _check_login_rate_limit(ckey):
                    self.close_connection = True
                    self._send_json({"ok": False, "error": "密码尝试过于频繁，请 1 分钟后再试"}, 429)
                    return
                body = self._read_json()
                tok = str(body.get("token") or "").strip()
                if tok and hmac.compare_digest(tok.encode(), ACCESS_TOKEN.encode()):
                    _record_login_result(ckey, True)
                    self._send_json({"ok": True}, 200, {"Set-Cookie": self._cookie_header(sign_session_cookie())})
                else:
                    _record_login_result(ckey, False)
                    self._send_json({"ok": False, "error": "访问密钥错误"}, 401)
                return

            if norm == "/api/auth/logout":
                self._read_body()
                body_bytes = json.dumps({"ok": True}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Set-Cookie", self._cookie_header("", max_age=0, cpath="/"))
                self.send_header("Set-Cookie", self._cookie_header("", max_age=0, cpath=PUBLIC_PREFIX))
                self.end_headers()
                self.wfile.write(body_bytes)
                return


            if norm == "/api/projects":
                body = self._read_json()
                name = str(body.get("name") or "").strip()[:80] or f"画布 {time.strftime('%m-%d %H:%M')}"
                pid = f"proj_{uuid.uuid4().hex[:10]}"
                now = time.time()
                canvas = {"viewport": {"x": 80, "y": 80, "zoom": 0.9}, "nodes": [], "edges": []}
                with DB_LOCK:
                    conn = _db()
                    try:
                        conn.execute(
                            "INSERT INTO projects (id, name, canvas_json, canvas_version, created_at, updated_at) VALUES (?, ?, ?, 1, ?, ?)",
                            (pid, name, json.dumps(canvas, ensure_ascii=False), now, now),
                        )
                        conn.commit()
                    finally:
                        conn.close()
                self._send_json({"ok": True, "project": get_project(pid)}, 201)
                return

            m = re.fullmatch(r"/api/projects/([A-Za-z0-9_-]+)/canvas/ops", norm)
            if m:
                pid = validate_id(m.group(1), "project_id")
                body = self._read_json()
                ops = body.get("ops")
                if not isinstance(ops, list) or not ops:
                    self._send_json({"error": "ops list required"}, 400)
                    return

                expected_ver = body.get("expected_version")
                pref_events: List[Tuple[dict, str, List[dict]]] = []

                def _apply_all(canvas: dict):
                    pre_nodes = list(canvas.get("nodes") or [])
                    pre_by_id = {n.get("id"): n for n in pre_nodes if isinstance(n, dict)}
                    pre_starred = {
                        nid: bool((n.get("meta") or {}).get("starred"))
                        for nid, n in pre_by_id.items()
                    }
                    for op in ops:
                        kind = str(op.get("op") or "").strip()
                        if kind == "delete_nodes":
                            del_ids = {str(i) for i in (op.get("ids") or [])}
                            for did in del_ids:
                                dn = pre_by_id.get(did)
                                if dn and not pre_starred.get(did):
                                    pref_events.append((dict(dn), "delete_result", []))
                        apply_canvas_op(canvas, op, pid)
                        if kind == "star_nodes" and isinstance(op.get("stars"), dict):
                            cur_nodes = list(canvas.get("nodes") or [])
                            cur_by_id = {n.get("id"): n for n in cur_nodes if isinstance(n, dict)}
                            for nid, flag in op["stars"].items():
                                node = cur_by_id.get(nid)
                                if not node:
                                    continue
                                was = pre_starred.get(nid, False)
                                now_star = bool(flag)
                                if now_star and not was:
                                    parent_id = (
                                        node.get("parent_id")
                                        or (node.get("meta") or {}).get("parent_node_id")
                                        or ""
                                    )
                                    sibs = [
                                        sn for sn in cur_nodes
                                        if isinstance(sn, dict)
                                        and sn.get("id") != nid
                                        and parent_id
                                        and (
                                            sn.get("parent_id") == parent_id
                                            or (sn.get("meta") or {}).get("parent_node_id") == parent_id
                                        )
                                        and not bool((sn.get("meta") or {}).get("starred"))
                                    ]
                                    pref_events.append((dict(node), "star", [dict(s) for s in sibs]))
                                elif was and not now_star:
                                    pref_events.append((dict(node), "unstar", []))

                try:
                    canvas, ver = update_project_canvas(pid, _apply_all, expected_version=expected_ver)
                    for node_ev, act_ev, sibs_ev in pref_events:
                        _record_pref_from_node(node_ev, act_ev, sibling_nodes=sibs_ev)
                    self._send_json({"ok": True, "canvas_version": ver, "canvas": canvas})
                except ValueError as exc:
                    if str(exc).startswith("VERSION_CONFLICT:"):
                        proj = get_project(pid)
                        self._send_json({
                            "ok": False,
                            "error": "canvas version conflict",
                            "canvas_version": proj["canvas_version"],
                            "canvas": proj["canvas"],
                        }, 409)
                    else:
                        raise
                return

            m = re.fullmatch(r"/api/projects/([A-Za-z0-9_-]+)/canvas", norm)
            if m:
                pid = validate_id(m.group(1), "project_id")
                body = self._read_json()
                new_canvas = body.get("canvas")
                expected_ver = body.get("expected_version")
                if not isinstance(new_canvas, dict):
                    self._send_json({"error": "canvas object required"}, 400)
                    return
                try:
                    def _replace(canvas: dict):
                        apply_canvas_op(canvas, {"op": "restore_snapshot", "canvas": new_canvas}, pid)

                    canvas, ver = update_project_canvas(pid, _replace, expected_version=expected_ver)
                    self._send_json({"ok": True, "canvas_version": ver})
                except ValueError as exc:
                    if str(exc).startswith("VERSION_CONFLICT:"):
                        proj = get_project(pid)
                        self._send_json({
                            "ok": False,
                            "error": "canvas version conflict",
                            "canvas_version": proj["canvas_version"],
                            "canvas": proj["canvas"],
                        }, 409)
                    else:
                        raise
                return

            m = re.fullmatch(r"/api/projects/([A-Za-z0-9_-]+)/rename", norm)
            if m:
                pid = validate_id(m.group(1), "project_id")
                body = self._read_json()
                name = str(body.get("name") or "").strip()[:80]
                if not name:
                    self._send_json({"error": "name required"}, 400)
                    return
                with DB_LOCK:
                    conn = _db()
                    try:
                        conn.execute("UPDATE projects SET name = ?, updated_at = ? WHERE id = ?", (name, time.time(), pid))
                        conn.commit()
                    finally:
                        conn.close()
                self._send_json({"ok": True, "name": name})
                return

            if norm == "/api/testset/import":
                body = self._read_json()
                pid = validate_id(body.get("project_id") or "proj_default", "project_id")
                add_to_canvas = bool(body.get("add_to_canvas", True))
                drop_x = float(body["x"]) if body.get("x") is not None else None
                drop_y = float(body["y"]) if body.get("y") is not None else None
                raw_indices = body.get("indices")
                if isinstance(raw_indices, list) and raw_indices:
                    indices = [int(i) for i in raw_indices[:20]]
                elif body.get("idx") is not None:
                    indices = [int(body["idx"])]
                else:
                    self._send_json({"error": "missing testset idx"}, 400)
                    return

                items_cat, _ = get_testset_catalog()
                imported_assets = []
                created_nodes = []
                new_ver = None
                for offset_i, idx in enumerate(indices):
                    file_bytes, filename = fetch_testset_original(idx)
                    ts_item = items_cat[idx]
                    display_name = f"[{ts_item['category']}] {filename}"
                    asset = save_asset(pid, file_bytes, filename, source_type="upload")
                    imported_assets.append(asset)
                    if add_to_canvas:
                        nid = f"node_{uuid.uuid4().hex[:10]}"

                        def _add_ts_node(canvas: dict, _asset=asset, _nid=nid, _i=offset_i, _ts=ts_item, _title=display_name):
                            nodes = canvas.setdefault("nodes", [])
                            src_count = sum(1 for n in nodes if n.get("type") == "source")
                            nx = round(drop_x + _i * 44) if drop_x is not None else (100 + _i * 44)
                            ny = round(drop_y + _i * 44) if drop_y is not None else (120 + src_count * 380)
                            node = {
                                "id": _nid,
                                "type": "source",
                                "title": _title,
                                "x": nx,
                                "y": ny,
                                "width": 296,
                                "asset_id": _asset["id"],
                                "image_url": _asset["url"],
                                "thumb_url": _asset["thumb_url"],
                                "meta": {
                                    "width": _asset["width"],
                                    "height": _asset["height"],
                                    "size_bytes": _asset["size_bytes"],
                                    "testset": {
                                        "idx": _ts["idx"],
                                        "sample_id": _ts["sample_id"],
                                        "category": _ts["category"],
                                        "category_label": _ts["category_label"],
                                    },
                                },
                            }
                            nodes.append(node)
                            created_nodes.append(node)

                        _, new_ver = update_project_canvas(pid, _add_ts_node)

                self._send_json({
                    "ok": True,
                    "asset": imported_assets[0] if imported_assets else None,
                    "node": created_nodes[0] if created_nodes else None,
                    "assets": imported_assets,
                    "nodes": created_nodes,
                    "canvas_version": new_ver,
                }, 201)
                return

            if norm == "/api/assets/upload":
                ctype = self.headers.get("Content-Type", "")
                raw = self._read_body(MAX_UPLOAD_BYTES + 2 * 1024 * 1024)
                drop_x = None
                drop_y = None
                if "multipart/form-data" in ctype:
                    filename, file_bytes, fields = parse_multipart_single_file(ctype, raw)
                    pid = validate_id(fields.get("project_id") or "proj_default", "project_id")
                    add_to_canvas = fields.get("add_to_canvas", "1") != "0"
                    if fields.get("x") and fields.get("y"):
                        drop_x, drop_y = float(fields["x"]), float(fields["y"])
                else:
                    body = json.loads(raw.decode("utf-8") or "{}")
                    pid = validate_id(body.get("project_id") or "proj_default", "project_id")
                    filename = str(body.get("filename") or "photo.png")
                    b64 = str(body.get("image_base64") or "")
                    if "," in b64 and b64.startswith("data:"):
                        b64 = b64.split(",", 1)[1]
                    file_bytes = base64.b64decode(b64) if b64 else b""
                    add_to_canvas = bool(body.get("add_to_canvas", True))
                    if body.get("x") is not None and body.get("y") is not None:
                        drop_x, drop_y = float(body["x"]), float(body["y"])

                if not file_bytes:
                    self._send_json({"error": "empty image file"}, 400)
                    return

                asset = save_asset(pid, file_bytes, filename, source_type="upload")
                created_node = None
                new_ver = None
                if add_to_canvas:
                    nid = f"node_{uuid.uuid4().hex[:10]}"

                    def _add_src(canvas: dict):
                        nonlocal created_node
                        nodes = canvas.setdefault("nodes", [])
                        src_count = sum(1 for n in nodes if n.get("type") == "source")
                        nx = round(drop_x) if drop_x is not None else 100
                        ny = round(drop_y) if drop_y is not None else (120 + src_count * 380)
                        node = {
                            "id": nid,
                            "type": "source",
                            "title": asset["filename"],
                            "x": nx,
                            "y": ny,
                            "width": 296,
                            "asset_id": asset["id"],
                            "image_url": asset["url"],
                            "thumb_url": asset["thumb_url"],
                            "meta": {
                                "width": asset["width"],
                                "height": asset["height"],
                                "size_bytes": asset["size_bytes"],
                            },
                        }
                        nodes.append(node)
                        created_node = node

                    _, new_ver = update_project_canvas(pid, _add_src)
                self._send_json({"ok": True, "asset": asset, "node": created_node, "canvas_version": new_ver}, 201)
                return

            if norm == "/api/jobs/retouch":
                body = self._read_json()
                pid = validate_id(body.get("project_id") or "proj_default", "project_id")
                source_node_id = str(body.get("source_node_id") or "").strip()
                asset_id = str(body.get("asset_id") or "").strip()
                _, _, src_asset = resolve_source_node_and_asset(pid, source_node_id, asset_id)
                asset_id = src_asset["id"]
                override_seed = body.get("override_seed")
                if override_seed is not None and str(override_seed).strip() != "":
                    override_seed = int(override_seed)
                else:
                    override_seed = None
                job = launch_retouch_job(
                    pid,
                    source_node_id=source_node_id,
                    asset_id=asset_id,
                    ref_asset_ids=body.get("ref_asset_ids") if isinstance(body.get("ref_asset_ids"), list) else None,
                    mode=str(body.get("mode") or "fast"),
                    instruction=str(body.get("instruction") or "").strip(),
                    gear=str(body.get("gear") or "standard"),
                    style=str(body.get("style") or "auto"),
                    lut=str(body.get("lut") or "auto"),
                    lut_strength=float(body.get("lut_strength") if body.get("lut_strength") is not None else 0.80),
                    quality=str(body.get("quality") or "balanced"),
                    editors=body.get("editors", body.get("editor")),
                    auto_route=engine._parse_strict_bool(body.get("auto_route"), False),
                    override_prompt=str(body.get("override_prompt") or "").strip(),
                    override_seed=override_seed,
                    paper_params=body.get("paper_params") if isinstance(body.get("paper_params"), dict) else None,
                    switch_config=body.get("switch_config") if isinstance(body.get("switch_config"), dict) else None,
                )
                self._send_json({"ok": True, "job": job}, 202)
                return

            if norm == "/api/preferences/feedback":
                body = self._read_json()
                action = str(body.get("action") or "").strip()
                if not action:
                    self._send_json({"ok": False, "error": "action required"}, 400)
                    return
                upm = engine.get_user_pref_memory()
                recorded = upm.record_feedback(
                    action,
                    scene=str(body.get("scene") or "general"),
                    style=body.get("style"),
                    lut=body.get("lut"),
                    gear=body.get("gear"),
                    editor=body.get("editor"),
                    prompt=str(body.get("prompt") or ""),
                    adjustments=body.get("adjustments") if isinstance(body.get("adjustments"), dict) else None,
                    avoid_tags=body.get("avoid_tags") if isinstance(body.get("avoid_tags"), list) else None,
                    rejected_siblings=body.get("rejected_siblings") if isinstance(body.get("rejected_siblings"), list) else None,
                )
                self._send_json({"ok": True, "recorded": recorded, "preferences": upm.snapshot()})
                return

            if norm == "/api/preferences/notes":
                body = self._read_json()
                text = str(body.get("text") or "").strip()
                scene = str(body.get("scene") or "global").strip()
                if not text:
                    self._send_json({"ok": False, "error": "text required"}, 400)
                    return
                upm = engine.get_user_pref_memory()
                note = upm.add_note(text, scene=scene)
                self._send_json({"ok": True, "note": note, "preferences": upm.snapshot()}, 201)
                return

            if norm == "/api/preferences/toggle":
                body = self._read_json()
                if "enabled" not in body or not isinstance(body["enabled"], bool):
                    self._send_json({"ok": False, "error": "boolean enabled required"}, 400)
                    return
                upm = engine.get_user_pref_memory()
                upm.set_enabled(body["enabled"])
                self._send_json({"ok": True, "preferences": upm.snapshot()})
                return

            if norm == "/api/preferences/reset":
                body = self._read_json()
                keep_notes = body.get("keep_notes") is True
                upm = engine.get_user_pref_memory()
                upm.reset(keep_notes=keep_notes)
                self._send_json({"ok": True, "preferences": upm.snapshot()})
                return

            if norm == "/api/switch/owner_profiles":
                body = self._read_json()
                prof_in = body.get("profile") if isinstance(body.get("profile"), dict) else body
                saved = switch_hub.save_owner_profile(prof_in)
                self._send_json({
                    "ok": True,
                    "profile": saved,
                    "profiles": switch_hub.load_owner_profiles(include_secrets=False),
                })
                return

            if norm == "/api/switch/test":
                body = self._read_json()
                raw_list = body.get("profiles")
                if not isinstance(raw_list, list):
                    single = body.get("profile") if isinstance(body.get("profile"), dict) else body
                    raw_list = [single] if isinstance(single, dict) else []
                raw_list = [p for p in raw_list if isinstance(p, dict)][:10]
                results: List[dict] = []
                if body.get("test_local"):
                    t0 = time.monotonic()
                    cl = get_cached_cluster_status(force=True)
                    ms = int(round((time.monotonic() - t0) * 1000))
                    gpu_on = sum(1 for e in (cl.get("editors") or []) if e.get("available") and not e.get("cpu_only"))
                    vlm_on = bool((cl.get("vlm") or {}).get("online"))
                    results.append({
                        "id": "local_h100",
                        "ok": vlm_on and gpu_on > 0,
                        "vlm_online": vlm_on,
                        "gpu_online": gpu_on,
                        "cpu_online": True,
                        "latency_ms": ms,
                        "error": "" if (vlm_on and gpu_on > 0) else f"VLM:{'在线' if vlm_on else '离线'} · GPU:{gpu_on}路在线（无损CPU调色/裁切始终可用）",
                    })
                if raw_list:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(raw_list))) as pool:
                        futs = [pool.submit(switch_hub.test_provider_profile, p,
                                            allow_chat_probe=body.get("allow_chat_probe") is True)
                                for p in raw_list]
                        results.extend([f.result() for f in futs])
                self._send_json({"ok": True, "results": results})
                return

            m = re.fullmatch(r"/api/jobs/([A-Za-z0-9_-]+)/cancel", norm)
            if m:
                body = self._read_json()
                pid = validate_id(body["project_id"], "project_id") if "project_id" in body else None
                job = cancel_job(m.group(1), pid)
                self._send_json({"ok": True, "job": job})
                return

            if norm == "/api/lut/apply":
                body = self._read_json()
                _require_local_tools(body)
                pid = validate_id(body.get("project_id") or "proj_default", "project_id")
                source_node_id = str(body.get("source_node_id") or "").strip()
                asset_id = str(body.get("asset_id") or "").strip()
                lut_id = str(body.get("lut") or "auto").strip()
                style = str(body.get("style") or "auto").strip()
                strength = max(0.0, min(1.0, float(body.get("strength") if body.get("strength") is not None else 0.80)))
                _, _, src_asset = resolve_source_node_and_asset(pid, source_node_id, asset_id)
                asset_id = src_asset["id"]

                img_bytes, meta = engine.call_local_editor(
                    "pil_light",
                    Path(src_asset["abs_path"]),
                    prompt="lossless 3d lut",
                    style=style,
                    lut=lut_id,
                    lut_strength=strength,
                )
                used_lut = meta.get("lut") or lut_id
                lut_info = engine.LUT_PRESETS.get(used_lut) or engine.LUT_PRESETS.get(lut_id) or {"label": used_lut}
                pct = int(round(strength * 100))
                out_asset = save_asset(pid, img_bytes, f"lut_{used_lut}_{pct}.png", source_type="generated")
                set_asset_judge_status(out_asset["id"], "manual")
                out_asset["judge_status"] = "manual"
                nid = f"node_{uuid.uuid4().hex[:10]}"
                eid = f"edge_{uuid.uuid4().hex[:10]}"
                created_node = None
                created_edge = None

                def _add_lut(canvas: dict):
                    nonlocal created_node, created_edge
                    nodes = canvas.setdefault("nodes", [])
                    edges = canvas.setdefault("edges", [])
                    parent = next((n for n in nodes if n["id"] == source_node_id), None)
                    px = parent["x"] if parent else 120
                    py = parent["y"] if parent else 180
                    root_sid = (parent.get("root_source_id") or parent["id"]) if parent else (source_node_id or nid)
                    root_aid = (parent.get("root_asset_id") or parent.get("asset_id") or asset_id) if parent else asset_id
                    x = px + 440
                    y = py
                    while any(abs(n.get("x", 0) - x) < 260 and abs(n.get("y", 0) - y) < 360 for n in nodes):
                        y += 420
                    node = {
                        "id": nid,
                        "type": "edit",
                        "title": f"🎨 {lut_info['label']}",
                        "x": round(x),
                        "y": round(y),
                        "width": 296,
                        "asset_id": out_asset["id"],
                        "image_url": out_asset["url"],
                        "thumb_url": out_asset["thumb_url"],
                        "parent_id": source_node_id or None,
                        "root_source_id": root_sid,
                        "root_asset_id": root_aid,
                        "meta": {
                            "editor": "pil_light",
                            "editor_label": "无损 3D LUT (CPU)",
                            "editor_short": lut_info["label"],
                            "lut": used_lut,
                            "lut_strength": strength,
                            "elapsed_sec": meta.get("elapsed_sec"),
                            "width": out_asset["width"],
                            "height": out_asset["height"],
                            "prompt": f"无损 3D LUT：{lut_info['label']}（强度 {pct}%，零重绘）",
                            "manual_tool": True,
                            "tool_note": f"100% 无损结构保留 · {lut_info['label']} {pct}%（手动工具，未经自动评判）",
                            "judge": None,
                        },
                    }
                    nodes.append(node)
                    created_node = node
                    if source_node_id:
                        edge = {
                            "id": eid,
                            "source": source_node_id,
                            "target": nid,
                            "label": f"{lut_info['label']} · {pct}%",
                            "animated": False,
                        }
                        edges.append(edge)
                        created_edge = edge

                _, new_ver = update_project_canvas(pid, _add_lut)
                self._send_json({
                    "ok": True,
                    "asset": out_asset,
                    "node": created_node,
                    "edge": created_edge,
                    "lut": used_lut,
                    "strength": strength,
                    "elapsed_sec": meta.get("elapsed_sec"),
                    "canvas_version": new_ver,
                }, 201)
                return

            if norm in ("/api/tools/color", "/api/tools/color_recommend", "/api/tools/crop", "/api/tools/upscale", "/api/tools/mask_edit"):
                body = self._read_json()
                pid = validate_id(body.get("project_id") or "proj_default", "project_id")
                source_node_id = str(body.get("source_node_id") or "").strip()
                asset_id = str(body.get("asset_id") or "").strip()
                _, _, src_asset = resolve_source_node_and_asset(pid, source_node_id, asset_id)
                asset_id = src_asset["id"]
                src_path = Path(src_asset["abs_path"])

                if norm not in ("/api/tools/color_recommend", "/api/tools/mask_edit"):
                    _require_local_tools(body)
                if norm == "/api/tools/color_recommend":
                    sctx = switch_hub.hydrate_switch_config(body.get("switch_config") if isinstance(body.get("switch_config"), dict) else None)
                    tok = switch_hub.set_switch_context(sctx)
                    usage = engine.ProviderUsage()
                    usage_token = engine.USAGE.set(usage)
                    try:
                        rec = engine.recommend_lossless_adjustments(src_path, style=str(body.get("style") or "auto"))
                    finally:
                        switch_hub.reset_switch_context(tok)
                        engine.USAGE.reset(usage_token)
                    self._send_json({"ok": True, "recommendation": rec, **usage.summary()})
                    return

                def _commit_tool_node(
                    img_bytes: bytes,
                    fname: str,
                    title: str,
                    edge_label: str,
                    node_meta: dict,
                    extra_meta_fn=None,
                ) -> dict:
                    out_asset = save_asset(pid, img_bytes, fname, source_type="generated")
                    set_asset_judge_status(out_asset["id"], "manual")
                    out_asset["judge_status"] = "manual"
                    merged_meta = dict(node_meta)
                    if callable(extra_meta_fn):
                        try:
                            extra = extra_meta_fn(Path(out_asset["abs_path"]))
                            if isinstance(extra, dict):
                                merged_meta.update(extra)
                        except Exception:
                            pass
                    nid = f"node_{uuid.uuid4().hex[:10]}"
                    eid = f"edge_{uuid.uuid4().hex[:10]}"
                    created_node = None
                    created_edge = None

                    def _add(canvas: dict):
                        nonlocal created_node, created_edge
                        nodes = canvas.setdefault("nodes", [])
                        edges = canvas.setdefault("edges", [])
                        parent = next((n for n in nodes if n["id"] == source_node_id), None)
                        px = parent["x"] if parent else 120
                        py = parent["y"] if parent else 180
                        root_sid = (parent.get("root_source_id") or parent["id"]) if parent else (source_node_id or nid)
                        root_aid = (parent.get("root_asset_id") or parent.get("asset_id") or asset_id) if parent else asset_id
                        x = px + 440
                        y = py
                        while any(abs(n.get("x", 0) - x) < 260 and abs(n.get("y", 0) - y) < 360 for n in nodes):
                            y += 420
                        node = {
                            "id": nid,
                            "type": "edit",
                            "title": title,
                            "x": round(x),
                            "y": round(y),
                            "width": 296,
                            "asset_id": out_asset["id"],
                            "image_url": out_asset["url"],
                            "thumb_url": out_asset["thumb_url"],
                            "parent_id": source_node_id or None,
                            "root_source_id": root_sid,
                            "root_asset_id": root_aid,
                            "meta": {
                                "width": out_asset["width"],
                                "height": out_asset["height"],
                                **merged_meta,
                            },
                        }
                        nodes.append(node)
                        created_node = node
                        if source_node_id:
                            edge = {
                                "id": eid,
                                "source": source_node_id,
                                "target": nid,
                                "label": edge_label,
                                "animated": False,
                            }
                            edges.append(edge)
                            created_edge = edge

                    _, new_ver = update_project_canvas(pid, _add)
                    return {
                        "ok": True,
                        "asset": out_asset,
                        "node": created_node,
                        "edge": created_edge,
                        "canvas_version": new_ver,
                    }

                if norm == "/api/tools/color":
                    img_bytes, meta = engine.call_pro_color_adjust(src_path, body)
                    used_lut = meta.get("lut") or "clean"
                    lut_label = (engine.LUT_PRESETS.get(used_lut) or {}).get("label", used_lut)
                    title = f"🎚 专业调色 · {lut_label}" if used_lut != "clean" else "🎚 专业无损调色"
                    res_obj = _commit_tool_node(
                        img_bytes,
                        f"pro_color_{used_lut}.png",
                        title,
                        "专业调色",
                        {
                            "editor": "pil_light",
                            "editor_label": "专业无损调色台",
                            "editor_short": "专业调色",
                            "lut": used_lut,
                            "elapsed_sec": meta.get("elapsed_sec"),
                            "adjustments": meta.get("adjustments"),
                            "prompt": f"专业无损调色（零重绘 · LUT={lut_label}）",
                            "manual_tool": True,
                            "tool_note": "100% 像素级无损调色，无重绘漂移（手动工具，未经自动评判）",
                            "judge": None,
                        },
                    )
                    self._send_json(res_obj, 201)
                    return

                if norm == "/api/tools/crop":
                    img_bytes, meta = engine.call_smart_crop(src_path, body)
                    aspect = str(body.get("aspect") or "自定义")
                    rot = meta.get("rotate_deg", 0)
                    rot_txt = f" · 水平 {rot:+.1f}°" if abs(float(rot or 0)) >= 0.25 else ""
                    res_obj = _commit_tool_node(
                        img_bytes,
                        f"crop_{aspect.replace(':', 'x')}.png",
                        f"✂️ 智能构图 ({aspect}{rot_txt})",
                        f"构图 {aspect}",
                        {
                            "editor": "smart_crop",
                            "editor_label": "智能构图裁切",
                            "editor_short": f"构图 {aspect}",
                            "elapsed_sec": meta.get("elapsed_sec"),
                            "crop_box": meta.get("crop_box"),
                            "rotate_deg": rot,
                            "prompt": f"无损智能构图裁切 ({aspect}{rot_txt})",
                            "manual_tool": True,
                            "tool_note": f"无损裁切至 {meta.get('width')}×{meta.get('height')}{rot_txt}（手动工具，未经自动评判）",
                            "judge": None,
                        },
                    )
                    self._send_json(res_obj, 201)
                    return

                if norm == "/api/tools/upscale":
                    scale = float(body.get("scale") or 2.0)
                    sharpen = float(body.get("sharpen") if body.get("sharpen") is not None else 0.40)
                    img_bytes, meta = engine.call_upscale(src_path, scale=scale, sharpen=sharpen)
                    res_obj = _commit_tool_node(
                        img_bytes,
                        f"upscale_{scale:g}x.png",
                        f"🔍 {scale:g}× 高清放大",
                        f"{scale:g}× 放大",
                        {
                            "editor": "upscale",
                            "editor_label": f"{scale:g}× 高清放大",
                            "editor_short": f"{scale:g}× 超分",
                            "elapsed_sec": meta.get("elapsed_sec"),
                            "prompt": f"{scale:g}× 高清无损放大与细节增强",
                            "manual_tool": True,
                            "tool_note": f"无损高清放大至 {meta.get('width')}×{meta.get('height')}（手动工具，未经自动评判）",
                            "judge": None,
                        },
                    )
                    self._send_json(res_obj, 201)
                    return

                if norm == "/api/tools/mask_edit":
                    mask_b64 = str(body.get("mask_base64") or "").strip()
                    prompt = str(body.get("prompt") or "").strip()
                    if not mask_b64 or not prompt:
                        self._send_json({"error": "请涂抹蒙版区域并填写局部修改指令"}, 400)
                        return
                    sctx = switch_hub.hydrate_switch_config(body.get("switch_config") if isinstance(body.get("switch_config"), dict) else None)
                    chosen, _ = engine.resolve_editors(
                        body.get("editor"), False, sctx, _routing_health(sctx), masked=True
                    )
                    ed_id = chosen[0]
                    cloud_map = engine.active_cloud_editors(sctx)
                    spec = cloud_map.get(ed_id) or engine.LOCAL_EDITORS[ed_id]
                    ed_short, ed_label = spec["short"], spec["label"]
                    switch_hub.validate_image_bytes(base64.b64decode(mask_b64.split(",")[-1], validate=True))
                    feather = int(body.get("mask_feather") if body.get("mask_feather") is not None else 18)
                    invert = bool(body.get("mask_invert", False))
                    seed = body.get("seed")
                    seed = int(seed) if (seed is not None and str(seed).strip() != "") else None
                    tok = switch_hub.set_switch_context(sctx)
                    try:
                        img_bytes, meta = engine.call_local_editor(
                            ed_id,
                            src_path,
                            prompt=f"{prompt}. Keep all other areas outside the edited region completely unchanged, natural lighting match, seamless edges.",
                            mask_base64=mask_b64,
                            mask_feather=feather,
                            mask_invert=invert,
                            seed=seed,
                            restore_size=True,
                        )
                    finally:
                        switch_hub.reset_switch_context(tok)
                    safe_ed_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ed_id)[:32]

                    def _score_masked_ugc(out_p: Path) -> dict:
                        if sctx is not None and not sctx.get("local_enabled", True):
                            return {}
                        u_orig = engine.score_ugc_reward(src_path)
                        u_new = engine.score_ugc_reward(out_p)
                        extra: Dict[str, Any] = {}
                        if u_new is not None:
                            extra["ugc_score"] = u_new
                            if u_orig is not None:
                                extra["ugc_delta"] = round(u_new - u_orig, 3)
                        return extra

                    res_obj = _commit_tool_node(
                        img_bytes,
                        f"mask_{safe_ed_slug}.png",
                        f"🖌 局部精修 · {ed_short}",
                        f"局部 · {ed_short}",
                        {
                            "editor": ed_id,
                            "editor_label": ed_label,
                            "editor_short": ed_short,
                            "masked": True,
                            "elapsed_sec": meta.get("elapsed_sec"),
                            "seed": meta.get("seed"),
                            "steps": meta.get("steps"),
                            "infer_width": meta.get("infer_width"),
                            "infer_height": meta.get("infer_height"),
                            "prompt": prompt,
                            "manual_tool": True,
                            "tool_note": f"蒙版局部重绘（羽化 {feather}px，蒙版外 100% 锁定原像素 · 手动操作未经 VLM 自动否决检查）",
                            "judge": None,
                        },
                        extra_meta_fn=_score_masked_ugc,
                    )
                    res_obj.update(zero_api_cost=ed_id not in cloud_map, used_cloud_api=ed_id in cloud_map,
                                   providers_used=[spec.get("provider_id") or ed_id])
                    self._send_json(res_obj, 201)
                    return

            if norm == "/api/export/zip":
                body = self._read_json()
                pid = validate_id(body.get("project_id") or "proj_default", "project_id")
                proj = get_project(pid)
                if not proj:
                    self._send_json({"error": "project not found"}, 404)
                    return
                node_ids = body.get("node_ids") if isinstance(body.get("node_ids"), list) else None
                flt = str(body.get("filter") or "").strip().lower()
                nodes = proj["canvas"].get("nodes", [])
                picked_nodes = []
                if node_ids:
                    id_set = set(str(i) for i in node_ids)
                    picked_nodes = [n for n in nodes if n["id"] in id_set and n.get("asset_id")]
                elif flt == "starred":
                    picked_nodes = [n for n in nodes if (n.get("meta") or {}).get("starred") and n.get("asset_id")]
                elif flt == "winner":
                    picked_nodes = [n for n in nodes if (n.get("meta") or {}).get("is_winner") and n.get("asset_id")]
                else:
                    picked_nodes = [n for n in nodes if n.get("asset_id")]
                if not picked_nodes:
                    self._send_json({"error": "没有符合条件的可导出图片"}, 400)
                    return
                for pn in picked_nodes:
                    _record_pref_from_node(pn, "export")
                with _CappedExport(max_size=16 * 1024 * 1024, mode="w+b") as buf:
                    size = build_export(buf, pid, picked_nodes)
                    kind = flt if flt in ("starred", "winner") else "selected"
                    fname = f"photoagent_export_{kind}_{time.strftime('%m%d_%H%M')}.zip"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(size))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    shutil.copyfileobj(buf, self.wfile, length=128 * 1024)
                return

            if norm == "/api/chat":
                body = self._read_json()
                pid = validate_id(body.get("project_id") or "proj_default", "project_id")
                message = str(body.get("message") or "").strip()
                selected_node_id = str(body.get("selected_node_id") or "").strip()
                auto_execute = body.get("auto_execute") is True
                if not auto_execute and body.get("attach_image") is not True:
                    selected_node_id = ""
                if not message:
                    self._send_json({"error": "message is required"}, 400)
                    return

                proj = get_project(pid)
                selected_node = None
                attached_path = None
                attached_asset_id = ""
                if selected_node_id:
                    _, selected_node, ast = resolve_source_node_and_asset(
                        pid, selected_node_id, str(body.get("attached_asset_id") or ""))
                    attached_asset_id = ast["id"]
                    attached_path = Path(ast["abs_path"])

                user_msg = add_chat_message(
                    pid,
                    "user",
                    message,
                    meta={"selected_node_id": selected_node_id, "asset_id": attached_asset_id},
                )
                history = list_chat_messages(pid)[:-1]
                canvas_summary = ""
                if proj:
                    nodes = proj["canvas"].get("nodes", [])
                    canvas_summary = f"画布共有 {len(nodes)} 个节点。"
                    if selected_node:
                        canvas_summary += f" 当前明确选中节点：{selected_node.get('title')} (type={selected_node.get('type')})。"
                    else:
                        canvas_summary += " 当前未选中任何照片节点。"

                raw_sctx = body.get("switch_config") if isinstance(body.get("switch_config"), dict) else None
                sctx = switch_hub.hydrate_switch_config(raw_sctx)
                tok = switch_hub.set_switch_context(sctx)
                chat_usage = engine.ProviderUsage()
                usage_token = engine.USAGE.set(chat_usage)
                try:
                    ai = engine.chat_with_assistant(
                        history=history,
                        user_message=message,
                        attached_image_path=attached_path,
                        canvas_summary=canvas_summary,
                    )
                except Exception as exc:
                    err_msg = add_chat_message(pid, "assistant", f"视觉大模型 (VLM) 暂不可用：{exc}")
                    self._send_json({"ok": False, "error": str(exc), "user_message": user_msg, "assistant_message": err_msg}, 503)
                    return
                finally:
                    switch_hub.reset_switch_context(tok)
                    engine.USAGE.reset(usage_token)

                triggered_job = None
                if ai.get("should_retouch") is True and auto_execute and attached_asset_id and selected_node_id:
                    try:
                        triggered_job = launch_retouch_job(
                            pid,
                            source_node_id=selected_node_id,
                            asset_id=attached_asset_id,
                            ref_asset_ids=body.get("ref_asset_ids") if isinstance(body.get("ref_asset_ids"), list) else None,
                            mode=str(body.get("mode") or "fast"),
                            instruction=ai["instruction"] or message,
                            gear=str(body.get("gear") or ai["gear"]),
                            style=str(body.get("style") or ai["style"]),
                            lut=str(body.get("lut") or "auto"),
                            lut_strength=float(body.get("lut_strength") if body.get("lut_strength") is not None else 0.80),
                            quality=str(body.get("quality") or ai["quality"]),
                            editors=body.get("editors", body.get("editor")),
                            auto_route=engine._parse_strict_bool(body.get("auto_route"), False),
                            paper_params=body.get("paper_params") if isinstance(body.get("paper_params"), dict) else None,
                            switch_config=raw_sctx,
                            usage=chat_usage,
                        )
                    except engine.EditorUnavailable:
                        raise
                    except Exception as exc:
                        ai["reply"] += f"\n\n（启动精修失败：{exc}）"

                asst_msg = add_chat_message(
                    pid,
                    "assistant",
                    ai["reply"],
                    meta={
                        "should_retouch": ai["should_retouch"],
                        "suggested_gear": ai["gear"],
                        "suggested_style": ai["style"],
                        "suggested_instruction": ai["instruction"],
                        "job_id": triggered_job["id"] if triggered_job else None,
                    },
                )
                self._send_json({
                    "ok": True,
                    "user_message": user_msg,
                    "assistant_message": asst_msg,
                    "job": triggered_job,
                    **chat_usage.summary(),
                })
                return

            self._send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (ExportTooLarge, switch_hub.ImageTooLarge) as exc:
            self._send_json({"ok": False, "error": str(exc)}, 413)
        except engine.EditorUnavailable as exc:
            self._send_json({"ok": False, "code": "editor_unavailable",
                             "editors": exc.ids, "error": str(exc)}, 400)
        except RateLimitError as exc:
            self._send_json({"ok": False, "error": str(exc)}, 429)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, 400)
        except KeyError as exc:
            self._send_json({"ok": False, "error": str(exc)}, 404)
        except Exception:
            self._send_json({"ok": False, "error": "内部处理失败"}, 500)

    def do_DELETE(self):
        _, norm, _ = self._norm_path()
        if not self._authorize(norm):
            return
        m_pref_note = re.fullmatch(r"/api/preferences/notes/([A-Za-z0-9_-]+)", norm)
        if m_pref_note:
            upm = engine.get_user_pref_memory()
            removed = upm.remove_note(m_pref_note.group(1))
            self._send_json({
                "ok": True,
                "removed": removed,
                "preferences": upm.snapshot(),
            })
            return
        m_sw = re.fullmatch(r"/api/switch/owner_profiles/([A-Za-z0-9_-]+)", norm)
        if m_sw:
            removed = switch_hub.delete_owner_profile(m_sw.group(1))
            self._send_json({
                "ok": True,
                "removed": removed,
                "profiles": switch_hub.load_owner_profiles(include_secrets=False),
            })
            return
        m = re.fullmatch(r"/api/projects/([A-Za-z0-9_-]+)", norm)
        if m:
            pid = validate_id(m.group(1), "project_id")
            if pid == "proj_default":
                self._send_json({"error": "默认画布不可删除"}, 400)
                return
            with PROJECT_LIFE_COND:
                DELETING_PROJECTS.add(pid)
            try:
                # Signal cancellation to all in-flight jobs for this project and wait briefly for workers to drain
                running_jids = _get_running_job_ids(pid)
                if running_jids:
                    with CANCEL_LOCK:
                        for jid in running_jids:
                            ev = CANCEL_EVENTS.get(jid)
                            if ev:
                                ev.set()
                    deadline = time.monotonic() + 5.0
                    with PROJECT_LIFE_COND:
                        while ACTIVE_PROJECT_WORKERS.get(pid, 0) > 0:
                            rem_t = deadline - time.monotonic()
                            if rem_t <= 0:
                                break
                            PROJECT_LIFE_COND.wait(timeout=rem_t)
                with CANVAS_LOCK:
                    with DB_LOCK:
                        conn = _db()
                        try:
                            conn.execute("DELETE FROM projects WHERE id = ?", (pid,))
                            conn.execute("DELETE FROM assets WHERE project_id = ?", (pid,))
                            conn.execute("DELETE FROM jobs WHERE project_id = ?", (pid,))
                            conn.execute("DELETE FROM chat_messages WHERE project_id = ?", (pid,))
                            conn.commit()
                        finally:
                            conn.close()
                shutil.rmtree(ASSETS_DIR / pid, ignore_errors=True)
                shutil.rmtree(THUMBS_DIR / pid, ignore_errors=True)
                self._send_json({"ok": True})
            finally:
                with PROJECT_LIFE_COND:
                    if ACTIVE_PROJECT_WORKERS.get(pid, 0) <= 0:
                        DELETING_PROJECTS.discard(pid)
            return
        self._send_json({"error": "not found"}, 404)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def check_startup_security():
    if REQUIRE_AUTH:
        return
    print("WARNING: PHOTOAGENT_REQUIRE_AUTH=0 disables Studio authentication!", file=sys.stderr, flush=True)
    try:
        loopback = ipaddress.ip_address(HOST).is_loopback
    except ValueError:
        loopback = HOST.lower() == "localhost"
    if not loopback and os.getenv("PHOTOAGENT_ALLOW_INSECURE_PUBLIC") != "1":
        raise SystemExit("Refusing unauthenticated non-loopback bind. Set PHOTOAGENT_ALLOW_INSECURE_PUBLIC=1 to override.")


def main(on_ready=None):
    global ACCESS_TOKEN, SESSION_SECRET
    check_startup_security()
    os.umask(0o077)
    class StudioServer(ReusableThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in HOST else socket.AF_INET

    srv = StudioServer((HOST, PORT), PhotoAgentHandler)
    for directory in (STATE_DIR, LOGS_DIR, ASSETS_DIR, THUMBS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    ACCESS_TOKEN = _load_or_create_secret(TOKEN_PATH, 24)
    SESSION_SECRET = _load_or_create_secret(SESSION_SECRET_PATH, 32).encode()
    init_db()
    _trigger_cluster_refresh_async()
    print(f"[photoagent-web] Listening on http://{HOST}:{PORT} (public base {PUBLIC_PREFIX})", flush=True)
    if on_ready:
        on_ready()
    srv.serve_forever()


if __name__ == "__main__":
    main()
