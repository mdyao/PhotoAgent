"""
ICEdit 引导：
- try_prepare_local_icedit: 代码（git 或 HF Space）+ HF 预下载 Flux Fill / MoE LoRA。
- try_bootstrap_icedit: 仅 transport=http 时写 server_info（不启动本地 API 子进程）。
"""

import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
_SWAP_LOCK = threading.Lock()

DEFAULT_REPO = "https://github.com/River-Zhang/ICEdit.git"
DEFAULT_HF_SPACE = "RiverZ/ICEdit"
DEFAULT_FLUX_ID = "black-forest-labs/flux.1-fill-dev"
DEFAULT_LORA_ID = "sanaka87/ICEdit-MoE-LoRA"
_MANAGED_MARKER = ".photoagent_icedit_managed"


def build_icedit_diptych(
    source_image: Any,
    edit_instruction: str,
    *,
    pane_width: int = 512,
) -> Tuple[Any, Any, str]:
    """Build side-by-side canvas, right-pane inpaint mask, and diptych prompt for ICEdit."""
    from PIL import Image

    rgb = source_image.convert("RGB")
    src_w, src_h = rgb.size
    if src_w != pane_width:
        scaled_h = max(8, (int(round(src_h * (pane_width / float(src_w)))) // 8) * 8)
        rgb = rgb.resize((pane_width, scaled_h), Image.Resampling.LANCZOS)
    pw, ph = rgb.size

    diptych = Image.new("RGB", (pw * 2, ph))
    diptych.paste(rgb, (0, 0))
    diptych.paste(rgb, (pw, 0))

    inpaint_mask = Image.new("L", (pw * 2, ph), color=0)
    inpaint_mask.paste(255, (pw, 0, pw * 2, ph))

    prompt_text = (
        "A side-by-side diptych showing the same scene on left and right. "
        f"The right panel preserves the left panel while applying this edit: {edit_instruction}"
    )
    return diptych, inpaint_mask, prompt_text


def crop_icedit_right_pane(diptych_output: Any) -> Any:
    """Return the edited right half from a diptych output image."""
    total_w, total_h = diptych_output.size
    return diptych_output.crop((total_w // 2, 0, total_w, total_h))


def _resolve_path(path: str, workspace: str) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(workspace) / p


def icedit_repo_ready(clone_path: Path) -> bool:
    """上游仓库是否已具备推理所需目录（clone 成功或已存在）。"""
    if not clone_path.is_dir():
        return False
    if (clone_path / "scripts" / "inference_moe.py").is_file():
        return True
    if (clone_path / "icedit").is_dir():
        return True
    return False


def _hf_cache_dir() -> str:
    for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE"):
        v = os.environ.get(key, "").strip()
        if v:
            return v
    return "(default ~/.cache/huggingface)"


def _hf_model_cached(repo_id: str) -> bool:
    if not repo_id or "/" not in repo_id or os.path.isdir(repo_id):
        return bool(repo_id and os.path.isdir(repo_id))
    from .model_download import hf_hub_model_cached

    return hf_hub_model_cached(repo_id)


def _snapshot_hf_repo(
    repo_id: str,
    *,
    repo_type: str = "model",
    local_dir: Optional[str] = None,
    label: str = "HF",
) -> Optional[str]:
    """从 HuggingFace 拉取仓库；全程 WARNING 日志便于容器内观察进度。"""
    if not repo_id or ".." in repo_id:
        return None
    if os.path.isdir(repo_id):
        logger.warning("[ICEdit] %s 使用本地路径: %s", label, repo_id)
        return repo_id
    if "/" not in repo_id:
        return None

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        logger.warning("[ICEdit] 未安装 huggingface_hub，无法从 HF 拉取 %s", repo_id)
        return None

    if repo_type == "model" and _hf_model_cached(repo_id):
        from .model_download import hf_hub_snapshot_path

        cached = hf_hub_snapshot_path(repo_id)
        logger.warning("[ICEdit] %s 已在缓存中，跳过下载: %s", label, repo_id)
        if cached:
            return cached

    logger.warning(
        "[ICEdit] 正在从 HuggingFace 下载 %s (%s)，缓存目录 %s …",
        repo_id,
        repo_type,
        _hf_cache_dir(),
    )
    t0 = time.time()
    try:
        kwargs: Dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type}
        if local_dir:
            kwargs["local_dir"] = local_dir
        path = snapshot_download(**kwargs)
        logger.warning(
            "[ICEdit] HuggingFace 下载完成: %s (%.1fs) -> %s",
            repo_id,
            time.time() - t0,
            path,
        )
        return str(path)
    except Exception as e:
        logger.warning(
            "[ICEdit] HuggingFace 下载失败 %s (%.1fs): %s",
            repo_id,
            time.time() - t0,
            e,
        )
        return None


def _prepare_icedit_code_git(
    clone_path: Path, repo_url: str, ws: str
) -> bool:
    if icedit_repo_ready(clone_path):
        logger.warning("[ICEdit] 代码仓库已就绪 (git): %s", clone_path)
        return False
    if clone_path.exists():
        logger.warning(
            "[ICEdit] 目录存在但缺少 icedit/ 或 scripts/，请删除后重试: %s",
            clone_path,
        )
        return False
    try:
        clone_path.parent.mkdir(parents=True, exist_ok=True)
        logger.warning("[ICEdit] git clone 代码仓库 %s -> %s", repo_url, clone_path)
        t0 = time.time()
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(clone_path)],
            check=True,
            timeout=600,
            cwd=ws,
        )
        logger.warning("[ICEdit] git clone 完成 (%.1fs): %s", time.time() - t0, clone_path)
        return True
    except Exception as e:
        logger.warning("[ICEdit] git clone 失败: %s", e)
        return False


def _is_replaceable_icedit_dest(clone_path: Path) -> bool:
    if clone_path.is_symlink():
        return False
    if not clone_path.exists():
        return True
    if not clone_path.is_dir():
        return False
    is_empty = not any(clone_path.iterdir())
    marker = clone_path / _MANAGED_MARKER
    is_managed = not marker.is_symlink() and marker.is_file()
    return is_empty or is_managed


def _prepare_icedit_code_hf(clone_path: Path, space_id: str) -> bool:
    """Download ICEdit inference code from Hugging Face Space into a staged directory."""
    import shutil
    import tempfile

    if clone_path.is_symlink():
        logger.warning("[ICEdit] Refusing symlink destination: %s", clone_path)
        return False
    if clone_path.exists() and icedit_repo_ready(clone_path):
        logger.warning("[ICEdit] HF 代码目录已就绪: %s", clone_path)
        return False
    if not _is_replaceable_icedit_dest(clone_path):
        logger.warning(
            "[ICEdit] Refusing to delete existing non-empty directory without %s: %s. "
            "Remove it manually or point clone_dir to an empty path.",
            _MANAGED_MARKER,
            clone_path,
        )
        return False

    clone_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{clone_path.name}.staging.", dir=str(clone_path.parent))
    )
    backup: Optional[Path] = None
    try:
        path = _snapshot_hf_repo(
            space_id,
            repo_type="space",
            local_dir=str(staging),
            label="ICEdit 代码(Space)",
        )
        if not (path and icedit_repo_ready(staging)):
            logger.warning(
                "[ICEdit] HF Space %s 拉取后仓库仍不完整（缺少 icedit/ 或 scripts/）",
                space_id,
            )
            return False
        (staging / _MANAGED_MARKER).write_text(
            "managed by photoagent icedit_bootstrap\n", encoding="utf-8"
        )
        with _SWAP_LOCK:
            if not _is_replaceable_icedit_dest(clone_path):
                logger.warning(
                    "[ICEdit] Destination changed to unmanaged contents during download; "
                    "aborting replacement: %s",
                    clone_path,
                )
                return False
            if clone_path.exists():
                backup = (
                    clone_path.parent
                    / f".{clone_path.name}.backup.{os.getpid()}.{id(staging)}"
                )
                clone_path.rename(backup)
            try:
                staging.rename(clone_path)
            except Exception:
                if backup is not None and backup.exists() and not clone_path.exists():
                    backup.rename(clone_path)
                raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return True
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _icedit_weight_repo_ids(api_config: Dict[str, Any]) -> List[Tuple[str, str]]:
    flux_id = str(
        api_config.get("icedit_flux_path")
        or api_config.get("flux_path")
        or DEFAULT_FLUX_ID
    )
    lora_id = str(
        api_config.get("icedit_lora_path")
        or api_config.get("lora_path")
        or DEFAULT_LORA_ID
    )
    out: List[Tuple[str, str]] = []
    for rid, label in ((flux_id, "Flux Fill"), (lora_id, "ICEdit MoE LoRA")):
        if not rid or rid.startswith(".") or ".." in rid:
            continue
        if os.path.isdir(rid):
            logger.warning("[ICEdit] %s 使用本地目录: %s", label, rid)
            continue
        if "/" not in rid:
            continue
        out.append((rid, label))
    return out


def try_prepare_local_icedit(api_config: Dict[str, Any], workspace: Optional[str] = None) -> bool:
    """
    确保本地有 ICEdit 代码；并从 HuggingFace 预拉 Flux Fill + MoE LoRA 权重。
    不依赖 server_info_path；不发起 HTTP。
    """
    ws = workspace or os.getcwd()
    clone_dir = (api_config.get("clone_dir") or "third_party/ICEdit").strip()
    clone_path = _resolve_path(clone_dir, ws)
    repo_url = (api_config.get("clone_url") or DEFAULT_REPO).strip()
    clone_source = str(api_config.get("icedit_clone_source", "auto")).strip().lower()
    hf_space = str(api_config.get("icedit_hf_code_repo") or DEFAULT_HF_SPACE).strip()
    did = False

    logger.warning(
        "[ICEdit] ── 准备开始 ── 代码来源=%s；权重来自 HuggingFace（%s）；缓存 %s",
        clone_source,
        ", ".join(r[0] for r in _icedit_weight_repo_ids(api_config)) or "(未配置)",
        _hf_cache_dir(),
    )

    # 1) 代码仓库
    if clone_source in ("hf", "auto"):
        if _prepare_icedit_code_hf(clone_path, hf_space):
            did = True
        elif clone_source == "hf":
            logger.warning(
                "[ICEdit] 仅 HF 模式：Space 拉取失败，请检查网络或改 icedit_clone_source: git"
            )
    if clone_source in ("git", "auto") and not icedit_repo_ready(clone_path):
        if _prepare_icedit_code_git(clone_path, repo_url, ws):
            did = True

    if not icedit_repo_ready(clone_path):
        logger.warning(
            "[ICEdit] 代码仓库未就绪: %s（需要 icedit/ 或 scripts/inference_moe.py）",
            clone_path,
        )
    else:
        logger.warning("[ICEdit] 代码仓库就绪: %s", clone_path)

    # 2) HF 权重预拉（与 LocalICEditImageEditor.from_pretrained 使用同一 repo id）
    if not bool(api_config.get("icedit_prefetch_weights", True)):
        logger.warning("[ICEdit] icedit_prefetch_weights=false，跳过 HF 权重预拉")
        return did

    weight_ids = _icedit_weight_repo_ids(api_config)
    for i, (rid, label) in enumerate(weight_ids, start=1):
        logger.warning("[ICEdit] 权重预拉 (%d/%d) %s: %s", i, len(weight_ids), label, rid)
        if _snapshot_hf_repo(rid, repo_type="model", label=label):
            did = True

    logger.warning("[ICEdit] ── 准备结束 ──（若仍卡住，下一步为加载 FluxFillPipeline）")
    return did


def try_bootstrap_icedit(api_config: Dict[str, Any], workspace: Optional[str] = None) -> bool:
    """
    仅当 icedit_editor.transport 为 http：克隆（若缺）并写入 server_info.json。
    不启动本地 FastAPI 子进程。
    """
    transport = str(api_config.get("transport", "local")).strip().lower()
    if transport not in ("http", "legacy_http"):
        return False

    if not api_config.get("auto_bootstrap") and os.environ.get(
        "ICEDIT_AUTO_BOOTSTRAP", ""
    ).strip() not in (
        "1",
        "true",
        "yes",
    ):
        return False

    ws = workspace or os.getcwd()
    server_rel = (api_config.get("server_info_path") or "").strip()
    if not server_rel:
        logger.warning("[ICEdit HTTP bootstrap] 缺少 server_info_path，跳过")
        return False
    server_path = _resolve_path(server_rel, ws)
    clone_dir = (api_config.get("clone_dir") or "third_party/ICEdit").strip()
    clone_path = _resolve_path(clone_dir, ws)
    env_base = os.environ.get("ICEDIT_API_BASE", "").strip()
    cfg_base = (api_config.get("default_local_base") or "http://127.0.0.1:23450").strip()
    default_base = (env_base if env_base.startswith("http") else cfg_base).rstrip("/")
    repo_url = (api_config.get("clone_url") or DEFAULT_REPO).strip()
    clone_source = str(api_config.get("icedit_clone_source", "auto")).strip().lower()
    hf_space = str(api_config.get("icedit_hf_code_repo") or DEFAULT_HF_SPACE).strip()

    did = False
    if clone_source in ("hf", "auto"):
        if _prepare_icedit_code_hf(clone_path, hf_space):
            did = True
    if clone_source in ("git", "auto") and not icedit_repo_ready(clone_path):
        if _prepare_icedit_code_git(clone_path, repo_url, ws):
            did = True
    elif clone_path.exists():
        logger.info("[ICEdit HTTP bootstrap] 仓库目录已存在: %s", clone_path)

    if server_path.is_symlink():
        logger.warning(
            "[ICEdit HTTP bootstrap] Refusing symlinked server_info_path: %s",
            server_path,
        )
        return did

    if server_path.exists():
        try:
            with open(server_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            ex_url = str(existing.get("base_url") or "").strip()
            if ex_url.startswith("http"):
                low = ex_url.lower()
                if "127.0.0.1" not in ex_url and "localhost" not in low:
                    logger.info(
                        "[ICEdit HTTP bootstrap] 保留已有 server_info base_url: %s",
                        ex_url,
                    )
                    return did
        except Exception as e:
            logger.debug("[ICEdit HTTP bootstrap] 读 server_info: %s", e)

    try:
        import tempfile

        server_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"base_url": default_base}
        fd, tmp_name = tempfile.mkstemp(
            prefix=".icedit_server_info.", suffix=".tmp", dir=str(server_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
            if server_path.is_symlink():
                raise RuntimeError(f"Refusing symlinked server_info_path: {server_path}")
            os.replace(tmp_name, server_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        logger.warning(
            "[ICEdit HTTP bootstrap] 已写入 %s -> base_url=%s",
            server_path,
            default_base,
        )
        did = True
    except Exception as e:
        logger.warning("[ICEdit HTTP bootstrap] 写入 server_info 失败: %s", e)
        return False
    return did
