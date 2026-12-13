"""
统一模型下载：HuggingFace Hub 与魔搭 ModelScope。

供 FluxImageEditor、ModelHub、icedit_bootstrap 等按需解析本地路径或 repo id。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from .model_manifest import ModelRequirement

logger = logging.getLogger(__name__)

_HUB_ALIASES = {
    "hf": "huggingface",
    "huggingface": "huggingface",
    "hugging_face": "huggingface",
    "ms": "modelscope",
    "modelscope": "modelscope",
    "魔搭": "modelscope",
}


def normalize_hub(hub: Optional[str]) -> str:
    """返回 huggingface | modelscope | auto。"""
    if not hub:
        return "auto"
    key = str(hub).strip().lower()
    return _HUB_ALIASES.get(key, key if key in ("auto", "huggingface", "modelscope") else "auto")


def _resolve_cache_dir(cache_dir: Optional[str]) -> Optional[str]:
    if not cache_dir:
        return os.environ.get("MODELSCOPE_CACHE") or None
    from photoagent.sub_agents.execution_common import resolve_config_text

    return resolve_config_text(cache_dir, "") or None


def _modelscope_available() -> bool:
    try:
        import modelscope  # noqa: F401

        return True
    except ImportError:
        return False


def pick_hub(hub: str = "auto") -> str:
    """auto：读 MODEL_HUB，未设置时若已安装 modelscope 则优先 modelscope。"""
    normalized = normalize_hub(hub)
    if normalized != "auto":
        return normalized
    env_hub = normalize_hub(os.environ.get("MODEL_HUB", ""))
    if env_hub != "auto":
        return env_hub
    if _modelscope_available():
        return "modelscope"
    return "huggingface"


def resolve_model_path(
    model_id: str,
    *,
    hub: str = "auto",
    cache_dir: Optional[str] = None,
    local_dir: Optional[str] = None,
    local_files_only: bool = False,
    ms_id: Optional[str] = None,
) -> str:
    """
    返回 diffusers ``from_pretrained`` 可用的路径或 repo id。

    - ``local_dir`` 非空且目录存在 → 直接返回
    - ``huggingface`` → 返回 ``model_id``（HF 缓存）
    - ``modelscope`` → ``snapshot_download`` 到 cache，返回本地目录
    """
    if not model_id or not str(model_id).strip():
        raise ValueError("model_id 不能为空")

    model_id = str(model_id).strip()
    if local_dir:
        p = Path(local_dir).expanduser()
        if p.is_dir() and any(p.iterdir()):
            logger.debug("[model_download] 使用本地目录: %s", p)
            return str(p.resolve())

    if Path(model_id).expanduser().is_dir():
        return str(Path(model_id).expanduser().resolve())

    chosen = pick_hub(hub)
    if chosen == "huggingface":
        return model_id

    if not _modelscope_available():
        logger.warning(
            "[model_download] 未安装 modelscope，回退 huggingface: %s", model_id
        )
        return model_id

    repo = (ms_id or model_id).strip()
    cache = _resolve_cache_dir(cache_dir)
    try:
        from modelscope import snapshot_download

        kwargs = {"model_id": repo}
        if cache:
            kwargs["cache_dir"] = cache
        if local_files_only:
            kwargs["local_files_only"] = True
        path = snapshot_download(**kwargs)
        logger.info("[model_download] ModelScope 已解析 %s -> %s", repo, path)
        return path
    except Exception as e:
        if local_files_only:
            raise
        logger.warning(
            "[model_download] ModelScope 下载 %s 失败，回退 huggingface: %s", repo, e
        )
        return model_id


@dataclass
class ModelCacheStatus:
    requirement: "ModelRequirement"
    status: str  # ready | missing
    cache_path: str = ""
    message: str = ""


@dataclass
class EnsureSnapshotResult:
    repo_id: str
    path: str
    skipped: bool = False


def _hub_cache_root() -> Optional[Path]:
    hub_root = (
        os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or ""
    ).strip()
    if not hub_root:
        hf_home = (os.environ.get("HF_HOME") or "").strip()
        if hf_home:
            hub_root = os.path.join(hf_home, "hub")
    if not hub_root:
        # Same default as huggingface_hub: ~/.cache/huggingface/hub (respects XDG_CACHE_HOME)
        xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip() or os.path.join(
            os.path.expanduser("~"), ".cache"
        )
        hub_root = os.path.join(xdg, "huggingface", "hub")
    return Path(hub_root)


def hf_hub_snapshot_path(repo_id: str) -> Optional[str]:
    """
    返回 HF hub 中 models--*/snapshots/<rev>/ 路径（若已有非空 snapshot）。

    不依赖 ``try_to_load_from_cache``（hf_hub>=1.12 需 filename，无法整库探活）。
    """
    root = _hub_cache_root()
    if not root or not repo_id or "/" not in repo_id:
        return None
    slug = "models--" + repo_id.replace("/", "--")
    repo_dir = root / slug
    snapshots = repo_dir / "snapshots"
    if snapshots.is_dir():
        candidates = sorted(
            (p for p in snapshots.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for snap in candidates:
            if any(snap.iterdir()):
                return str(snap.resolve())
        return None
    if repo_dir.is_dir() and any(repo_dir.iterdir()):
        return str(repo_dir.resolve())
    return None


def hf_hub_cache_path(repo_id: str) -> Optional[str]:
    """返回 HF hub 中已缓存 snapshot 路径（若存在）。"""
    return hf_hub_snapshot_path(repo_id)


def hf_hub_model_cached(repo_id: str) -> bool:
    return hf_hub_snapshot_path(repo_id) is not None


def model_weights_ready(req: "ModelRequirement") -> bool:
    """单条 manifest 需求是否已在本地缓存/目录中。"""
    if req.kind == "vlm":
        return local_diffusion_weights_ready(req.repo_id, hub="huggingface")
    return local_diffusion_weights_ready(
        req.repo_id,
        hub=req.hub,
        cache_dir=req.cache_dir,
        local_dir=req.local_dir,
        ms_id=req.ms_id,
    )


def resolve_display_cache_path(req: "ModelRequirement") -> str:
    if req.local_dir and Path(req.local_dir).expanduser().is_dir():
        return str(Path(req.local_dir).expanduser().resolve())
    if req.kind == "vlm" or pick_hub(req.hub) == "huggingface":
        p = hf_hub_cache_path(req.repo_id)
        if p:
            return p
    chosen = pick_hub(req.hub)
    if chosen == "modelscope" and _modelscope_available():
        repo = (req.ms_id or req.repo_id).strip()
        cache = _resolve_cache_dir(req.cache_dir)
        if cache:
            for name in (repo, repo.replace("/", "___")):
                c = Path(cache) / name
                if c.is_dir() and any(c.iterdir()):
                    return str(c.resolve())
    return ""


def summarize_cache_status(requirements: List["ModelRequirement"]) -> List[ModelCacheStatus]:
    out: List[ModelCacheStatus] = []
    for req in requirements:
        ready = model_weights_ready(req)
        path = resolve_display_cache_path(req) if ready else ""
        out.append(
            ModelCacheStatus(
                requirement=req,
                status="ready" if ready else "missing",
                cache_path=path,
                message="cached" if ready else "not in HF/MS cache",
            )
        )
    return out


def _hf_download_token() -> Optional[str]:
    for key in ("HUGGING_FACE_HUB_TOKEN", "HF_TOKEN"):
        v = (os.environ.get(key) or "").strip()
        if v:
            return v
    return None


def ensure_hf_snapshot(
    repo_id: str,
    *,
    hub: str = "auto",
    cache_dir: Optional[str] = None,
    ms_id: Optional[str] = None,
    local_dir: Optional[str] = None,
    force: bool = False,
    kind: str = "diffusion",
) -> EnsureSnapshotResult:
    """
    确保 repo 在 HF hub 或 ModelScope 缓存中；已存在则跳过。
    不写入 PHOTOAGENT_MODELS_CACHE 独立目录（HF 优先策略）。
    """
    from .model_manifest import ModelRequirement

    req = ModelRequirement(
        id=repo_id,
        kind=kind,
        repo_id=repo_id,
        hub=hub,
        cache_dir=cache_dir,
        ms_id=ms_id,
        local_dir=local_dir,
    )
    if not force and model_weights_ready(req):
        path = resolve_display_cache_path(req) or repo_id
        logger.info("[model_download] 已缓存，跳过下载: %s -> %s", repo_id, path)
        return EnsureSnapshotResult(repo_id=repo_id, path=path, skipped=True)

    chosen = pick_hub(hub)
    logger.warning(
        "[model_download] 开始下载 %s via %s（写入 HF_HOME/MS 缓存）…",
        repo_id,
        chosen,
    )

    if chosen == "modelscope" and _modelscope_available():
        repo = (ms_id or repo_id).strip()
        cache = _resolve_cache_dir(cache_dir)
        try:
            from modelscope import snapshot_download

            kwargs = {"model_id": repo}
            if cache:
                kwargs["cache_dir"] = cache
            path = str(snapshot_download(**kwargs))
            logger.warning("[model_download] ModelScope 完成: %s", path)
            return EnsureSnapshotResult(repo_id=repo_id, path=path, skipped=False)
        except Exception as e:
            logger.warning("[model_download] ModelScope 失败，回退 HF: %s", e)

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError

    token = _hf_download_token()
    kwargs = {"repo_id": repo_id, "repo_type": "model"}
    if token:
        kwargs["token"] = token
    try:
        path = str(snapshot_download(**kwargs))
    except GatedRepoError as e:
        hint = (
            f"Model '{repo_id}' is a gated Hugging Face repository. "
            "Accept the model terms on https://huggingface.co and set HF_TOKEN "
            "in your environment or .env before retrying."
        )
        raise RuntimeError(f"{hint}\nOriginal error: {e}") from e
    logger.warning("[model_download] HuggingFace 完成: %s", path)
    return EnsureSnapshotResult(repo_id=repo_id, path=path, skipped=False)


def ensure_requirements_downloaded(
    requirements: List["ModelRequirement"],
    *,
    hub: str = "auto",
    force: bool = False,
    dry_run: bool = False,
) -> List[EnsureSnapshotResult]:
    results: List[EnsureSnapshotResult] = []
    statuses = summarize_cache_status(requirements)
    for st in statuses:
        if st.status == "ready" and not force:
            results.append(
                EnsureSnapshotResult(
                    repo_id=st.requirement.repo_id,
                    path=st.cache_path or st.requirement.repo_id,
                    skipped=True,
                )
            )
            continue
        if dry_run:
            logger.info("[model_download] dry-run 将下载: %s", st.requirement.repo_id)
            continue
        r = st.requirement
        results.append(
            ensure_hf_snapshot(
                r.repo_id,
                hub=hub,
                cache_dir=r.cache_dir,
                ms_id=r.ms_id,
                local_dir=r.local_dir,
                force=force,
                kind=r.kind,
            )
        )
    return results


def local_diffusion_weights_ready(
    model_id: str,
    *,
    hub: str = "auto",
    cache_dir: Optional[str] = None,
    local_dir: Optional[str] = None,
    ms_id: Optional[str] = None,
) -> bool:
    """检查本地 diffusion 权重是否已在缓存/目录中（不加载 pipeline）。"""
    if not model_id or not str(model_id).strip():
        return False
    model_id = str(model_id).strip()
    if local_dir:
        p = Path(local_dir).expanduser()
        if p.is_dir() and any(p.iterdir()):
            return True
    if Path(model_id).expanduser().is_dir() and any(Path(model_id).expanduser().iterdir()):
        return True

    chosen = pick_hub(hub)
    if chosen == "modelscope" and _modelscope_available():
        repo = (ms_id or model_id).strip()
        cache = _resolve_cache_dir(cache_dir)
        ms_name = repo.replace("/", "___")
        if cache:
            candidates = [
                Path(cache) / repo,
                Path(cache) / ms_name,
            ]
            for c in candidates:
                if c.is_dir() and any(c.iterdir()):
                    return True
        return False

    return hf_hub_model_cached(model_id)


def download_model_to_dir(
    model_id: str,
    local_dir: Path,
    *,
    hub: str = "auto",
    ms_id: Optional[str] = None,
) -> Path:
    """将模型下载到指定目录（ModelHub install 使用）。"""
    local_dir = Path(local_dir).expanduser()
    local_dir.mkdir(parents=True, exist_ok=True)
    chosen = pick_hub(hub)

    if chosen == "modelscope" and _modelscope_available():
        repo = (ms_id or model_id).strip()
        from modelscope import snapshot_download

        path = snapshot_download(model_id=repo, local_dir=str(local_dir))
        return Path(path)

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
    )
    return local_dir
