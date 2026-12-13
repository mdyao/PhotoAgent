"""
BAGEL 本地推理引导：克隆官方仓库、解析权重路径、懒加载 InterleaveInferencer。

官方仓库: https://github.com/ByteDance-Seed/Bagel
权重: ByteDance-Seed/BAGEL-7B-MoT（需 ema.safetensors）
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_BAGEL_REPO = "https://github.com/ByteDance-Seed/Bagel.git"
DEFAULT_MODEL_ID = "ByteDance-Seed/BAGEL-7B-MoT"
DEFAULT_CLONE_DIR = "third_party/BAGEL"

_inferencer = None
_inferencer_lock = threading.Lock()
_inferencer_key: Optional[str] = None


def bagel_repo_ready(repo_path: Path) -> bool:
    """官方 BAGEL 仓库是否具备推理入口。"""
    if not repo_path.is_dir():
        return False
    return (repo_path / "inferencer.py").is_file() and (repo_path / "modeling").is_dir()


def bagel_weights_ready(model_path: Path) -> bool:
    return (model_path / "ema.safetensors").is_file()


def resolve_bagel_repo(cfg: Dict[str, Any]) -> Path:
    raw = (
        cfg.get("bagel_repo")
        or cfg.get("repo_path")
        or os.environ.get("BAGEL_REPO", "")
        or DEFAULT_CLONE_DIR
    )
    p = Path(str(raw)).expanduser()
    if not p.is_absolute():
        p = Path(os.getcwd()) / p
    return p.resolve()


def resolve_bagel_model_path(cfg: Dict[str, Any]) -> Path:
    raw = cfg.get("model_path") or cfg.get("model_dir") or cfg.get("model_id") or DEFAULT_MODEL_ID
    s = str(raw).strip()
    if s and os.path.isdir(s):
        return Path(s).resolve()
    from .model_download import resolve_model_path

    resolved = resolve_model_path(
        s or DEFAULT_MODEL_ID,
        hub=str(cfg.get("model_hub", "auto")),
        cache_dir=cfg.get("modelscope_cache"),
        local_dir=cfg.get("local_model_path"),
        ms_id=cfg.get("ms_model_id"),
        local_files_only=bool(cfg.get("local_files_only", False)),
    )
    p = Path(resolved)
    if p.is_dir():
        return p.resolve()
    from .model_download import hf_hub_snapshot_path

    snap = hf_hub_snapshot_path(str(resolved))
    if snap:
        return Path(snap).resolve()
    return p.resolve()


def try_prepare_local_bagel(cfg: Dict[str, Any]) -> bool:
    """克隆官方仓库（若缺失）并提示权重下载。"""
    repo = resolve_bagel_repo(cfg)
    if bagel_repo_ready(repo):
        return True
    if not bool(cfg.get("auto_bootstrap", False)):
        logger.warning(
            "[BAGEL] 仓库未就绪: %s（设置 bagel_repo / BAGEL_REPO 或 auto_bootstrap: true）",
            repo,
        )
        return False
    repo.parent.mkdir(parents=True, exist_ok=True)
    url = str(cfg.get("bagel_repo_url") or DEFAULT_BAGEL_REPO)
    logger.warning("[BAGEL] 正在 clone %s → %s", url, repo)
    try:
        subprocess.check_call(
            ["git", "clone", "--depth", "1", url, str(repo)],
            timeout=int(cfg.get("clone_timeout", 600)),
        )
    except Exception as e:
        logger.error("[BAGEL] git clone 失败: %s", e)
        return False
    return bagel_repo_ready(repo)


def _bagel_mode(cfg: Dict[str, Any]) -> int:
    return int(cfg.get("mode", 1))


def _require_bitsandbytes(cfg: Dict[str, Any]) -> bool:
    mode = _bagel_mode(cfg)
    if mode not in (2, 3):
        return True
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        logger.warning(
            "[BAGEL] mode=%s 需要 bitsandbytes：pip install bitsandbytes", mode
        )
        return False
    return True


def _resolve_target_gpu_ids(cfg: Dict[str, Any]) -> Optional[list]:
    """从 ``device`` / ``cuda_devices`` / ``gpu_ids`` 解析物理 GPU 编号；None 表示用全部可见卡。"""
    raw = cfg.get("cuda_devices") or cfg.get("gpu_ids")
    if raw is not None:
        if isinstance(raw, (list, tuple)):
            return [int(x) for x in raw]
        return [int(raw)]
    dev = str(cfg.get("device", "")).strip()
    if dev.startswith("cuda:"):
        try:
            return [int(dev.split(":", 1)[1])]
        except ValueError:
            pass
    return None


def _primary_cuda_device(cfg: Dict[str, Any]) -> str:
    ids = _resolve_target_gpu_ids(cfg)
    gpu = ids[0] if ids else 0
    return f"cuda:{gpu}"


def is_bagel_available(cfg: Dict[str, Any]) -> bool:
    if cfg.get("inference_cmd"):
        return True
    if not _require_bitsandbytes(cfg):
        return False
    repo = resolve_bagel_repo(cfg)
    if not bagel_repo_ready(repo):
        return False
    try:
        model_path = resolve_bagel_model_path(cfg)
    except Exception:
        return False
    return bagel_weights_ready(model_path)


def load_inferencer(cfg: Dict[str, Any]):
    """懒加载并缓存 InterleaveInferencer（线程安全）。"""
    global _inferencer, _inferencer_key

    repo = resolve_bagel_repo(cfg)
    if not bagel_repo_ready(repo):
        raise RuntimeError(
            f"BAGEL 仓库未就绪: {repo}（请 clone {DEFAULT_BAGEL_REPO} 或设置 BAGEL_REPO）"
        )

    model_path = resolve_bagel_model_path(cfg)
    if not bagel_weights_ready(model_path):
        raise RuntimeError(
            f"BAGEL 权重未就绪: {model_path}/ema.safetensors "
            f"（请 photoagent models download 或 huggingface-cli download {DEFAULT_MODEL_ID}）"
        )

    if not _require_bitsandbytes(cfg):
        raise RuntimeError(
            "[BAGEL] mode=2/3 需要 bitsandbytes：pip install bitsandbytes"
        )

    cache_key = f"{repo}|{model_path}|{cfg.get('mode', 1)}|{cfg.get('device', '')}"
    with _inferencer_lock:
        if _inferencer is not None and _inferencer_key == cache_key:
            return _inferencer

        _ensure_repo_on_path(repo)
        inferencer = _build_inferencer(model_path, cfg)
        _inferencer = inferencer
        _inferencer_key = cache_key
        logger.info("[BAGEL] InterleaveInferencer 已加载: %s", model_path)
        return inferencer


def _ensure_repo_on_path(repo: Path) -> None:
    r = str(repo.resolve())
    if r not in sys.path:
        sys.path.insert(0, r)


# BAGEL runtime sub-modules that must stay co-located on the anchor GPU when dispatching
# weights across devices (required by the upstream ByteDance-Seed/Bagel Apache-2.0 runtime).
_ANCHOR_MODULE = "language_model.model.embed_tokens"
_COLOCATED_BRIDGE_MODULES = frozenset(
    {
        "connector",
        "latent_pos_embed",
        "llm2vae",
        "time_embedder",
        "vae2llm",
        "vit_pos_embed",
    }
)


def _gpu_max_memory_map(cfg: Dict[str, Any]) -> Dict[int, str]:
    """
    每张可见 GPU 的显存上限（供 accelerate infer_auto_device_map）。

    - 未配置时按物理显存 ~90% 估算（4090 ≈ 22GiB）
    - 双卡 4090 跑 BF16 时建议显式设 ``max_memory_per_gpu: "22GiB"``，
      避免 accelerate 因默认上限过低而 offload 到 disk/cpu
    """
    import torch

    explicit = cfg.get("max_memory_per_gpu")
    targets = _resolve_target_gpu_ids(cfg)
    if targets is None:
        indices = list(range(max(1, torch.cuda.device_count())))
    else:
        indices = targets

    if explicit is not None:
        if isinstance(explicit, dict):
            return {int(k): str(v) for k, v in explicit.items()}
        return {i: str(explicit) for i in indices}

    out: Dict[int, str] = {}
    for i in indices:
        props = torch.cuda.get_device_properties(i)
        gib = max(1, int(props.total_memory * 0.90 / (1024**3)))
        out[i] = f"{gib}GiB"
    return out


def _pin_bridge_modules(device_map: Dict[str, Any], *, single_gpu: bool) -> Dict[str, Any]:
    """Pin BAGEL embedding/bridge sub-modules to a single anchor device."""
    anchor = device_map.get(_ANCHOR_MODULE, "cuda:0")
    pinned = dict(device_map)
    for mod_name in (_ANCHOR_MODULE, *_COLOCATED_BRIDGE_MODULES):
        pinned[mod_name] = anchor if (mod_name in device_map or not single_gpu) else "cuda:0"
    return pinned


def _build_device_map(model, cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from accelerate.utils import infer_auto_device_map

    budget = dict(_gpu_max_memory_map(cfg))
    if not bool(cfg.get("gpu_only", True)):
        budget["cpu"] = str(cfg.get("cpu_memory", "64GiB"))

    raw_map = infer_auto_device_map(
        model,
        max_memory=budget,
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )
    placement = _pin_bridge_modules(
        raw_map, single_gpu=(max(1, torch.cuda.device_count()) == 1)
    )

    offloaded = {k: v for k, v in placement.items() if v in ("cpu", "disk")}
    if offloaded and bool(cfg.get("gpu_only", True)):
        logger.warning(
            "[BAGEL] device_map 含 cpu/disk 层（%d 项）。"
            "双卡 4090 可设 max_memory_per_gpu: \"22GiB\"；单卡请 mode: 2 (NF4)。"
            "详情: %s",
            len(offloaded),
            list(offloaded.items())[:5],
        )
    return placement


def _load_bagel_subconfigs(weights_root: Path):
    """Read upstream BAGEL LLM/ViT/VAE component configs from a local checkpoint directory."""
    from modeling.autoencoder import load_ae
    from modeling.bagel import Qwen2Config, SiglipVisionConfig

    llm_cfg = Qwen2Config.from_json_file(str(weights_root / "llm_config.json"))
    for attr, val in (
        ("qk_norm", True),
        ("tie_word_embeddings", False),
        ("layer_module", "Qwen2MoTDecoderLayer"),
    ):
        setattr(llm_cfg, attr, val)

    vit_cfg = SiglipVisionConfig.from_json_file(str(weights_root / "vit_config.json"))
    vit_cfg.rope = False
    vit_cfg.num_hidden_layers = int(vit_cfg.num_hidden_layers) - 1

    # Keep the autoencoder in eval mode on CPU float32 for compatibility with quantized MoT weights.
    ae_net, ae_cfg = load_ae(local_path=str(weights_root / "ae.safetensors"))
    return llm_cfg, vit_cfg, ae_net.eval(), ae_cfg


def _dispatch_bagel_checkpoint(
    skeleton_model: Any,
    checkpoint_path: Path,
    device_map: Dict[str, Any],
    cfg: Dict[str, Any],
):
    """Materialize BAGEL weights onto ``device_map`` in BF16 (1), NF4 4-bit (2), or INT8 (3)."""
    import torch
    from accelerate import load_checkpoint_and_dispatch
    from accelerate.utils import BnbQuantizationConfig, load_and_quantize_model

    precision_mode = int(cfg.get("mode", 1))
    offload_dir = str(cfg.get("offload_folder", "offload"))
    ckpt_str = str(checkpoint_path)

    if precision_mode == 1:
        loaded = load_checkpoint_and_dispatch(
            skeleton_model,
            checkpoint=ckpt_str,
            device_map=device_map,
            offload_buffers=bool(cfg.get("offload_buffers", True)),
            offload_folder=offload_dir,
            dtype=torch.bfloat16,
            force_hooks=True,
        )
        return loaded.eval()

    quant_presets = {
        2: dict(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
            bnb_4bit_quant_type="nf4",
        ),
        3: dict(
            load_in_8bit=True,
            torch_dtype=torch.float32,
        ),
    }
    if precision_mode not in quant_presets:
        raise ValueError(
            f"Unsupported BAGEL mode={precision_mode}; expected 1 (BF16), 2 (NF4), or 3 (INT8)"
        )
    quant_cfg = BnbQuantizationConfig(**quant_presets[precision_mode])
    loaded = load_and_quantize_model(
        skeleton_model,
        weights_location=ckpt_str,
        bnb_quantization_config=quant_cfg,
        device_map=device_map,
        offload_folder=offload_dir,
    )
    return loaded.eval()


def _build_inferencer(model_path: Path, cfg: Dict[str, Any]):
    """Construct an upstream BAGEL ``InterleaveInferencer`` for PhotoAgent runtime execution."""
    from accelerate import init_empty_weights
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from inferencer import InterleaveInferencer
    from modeling.bagel import Bagel, BagelConfig, Qwen2ForCausalLM, SiglipVisionModel
    from modeling.qwen2 import Qwen2Tokenizer

    llm_cfg, vit_cfg, ae_net, ae_cfg = _load_bagel_subconfigs(model_path)
    bagel_cfg = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_cfg,
        vit_config=vit_cfg,
        vae_config=ae_cfg,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )

    with init_empty_weights():
        bagel_net = Bagel(
            Qwen2ForCausalLM(llm_cfg),
            SiglipVisionModel(vit_cfg),
            bagel_cfg,
        )
        bagel_net.vit_model.vision_model.embeddings.convert_conv2d_to_linear(
            vit_cfg, meta=True
        )

    tok, special_ids, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(str(model_path)))
    device_map = _build_device_map(bagel_net, cfg)
    bagel_net = _dispatch_bagel_checkpoint(
        bagel_net, model_path / "ema.safetensors", device_map, cfg
    )

    return InterleaveInferencer(
        bagel_net,
        ae_net,
        tok,
        ImageTransform(1024, 512, 16),
        ImageTransform(980, 224, 14),
        special_ids,
    )


def default_edit_hyperparameters(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """与官方 app.py 图像编辑默认值对齐。"""
    cfg_interval = cfg.get("cfg_interval", 0.0)
    if isinstance(cfg_interval, (list, tuple)) and len(cfg_interval) >= 2:
        interval = [float(cfg_interval[0]), float(cfg_interval[1])]
    else:
        interval = [float(cfg_interval), 1.0]
    return {
        "think": bool(cfg.get("think", False)),
        "cfg_text_scale": float(cfg.get("cfg_text_scale", 4.0)),
        "cfg_img_scale": float(cfg.get("cfg_img_scale", 2.0)),
        "cfg_interval": interval,
        "timestep_shift": float(cfg.get("timestep_shift", 3.0)),
        "num_timesteps": int(cfg.get("num_timesteps", 50)),
        "cfg_renorm_min": float(cfg.get("cfg_renorm_min", 0.0)),
        "cfg_renorm_type": str(cfg.get("cfg_renorm_type", "text_channel")),
        "max_think_token_n": int(cfg.get("max_think_token_n", 1024)),
        "do_sample": bool(cfg.get("do_sample", False)),
        "text_temperature": float(cfg.get("text_temperature", 0.3)),
    }
