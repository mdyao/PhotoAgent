"""
专业化图像编辑 Adapter — 人脸修复、人脸增强、超分辨率，
以及统一多模态模型（BAGEL、Qwen-Image-Edit）。

所有 adapter 均采用延迟加载策略：
- 启动时不加载模型权重，避免增加冷启动时间
- 首次 edit() 调用时触发 ModelHub 检查 + 模型初始化
- _check_availability() 只检查 pip 包，不加载模型
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, Optional

from PIL import Image

from .editor_registry import BaseEditorAdapter, ModelCapabilityProfile
from .model_hub import ModelHub, ModelNotAvailableError

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# CodeFormer — 盲人脸修复
# ──────────────────────────────────────────────────────────────────────────────

class CodeFormerAdapter(BaseEditorAdapter):
    """
    CodeFormer 盲人脸修复 Adapter。

    适用场景：
    - 历史老照片修复
    - 压缩失真/模糊的人像
    - 低分辨率人脸放大修复

    fidelity: 0.0 = 强力修复（忽略原貌），1.0 = 保留原貌（轻微增强）
    推荐对低质量图用 0.5，对高清图精修用 0.8。
    """

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._hub = ModelHub()
        self._model = None
        self._device = profile.api_config.get("device", "cuda")
        self._default_fidelity = float(profile.api_config.get("fidelity", 0.7))

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        self._lazy_init()
        import numpy as np
        import torch

        fidelity = float(action.get("fidelity", self._default_fidelity))
        # CodeFormer 要求 BGR uint8 numpy array
        img_np = np.array(image.convert("RGB"))[:, :, ::-1]  # RGB→BGR

        with torch.no_grad():
            restored, _, _ = self._model(
                torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
                .float().div(255.).to(self._device),
                w=fidelity,
                adain=True,
            )
        # 转回 PIL
        restored_np = (
            restored.squeeze(0).permute(1, 2, 0)
            .clamp(0, 1).mul(255).byte().cpu().numpy()
        )
        return Image.fromarray(restored_np[:, :, ::-1])  # BGR→RGB

    def _check_availability(self) -> bool:
        try:
            import basicsr  # noqa
            import facexlib  # noqa
            return True
        except ImportError:
            return False

    def _lazy_init(self):
        if self._model is not None:
            return
        try:
            from pathlib import Path

            cfg_dir = self.profile.api_config.get("model_path")
            model_path = (
                Path(cfg_dir).expanduser()
                if cfg_dir
                else (self._hub.cache_dir / "codeformer")
            )
            model_path.mkdir(parents=True, exist_ok=True)

            import importlib

            # 动态加载 CodeFormer net（与原仓库一致的方式）
            import sys

            import torch
            from basicsr.utils.download_util import load_file_from_url
            sys.path.insert(0, str(model_path))

            # 尝试从下载目录导入 net
            try:
                from basicsr.archs.codeformer_arch import CodeFormer as CFNet
            except ImportError:
                # 回退：直接从 model_path 加载
                spec = importlib.util.spec_from_file_location(
                    "codeformer_arch",
                    str(model_path / "basicsr" / "archs" / "codeformer_arch.py")
                )
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                CFNet = mod.CodeFormer

            ckpt_path = model_path / "weights" / "CodeFormer" / "codeformer.pth"
            if not ckpt_path.exists():
                # 尝试从 HuggingFace 直接下载权重
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                load_file_from_url(
                    url="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
                    model_dir=str(ckpt_path.parent),
                    progress=True,
                    file_name="codeformer.pth",
                )

            net = CFNet(
                dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                connect_list=["32", "64", "128", "256"],
            ).to(self._device)
            ckpt = torch.load(str(ckpt_path), map_location=self._device)
            net.load_state_dict(ckpt["params_ema"])
            net.eval()
            self._model = net
            logger.info(f"[CodeFormer] 模型加载完成，device={self._device}")

        except ModelNotAvailableError:
            raise
        except Exception as e:
            raise RuntimeError(f"[CodeFormer] 模型初始化失败: {e}") from e


# ──────────────────────────────────────────────────────────────────────────────
# GFPGAN — 轻量人脸增强
# ──────────────────────────────────────────────────────────────────────────────

class GFPGANAdapter(BaseEditorAdapter):
    """
    GFPGAN v1.4 人脸增强 Adapter。

    适用场景：
    - 人像照片肤色/细节增强
    - 轻度质量提升（比 CodeFormer 更快，但修复能力稍弱）

    比 CodeFormer 轻量（350MB vs 1.4GB），适合对速度敏感的场景。
    """

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._hub = ModelHub()
        self._enhancer = None
        self._device = profile.api_config.get("device", "cuda")
        self._version = str(profile.api_config.get("version", "1.4"))

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        self._lazy_init()
        import numpy as np

        img_np = np.array(image.convert("RGB"))[:, :, ::-1]  # RGB→BGR
        _, _, restored_img = self._enhancer.enhance(
            img_np,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
        )
        if restored_img is None:
            logger.warning("[GFPGAN] 未检测到人脸，返回原图")
            return image
        return Image.fromarray(restored_img[:, :, ::-1])  # BGR→RGB

    def _check_availability(self) -> bool:
        try:
            import gfpgan  # noqa
            return True
        except ImportError:
            return False

    def _lazy_init(self):
        if self._enhancer is not None:
            return
        try:
            from pathlib import Path

            from gfpgan import GFPGANer

            cfg_dir = self.profile.api_config.get("model_path")
            model_path = Path(cfg_dir).expanduser() if cfg_dir else (self._hub.cache_dir / "gfpgan")
            ckpt_candidates = [
                model_path / "GFPGANv1.4.pth",
                model_path / f"GFPGANv{self._version}.pth",
            ] if model_path.is_dir() else []

            # 找到权重文件
            ckpt_path = None
            for c in ckpt_candidates:
                if c.exists():
                    ckpt_path = str(c)
                    break

            self._enhancer = GFPGANer(
                model_path=ckpt_path,  # None 时 GFPGANer 会自动下载
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
            )
            logger.info(f"[GFPGAN] 模型加载完成，version={self._version}")

        except ModelNotAvailableError:
            raise
        except Exception as e:
            raise RuntimeError(f"[GFPGAN] 模型初始化失败: {e}") from e


# ──────────────────────────────────────────────────────────────────────────────
# Real-ESRGAN — 超分辨率
# ──────────────────────────────────────────────────────────────────────────────

class RealESRGANAdapter(BaseEditorAdapter):
    """
    Real-ESRGAN 超分辨率 Adapter。

    适用场景：
    - 低分辨率图片放大（×2 / ×4）
    - 去噪 + 锐化
    - 细节增强

    注意：输出图像尺寸会变大（×scale 倍）。对已是高清的图慎用。
    """

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._hub = ModelHub()
        self._upsampler = None
        self._device = profile.api_config.get("device", "cuda")
        self._scale = int(profile.api_config.get("scale", 4))
        self._model_name = profile.api_config.get(
            "model_name", f"RealESRGAN_x{self._scale}plus"
        )

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        self._lazy_init()
        import numpy as np

        # 支持 action 中覆盖 scale
        scale = int(action.get("scale", self._scale))
        img_np = np.array(image.convert("RGB"))[:, :, ::-1]  # RGB→BGR

        try:
            output, _ = self._upsampler.enhance(img_np, outscale=scale)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # OOM 时降级到 CPU
                logger.warning("[RealESRGAN] GPU OOM，尝试 CPU 模式")
                import torch
                torch.cuda.empty_cache()
                self._upsampler.device = "cpu"
                self._upsampler.model = self._upsampler.model.to("cpu")
                output, _ = self._upsampler.enhance(img_np, outscale=scale)
            else:
                raise

        return Image.fromarray(output[:, :, ::-1])  # BGR→RGB

    def _check_availability(self) -> bool:
        try:
            from realesrgan import RealESRGANer  # noqa
            return True
        except ImportError:
            return False

    def _lazy_init(self):
        if self._upsampler is not None:
            return
        try:
            from pathlib import Path

            import torch
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer

            # 模型架构配置
            if "x4plus_anime" in self._model_name:
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                                num_block=6, num_grow_ch=32, scale=self._scale)
            else:
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                                num_block=23, num_grow_ch=32, scale=self._scale)

            cfg_dir = self.profile.api_config.get("model_path")
            model_path = (
                Path(cfg_dir).expanduser()
                if cfg_dir
                else (self._hub.cache_dir / "realesrgan")
            )
            ckpt_candidates = [
                model_path / f"{self._model_name}.pth",
                model_path / "weights" / f"{self._model_name}.pth",
            ] if model_path.is_dir() else []

            ckpt_path = None
            for c in ckpt_candidates:
                if c and c.exists():
                    ckpt_path = str(c)
                    break

            self._upsampler = RealESRGANer(
                scale=self._scale,
                model_path=ckpt_path,  # None 时自动下载
                model=model,
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=torch.cuda.is_available() and self._device == "cuda",
                device=self._device,
            )
            logger.info(
                f"[RealESRGAN] 模型加载完成，scale={self._scale}x, "
                f"device={self._device}"
            )

        except ModelNotAvailableError:
            raise
        except Exception as e:
            raise RuntimeError(f"[RealESRGAN] 模型初始化失败: {e}") from e


# ──────────────────────────────────────────────────────────────────────────────
# Qwen-Image-Edit（diffusers QwenImageEdit / EditPlus，需较新 diffusers）
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_dtype(cfg: Dict[str, Any]):
    import torch

    raw = str(cfg.get("torch_dtype", "bf16")).lower()
    if raw in ("fp16", "float16", "half"):
        return torch.float16
    if raw in ("fp32", "float32"):
        return torch.float32
    return torch.bfloat16


def _maybe_offload_pipe(pipe, cfg: Dict[str, Any], *, device: str) -> None:
    """Apply CPU offload when forced or when free VRAM is below min_vram_gb."""
    import torch

    from .gpu_utils import cuda_free_bytes, parse_cuda_index

    seq = cfg.get("sequential_cpu_offload")
    cpu = cfg.get("cpu_offload", cfg.get("enable_model_cpu_offload", "auto"))

    def _force(v) -> Optional[bool]:
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in ("1", "true", "yes", "on", "force"):
            return True
        if s in ("0", "false", "no", "off", "none"):
            return False
        return None  # auto

    force_seq = _force(seq)
    force_cpu = _force(cpu)
    use_offload = False
    if force_seq is True or force_cpu is True:
        use_offload = True
    elif force_seq is False and force_cpu is False:
        use_offload = False
    else:
        min_gb = float(cfg.get("min_vram_gb", 22.0))
        idx = parse_cuda_index(device) or 0
        if torch.cuda.is_available():
            free_gb = cuda_free_bytes(idx) / float(1024**3)
            use_offload = free_gb < min_gb
            logger.info(
                "edit pipeline offload=auto: free=%.1fGB min=%.1fGB → %s",
                free_gb,
                min_gb,
                "offload" if use_offload else "GPU",
            )
        else:
            use_offload = True

    if not use_offload:
        if device.startswith("cuda") and torch.cuda.is_available():
            pipe.to(device)
        return

    gid = parse_cuda_index(device) or 0
    if force_seq is True and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload(gpu_id=gid)
    elif hasattr(pipe, "enable_model_cpu_offload"):
        try:
            pipe.enable_model_cpu_offload(gpu_id=gid)
        except TypeError:
            pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)


class QwenImageEditAdapter(BaseEditorAdapter):
    """Qwen/Qwen-Image-Edit-2509（Plus）或 Qwen-Image-Edit 单图编辑。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._lock = threading.Lock()
        self._pipe = None
        self._cfg = dict(profile.api_config or {})
        self._device = str(self._cfg.get("device", "cuda"))
        self._model_id = str(
            self._cfg.get("model_id", "Qwen/Qwen-Image-Edit-2509")
        )
        self._pipeline_kind = "unknown"

    def _check_availability(self) -> bool:
        try:
            import diffusers

            return hasattr(diffusers, "QwenImageEditPipeline") or hasattr(
                diffusers, "QwenImageEditPlusPipeline"
            )
        except Exception:
            return False

    def _resolve_load_path(self) -> str:
        from .model_download import resolve_model_path

        return resolve_model_path(
            self._model_id,
            hub=str(self._cfg.get("model_hub", "auto")),
            cache_dir=self._cfg.get("modelscope_cache"),
            local_dir=self._cfg.get("local_model_path"),
            ms_id=self._cfg.get("ms_model_id"),
            local_files_only=bool(self._cfg.get("local_files_only", False)),
        )

    def _lazy_init(self):
        if self._pipe is not None:
            return
        import diffusers

        self._cfg = dict(self.profile.api_config or self._cfg)
        self._device = str(self._cfg.get("device", self._device))
        self._model_id = str(self._cfg.get("model_id", self._model_id))
        dtype = _resolve_dtype(self._cfg)
        load_path = self._resolve_load_path()
        prefer_plus = any(
            x in self._model_id for x in ("2509", "2511", "Plus", "plus")
        )
        pipe_cls = None
        if prefer_plus:
            pipe_cls = getattr(diffusers, "QwenImageEditPlusPipeline", None)
            if pipe_cls is not None:
                self._pipeline_kind = "plus"
        if pipe_cls is None:
            pipe_cls = getattr(diffusers, "QwenImageEditPipeline", None)
            self._pipeline_kind = "base"
        if pipe_cls is None:
            raise RuntimeError(
                "当前 diffusers 无 QwenImageEditPipeline / Plus；"
                "请升级: pip install -U 'diffusers>=0.35'"
            )
        logger.warning(
            "🔄 [qwen_image_edit] 加载 %s (%s) …",
            self._model_id,
            self._pipeline_kind,
        )
        self._pipe = pipe_cls.from_pretrained(load_path, torch_dtype=dtype)
        _maybe_offload_pipe(self._pipe, self._cfg, device=self._device)
        logger.info(
            "[QwenImageEdit] 加载完成: %s (%s) @ %s",
            self._model_id,
            self._pipeline_kind,
            self._device,
        )

    def unload(self) -> None:
        pipe = self._pipe
        self._pipe = None
        if pipe is None:
            return
        try:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception:
            pass
        del pipe
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        # 锁仅包懒加载；推理不嵌套二次加锁
        if self._pipe is None:
            with self._lock:
                self._lazy_init()
        import torch

        from .execution import _resize_image_for_diffusion

        prompt = self._extract_prompt(action)
        max_size = int(self._cfg.get("max_image_size", 1024))
        img = _resize_image_for_diffusion(
            image.convert("RGB"), max_size=max_size, multiple=16
        )
        steps = int(
            action.get(
                "num_inference_steps",
                self._cfg.get("num_inference_steps", 40),
            )
        )
        true_cfg = float(
            action.get(
                "true_cfg_scale",
                self._cfg.get(
                    "true_cfg_scale",
                    self._cfg.get("guidance_scale", 4.0),
                ),
            )
        )
        neg = str(
            action.get(
                "negative_prompt",
                self._cfg.get("negative_prompt", " "),
            )
        )
        image_arg: Any = [img] if self._pipeline_kind == "plus" else img
        kwargs = {
            "prompt": prompt,
            "image": image_arg,
            "num_inference_steps": steps,
            "true_cfg_scale": true_cfg,
            "negative_prompt": neg,
        }
        seed = action.get("seed", self._cfg.get("seed"))
        if seed is not None:
            kwargs["generator"] = torch.Generator(
                device="cpu"
            ).manual_seed(int(seed))
        with torch.inference_mode():
            out = self._pipe(**kwargs)
        if hasattr(out, "images") and out.images:
            return out.images[0].convert("RGB")
        if isinstance(out, list) and out:
            return out[0].convert("RGB")
        return img


# ──────────────────────────────────────────────────────────────────────────────
# LongCat-Image-Edit（diffusers LongCatImageEditPipeline，需 diffusers>=0.38）
# ──────────────────────────────────────────────────────────────────────────────


class LongCatImageEditAdapter(BaseEditorAdapter):
    """meituan-longcat/LongCat-Image-Edit（及 Turbo）本地推理。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._lock = threading.Lock()
        self._pipe = None
        self._cfg = dict(profile.api_config or {})
        self._device = str(self._cfg.get("device", "cuda"))
        self._model_id = str(
            self._cfg.get("model_id", "meituan-longcat/LongCat-Image-Edit")
        )

    def _check_availability(self) -> bool:
        try:
            import diffusers

            return hasattr(diffusers, "LongCatImageEditPipeline")
        except Exception:
            return False

    def _resolve_load_path(self) -> str:
        from .model_download import resolve_model_path

        return resolve_model_path(
            self._model_id,
            hub=str(self._cfg.get("model_hub", "auto")),
            cache_dir=self._cfg.get("modelscope_cache"),
            local_dir=self._cfg.get("local_model_path"),
            ms_id=self._cfg.get("ms_model_id"),
            local_files_only=bool(self._cfg.get("local_files_only", False)),
        )

    def _lazy_init(self):
        if self._pipe is not None:
            return
        import diffusers

        self._cfg = dict(self.profile.api_config or self._cfg)
        self._device = str(self._cfg.get("device", self._device))
        self._model_id = str(self._cfg.get("model_id", self._model_id))
        pipe_cls = getattr(diffusers, "LongCatImageEditPipeline", None)
        if pipe_cls is None:
            raise RuntimeError(
                "当前 diffusers 无 LongCatImageEditPipeline；"
                "请升级: pip install -U 'diffusers>=0.38'"
            )
        dtype = _resolve_dtype(self._cfg)
        load_path = self._resolve_load_path()
        logger.warning(
            "🔄 [longcat] 加载 LongCatImageEditPipeline %s …", self._model_id
        )
        self._pipe = pipe_cls.from_pretrained(load_path, torch_dtype=dtype)
        _maybe_offload_pipe(self._pipe, self._cfg, device=self._device)
        logger.info(
            "[LongCat] 加载完成: %s @ %s", self._model_id, self._device
        )

    def unload(self) -> None:
        pipe = self._pipe
        self._pipe = None
        if pipe is None:
            return
        try:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception:
            pass
        del pipe
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if self._pipe is None:
            with self._lock:
                self._lazy_init()
        import torch

        from .execution import _resize_image_for_diffusion

        prompt = self._extract_prompt(action)
        max_size = int(self._cfg.get("max_image_size", 1024))
        img = _resize_image_for_diffusion(
            image.convert("RGB"), max_size=max_size, multiple=16
        )
        steps = int(
            action.get(
                "num_inference_steps",
                self._cfg.get("num_inference_steps", 50),
            )
        )
        guidance = float(
            action.get(
                "guidance_scale",
                self._cfg.get("guidance_scale", 4.5),
            )
        )
        neg = str(
            action.get(
                "negative_prompt",
                self._cfg.get("negative_prompt", ""),
            )
        )
        kwargs: Dict[str, Any] = {
            "negative_prompt": neg,
            "guidance_scale": guidance,
            "num_inference_steps": steps,
            "num_images_per_prompt": 1,
        }
        seed = action.get("seed", self._cfg.get("seed"))
        if seed is not None:
            kwargs["generator"] = torch.Generator(device="cpu").manual_seed(
                int(seed)
            )
        with torch.inference_mode():
            # 官方签名: pipe(image, prompt, ...)
            out = self._pipe(img, prompt, **kwargs)
        if hasattr(out, "images") and out.images:
            return out.images[0].convert("RGB")
        if isinstance(out, list) and out:
            return out[0].convert("RGB")
        return img


# ──────────────────────────────────────────────────────────────────────────────
# Step1X-Edit（本地 diffusers Step1XEditPipeline）
# ──────────────────────────────────────────────────────────────────────────────


class LocalStep1XAdapter(BaseEditorAdapter):
    """stepfun-ai/Step1X-Edit-v1p1-diffusers 本地推理。

    需要较新 / 带 Step1XEditPipeline 的 diffusers（上游或 step1xedit 分支）。
    """

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._lock = threading.Lock()
        self._pipe = None
        self._cfg = dict(profile.api_config or {})
        self._device = str(self._cfg.get("device", "cuda"))
        self._model_id = str(
            self._cfg.get(
                "model_id", "stepfun-ai/Step1X-Edit-v1p1-diffusers"
            )
        )

    def _check_availability(self) -> bool:
        try:
            import diffusers

            return hasattr(diffusers, "Step1XEditPipeline")
        except Exception:
            return False

    def _resolve_load_path(self) -> str:
        from .model_download import resolve_model_path

        return resolve_model_path(
            self._model_id,
            hub=str(self._cfg.get("model_hub", "auto")),
            cache_dir=self._cfg.get("modelscope_cache"),
            local_dir=self._cfg.get("local_model_path"),
            ms_id=self._cfg.get("ms_model_id"),
            local_files_only=bool(self._cfg.get("local_files_only", False)),
        )

    def _lazy_init(self):
        if self._pipe is not None:
            return
        import diffusers

        self._cfg = dict(self.profile.api_config or self._cfg)
        self._device = str(self._cfg.get("device", self._device))
        self._model_id = str(self._cfg.get("model_id", self._model_id))
        pipe_cls = getattr(diffusers, "Step1XEditPipeline", None)
        if pipe_cls is None:
            raise RuntimeError(
                "当前 diffusers 无 Step1XEditPipeline。"
                "请升级 diffusers，或安装上游 step1xedit 分支："
                "pip install git+https://github.com/Peyton-Chen/diffusers.git@step1xedit"
            )
        dtype = _resolve_dtype(self._cfg)
        load_path = self._resolve_load_path()
        logger.warning(
            "🔄 [step1x] 加载 Step1XEditPipeline %s …", self._model_id
        )
        self._pipe = pipe_cls.from_pretrained(load_path, torch_dtype=dtype)
        _maybe_offload_pipe(self._pipe, self._cfg, device=self._device)
        logger.info(
            "[Step1X] 加载完成: %s @ %s", self._model_id, self._device
        )

    def unload(self) -> None:
        pipe = self._pipe
        self._pipe = None
        if pipe is None:
            return
        try:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception:
            pass
        del pipe
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if self._pipe is None:
            with self._lock:
                self._lazy_init()
        import torch

        from .execution import _resize_image_for_diffusion

        prompt = self._extract_prompt(action)
        max_size = int(self._cfg.get("max_image_size", 1024))
        img = _resize_image_for_diffusion(
            image.convert("RGB"), max_size=max_size, multiple=16
        )
        steps = int(
            action.get(
                "num_inference_steps",
                self._cfg.get(
                    "num_inference_steps",
                    self._cfg.get("num_steps", 28),
                ),
            )
        )
        true_cfg = float(
            action.get(
                "true_cfg_scale",
                self._cfg.get(
                    "true_cfg_scale",
                    self._cfg.get("guidance_scale", 6.0),
                ),
            )
        )
        kwargs: Dict[str, Any] = {
            "image": img,
            "prompt": prompt,
            "num_inference_steps": steps,
            "true_cfg_scale": true_cfg,
        }
        seed = action.get("seed", self._cfg.get("seed"))
        if seed is not None:
            kwargs["generator"] = torch.Generator().manual_seed(int(seed))
        with torch.inference_mode():
            out = self._pipe(**kwargs)
        if hasattr(out, "images") and out.images:
            return out.images[0].convert("RGB")
        if isinstance(out, list) and out:
            return out[0].convert("RGB")
        return img


# ──────────────────────────────────────────────────────────────────────────────
# BAGEL — 需官方代码仓库 + 本地 HF 权重（见 api_config / 环境变量 BAGEL_REPO）
# ──────────────────────────────────────────────────────────────────────────────


class BAGELAdapter(BaseEditorAdapter):
    """
    ByteDance BAGEL-7B-MoT 图像编辑（官方 InterleaveInferencer）。

    需：
    1. 克隆 https://github.com/ByteDance-Seed/Bagel → ``bagel_repo`` / ``BAGEL_REPO``
    2. 下载 ``ByteDance-Seed/BAGEL-7B-MoT`` 权重（含 ``ema.safetensors``）

    也可通过 ``inference_cmd`` 子进程模板调用自定义脚本。
    """

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._lock = threading.Lock()
        self._cfg = dict(profile.api_config or {})

    def _check_availability(self) -> bool:
        from .bagel_bootstrap import is_bagel_available

        return is_bagel_available(self._cfg)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        prompt = self._extract_prompt(action)
        cmd_template = self._cfg.get("inference_cmd")
        if isinstance(cmd_template, (list, tuple)) and cmd_template:
            return self._edit_via_cmd(image, prompt, list(cmd_template))
        return self._edit_via_inferencer(image, prompt, action)

    def _edit_via_inferencer(
        self, image: Image.Image, prompt: str, action: Dict[str, Any]
    ) -> Image.Image:
        from .bagel_bootstrap import (
            default_edit_hyperparameters,
            load_inferencer,
            try_prepare_local_bagel,
        )

        with self._lock:
            try_prepare_local_bagel(self._cfg)
            inferencer = load_inferencer(self._cfg)
            hyper = default_edit_hyperparameters(self._cfg)
            if action.get("think") is not None:
                hyper["think"] = bool(action.get("think"))
            for key in (
                "cfg_text_scale",
                "cfg_img_scale",
                "timestep_shift",
                "num_timesteps",
                "cfg_renorm_min",
                "cfg_renorm_type",
            ):
                if action.get(key) is not None:
                    hyper[key] = action[key]
            seed = action.get("seed")
            if seed is not None:
                import random

                import torch

                random.seed(int(seed))
                torch.manual_seed(int(seed))

            result = inferencer(image=image.convert("RGB"), text=prompt, **hyper)
            out = result.get("image") if isinstance(result, dict) else None
            if isinstance(out, Image.Image):
                return out.convert("RGB")
            raise RuntimeError(
                "[BAGEL] InterleaveInferencer 未返回图像（请检查显存与 prompt）"
            )

    def _edit_via_cmd(self, image: Image.Image, prompt: str, cmd: list) -> Image.Image:
        import subprocess
        import sys
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fin:
            in_path = fin.name
            image.convert("RGB").save(in_path)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fout:
            out_path = fout.name
        try:
            expanded = []
            from .bagel_bootstrap import resolve_bagel_model_path

            model_path = resolve_bagel_model_path(self._cfg)
            for tok in cmd:
                s = str(tok).format(
                    python=sys.executable,
                    model_dir=str(model_path),
                    model_path=str(model_path),
                    image_in=in_path,
                    image_out=out_path,
                    prompt=prompt,
                )
                expanded.append(s)
            subprocess.check_call(
                expanded,
                timeout=int(self._cfg.get("timeout", 3600)),
            )
            with Image.open(out_path) as image:
                return image.convert("RGB")
        except Exception as e:
            logger.error(f"[BAGEL] inference_cmd 失败: {e}")
            raise RuntimeError(f"[BAGEL] inference_cmd 失败: {e}") from e
        finally:
            for p in (in_path, out_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass


# ──────────────────────────────────────────────────────────────────────────────
# Segmentation 顶层工具 — 复用 layered_editor 中的 CLIPSeg / GroundedSAM
# ──────────────────────────────────────────────────────────────────────────────


class SegmentationToolAdapter(BaseEditorAdapter):
    """
    文本提示生成软/硬掩码，写入 ``action["mask"]`` 与 ``action["metadata"]``，
    并返回半透明叠加预览图（便于路由与人工检查）。
    """

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        self._lock = threading.Lock()
        self._backend = None
        self._backend_kind = str(
            profile.api_config.get("segmentation_backend", "clipseg")
        ).lower()

    def _check_availability(self) -> bool:
        try:
            import transformers  # noqa
            import torch  # noqa
            return True
        except Exception:
            return False

    def _lazy_backend(self):
        if self._backend is not None:
            return
        from .layered_editor import CLIPSegBackend, GroundedSAMBackend

        cfg = self.profile.api_config
        if self._backend_kind == "grounded_sam":
            self._backend = GroundedSAMBackend(
                dino_model_id=cfg.get("dino_model_id"),
                sam2_model_id=cfg.get("sam2_model_id"),
                device=cfg.get("device"),
                box_threshold=float(cfg.get("box_threshold", 0.30)),
                text_threshold=float(cfg.get("text_threshold", 0.25)),
            )
        else:
            self._backend = CLIPSegBackend(
                model_id=cfg.get("model_id", "CIDAS/clipseg-rd64-refined"),
                device=cfg.get("device"),
            )

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        with self._lock:
            self._lazy_backend()
            import numpy as np

            text = (
                action.get("mask_prompt")
                or action.get("segment_prompt")
                or self._extract_prompt(action)
            )
            mask_arr = self._backend.generate(image.convert("RGB"), text)
            if mask_arr is None:
                return image.copy()
            mask_u8 = (np.clip(mask_arr, 0.0, 1.0) * 255).astype(np.uint8)
            mask_pil = Image.fromarray(mask_u8, mode="L")
            if mask_pil.size != image.size:
                mask_pil = mask_pil.resize(image.size, Image.Resampling.BILINEAR)
            action.setdefault("metadata", {})
            action["metadata"]["segmentation_mask"] = mask_pil
            action["metadata"]["segmentation_prompt"] = text
            action["mask"] = mask_pil
            rgb = image.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            m = np.asarray(mask_pil, dtype=np.float32) / 255.0
            m3 = np.stack([m, m, m], axis=-1)
            red = np.zeros_like(arr)
            red[..., 0] = 255.0
            out = arr * (1.0 - 0.35 * m3) + red * (0.35 * m3)
            return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
