"""
Model Hub — on-demand discovery, confirmation, and safe download of curated local models.

Usage:
    hub = ModelHub()
    model_path = hub.ensure_available("flux_kontext")
    hub.is_available("flux2_klein_4b")

CLI entrypoints:
    python -m photoagent.sub_agents.model_hub list
    python -m photoagent.sub_agents.model_hub install <model_key>
    python -m photoagent.sub_agents.model_hub discover [hf_repo_id]
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)
_MANAGED_MARKER = ".photoagent_model_hub_managed"
_INSTALL_LOCK = threading.Lock()

# .photoagent_card.yaml — PhotoAgent 专用模型卡（与 ``hf_id`` 同目录）：
#
#   name: <display_name>
#   task: <face_restore|upscale|edit|...>
#   op_strengths: [...]
#   image_types: [...]
#   pip: [...]
#   import_check: [...]
#   size: "~1.4 GB"

CARD_FILENAME = ".photoagent_card.yaml"


# ---------------------------------------------------------------------------
# 精选模型库
# ---------------------------------------------------------------------------
CURATED_MODELS: Dict[str, dict] = {
    "controlnet_canny": {
        "name": "ControlNet Canny",
        "hf_id": "lllyasviel/sd-controlnet-canny",
        "task": "structure_preserve",
        "description": "保持图像结构约束的风格迁移，适合需要保留构图的场景",
        "size": "~1.4 GB",
        "pip": ["controlnet_aux"],
        "import_check": ["controlnet_aux"],
        "op_strengths": ["style_transfer", "global_style", "structure_preserve"],
    },
    # ── 多模态编辑器（可选，按需下载）────────────────────────────────────────
    "flux_kontext": {
        "name": "FLUX.1-Kontext-dev",
        "hf_id": "black-forest-labs/FLUX.1-Kontext-dev",
        "task": "edit",
        "description": "FLUX 图像编辑（上下文条件），多操作通用（受限仓库，需同意条款）",
        "size": "~58 GB (full snapshot)",
        "pip": ["diffusers", "transformers", "accelerate"],
        "import_check": ["diffusers"],
        "op_strengths": [
            "global_edit", "style_transfer", "semantic_edit",
            "complex_instruction", "identity_consistency",
        ],
    },
    "flux_fill": {
        "name": "FLUX.1-Fill-dev",
        "hf_id": "black-forest-labs/FLUX.1-Fill-dev",
        "task": "inpaint",
        "description": "FLUX inpainting（mask-based 局部填充）",
        "size": "~24 GB",
        "pip": ["diffusers", "transformers", "accelerate"],
        "import_check": ["diffusers"],
        "op_strengths": ["object_remove", "object_add", "local_retouch"],
    },
    "flux_schnell": {
        "name": "FLUX.1-schnell",
        "hf_id": "black-forest-labs/FLUX.1-schnell",
        "task": "fast_edit",
        "description": "FLUX 4 步快速生成/编辑",
        "size": "~24 GB",
        "pip": ["diffusers", "transformers", "accelerate"],
        "import_check": ["diffusers"],
        "op_strengths": ["global_edit", "free_form_edit"],
    },
    "flux2_klein_4b": {
        "name": "FLUX.2 [klein] 4B",
        "hf_id": "black-forest-labs/FLUX.2-klein-4B",
        "ms_id": "black-forest-labs/FLUX.2-klein-4B",
        "task": "edit",
        "description": "FLUX.2 Klein 4B：文生图 + 图生图编辑，Apache 2.0，约 13GB 显存",
        "size": "~13 GB",
        "pip": ["diffusers>=0.38.0", "transformers", "accelerate", "modelscope"],
        "import_check": ["diffusers"],
        "op_strengths": [
            "global_edit", "style_transfer", "semantic_edit",
            "complex_instruction", "identity_consistency", "free_form_edit",
        ],
    },
    "zimage_turbo": {
        "name": "Z-Image-Turbo",
        "hf_id": "Tongyi-MAI/Z-Image-Turbo",
        "ms_id": "Tongyi-MAI/Z-Image-Turbo",
        "task": "edit",
        "description": "Tongyi-MAI Z-Image-Turbo：6B 单流 DiT，亚秒级图生图编辑，约 8GB 显存",
        "size": "~12 GB",
        "pip": ["diffusers>=0.36.0", "transformers", "accelerate"],
        "import_check": ["diffusers"],
        "op_strengths": [
            "global_edit", "style_transfer", "semantic_edit",
            "complex_instruction", "free_form_edit",
        ],
    },
    "zimage_base": {
        "name": "Z-Image",
        "hf_id": "Tongyi-MAI/Z-Image",
        "ms_id": "Tongyi-MAI/Z-Image",
        "task": "edit",
        "description": "Tongyi-MAI Z-Image 基础模型：高质量图生图编辑",
        "size": "~12 GB",
        "pip": ["diffusers>=0.36.0", "transformers", "accelerate"],
        "import_check": ["diffusers"],
        "op_strengths": [
            "global_edit", "style_transfer", "semantic_edit", "complex_instruction",
        ],
    },
    "zimage_inpaint": {
        "name": "Z-Image-Turbo (Inpaint)",
        "hf_id": "Tongyi-MAI/Z-Image-Turbo",
        "ms_id": "Tongyi-MAI/Z-Image-Turbo",
        "task": "inpaint",
        "description": "Z-Image-Turbo + ZImageInpaintPipeline："
                       "蒙版局部填充/替换（与 turbo 共用权重）",
        "size": "~12 GB",
        "pip": ["diffusers>=0.36.0", "transformers", "accelerate"],
        "import_check": ["diffusers"],
        "op_strengths": [
            "local_retouch", "object_replace", "background_replace",
            "object_remove", "semantic_edit", "local_edit",
        ],
    },
    "grounding_dino_base": {
        "name": "Grounding DINO Base",
        "hf_id": "IDEA-Research/grounding-dino-base",
        "task": "segmentation",
        "description": "Layered grounded_sam：文本→检测框（与 SAM2 联用）",
        "size": "~680 MB",
        "pip": ["transformers", "torch"],
        "import_check": ["transformers"],
        "op_strengths": ["local_retouch", "object_replace", "face_enhance"],
    },
    "sam2_hiera_small": {
        "name": "SAM2 Hiera Small",
        "hf_id": "facebook/sam2-hiera-small",
        "task": "segmentation",
        "description": "Layered grounded_sam：检测框→精确实例掩码",
        "size": "~180 MB",
        "pip": ["transformers", "torch"],
        "import_check": ["transformers"],
        "op_strengths": ["local_retouch", "object_replace", "face_enhance"],
    },
    "clipseg_rd64": {
        "name": "CLIPSeg RD64 Refined",
        "hf_id": "CIDAS/clipseg-rd64-refined",
        "task": "segmentation",
        "description": "Layered clipseg 后端：零样本文字→软掩码",
        "size": "~350 MB",
        "pip": ["transformers", "torch"],
        "import_check": ["transformers"],
        "op_strengths": ["sky_replace", "background_replace", "local_retouch"],
    },
    "qwen_image_edit": {
        "name": "Qwen-Image-Edit-2509",
        "hf_id": "Qwen/Qwen-Image-Edit-2509",
        "task": "edit",
        "description": "Qwen 图像编辑（diffusers QwenImageEditPlusPipeline）",
        "size": "~40 GB",
        "pip": ["diffusers", "transformers"],
        "import_check": ["diffusers"],
        "op_strengths": ["semantic_edit", "text_edit", "local_retouch"],
    },
    "qwen_image_edit_2511": {
        "name": "Qwen-Image-Edit-2511",
        "hf_id": "Qwen/Qwen-Image-Edit-2511",
        "task": "edit",
        "description": "Qwen 图像编辑 2511（一致性/几何推理增强，同 Plus pipeline）",
        "size": "~40 GB",
        "pip": ["diffusers", "transformers"],
        "import_check": ["diffusers"],
        "op_strengths": ["semantic_edit", "text_edit", "local_retouch", "complex_instruction"],
    },
    "longcat_image_edit": {
        "name": "LongCat-Image-Edit",
        "hf_id": "meituan-longcat/LongCat-Image-Edit",
        "task": "edit",
        "description": "美团 LongCat 图像编辑（diffusers LongCatImageEditPipeline）",
        "size": "~15 GB",
        "pip": ["diffusers>=0.38", "transformers"],
        "import_check": ["diffusers"],
        "op_strengths": [
            "semantic_edit",
            "local_retouch",
            "text_edit",
            "complex_instruction",
        ],
    },
    "step1x_edit": {
        "name": "Step1X-Edit v1.1",
        "hf_id": "stepfun-ai/Step1X-Edit-v1p1-diffusers",
        "task": "edit",
        "description": "Step1X-Edit 本地 diffusers（需 Step1XEditPipeline）",
        "size": "~42 GB (full snapshot)",
        "pip": ["diffusers", "transformers"],
        "import_check": ["diffusers"],
        "op_strengths": [
            "semantic_edit",
            "complex_instruction",
            "local_retouch",
            "text_edit",
        ],
    },
    "bagel_7b": {
        "name": "BAGEL-7B-MoT",
        "hf_id": "ByteDance-Seed/BAGEL-7B-MoT",
        "task": "multimodal_edit",
        "description": "BAGEL 多模态编辑（需官方仓库 + InterleaveInferencer）",
        "size": "~14 GB",
        "pip": [],
        "import_check": [],
        "op_strengths": ["multiview", "free_form_edit", "semantic_edit"],
    },
}

# API-only 闭源模型目录（不参与 ``install``，用于文档/配置指引）。
# 这些模型通常通过 ``model_type: openai_image`` 或 ``model_type: flux_api`` 接入。
API_ONLY_MODELS: Dict[str, dict] = {
    "flux2_flex_bfl": {
        "name": "FLUX.2-FLEX (BFL API)",
        "provider": "black-forest-labs",
        "recommended_model_type": "flux_api",
        "api_key_env": "BFL_API_KEY",
    },
    "flux2_pro_bfl": {
        "name": "FLUX.2-PRO (BFL API)",
        "provider": "black-forest-labs",
        "recommended_model_type": "flux_api",
        "api_key_env": "BFL_API_KEY",
    },
    "flux2_openai_compat": {
        "name": "FLUX.2 (OpenAI-Compatible Gateway)",
        "provider": "openai-compatible",
        "recommended_model_type": "openai_image",
        "api_key_env": "FLUX2_COMPAT_API_KEY",
    },
    "flux2_klein_4b_bfl": {
        "name": "FLUX.2 [klein] 4B (BFL API)",
        "provider": "black-forest-labs",
        "recommended_model_type": "flux_api",
        "api_key_env": "BFL_API_KEY",
        "model": "flux-2-klein-4b",
        "base_url": "https://api.bfl.ai",
    },
    "nano_banana": {
        "name": "Nano Banana (gemini-3.1-flash-image)",
        "provider": "google",
        "recommended_model_type": "nano_banana",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-3.1-flash-image",
    },
    "nano_banana_2": {
        "name": "Nano Banana 2 (gemini-3.1-flash-image)",
        "provider": "google",
        "recommended_model_type": "nano_banana",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-3.1-flash-image",
    },
    "nano_banana_pro": {
        "name": "Nano Banana Pro (gemini-3-pro-image)",
        "provider": "google",
        "recommended_model_type": "nano_banana",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-3-pro-image",
    },
    "gpt_image1": {
        "name": "OpenAI GPT-Image (gpt-image-2.6-flare)",
        "provider": "openai",
        "recommended_model_type": "openai_image",
        "api_key_env": "OPENAI_API_KEY",
        "model": "gpt-image-2.6-flare",
    },
    "gpt_image2": {
        "name": "OpenAI GPT-Image Precision (gpt-image-2.6-sunburst)",
        "provider": "openai",
        "recommended_model_type": "openai_image",
        "api_key_env": "OPENAI_API_KEY",
        "model": "gpt-image-2.6-sunburst",
    },
}


class ModelNotAvailableError(RuntimeError):
    """模型不可用且用户拒绝下载或非交互模式下被调用。"""


class ModelHub:
    """
    专业模型的发现、确认和下载管理器。

    所有下载的模型缓存在 cache_dir 下，避免重复下载。
    """

    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir is None:
            cache_dir = os.environ.get("PHOTOAGENT_MODELS_CACHE")
            if not cache_dir:
                base = os.environ.get("PHOTOAGENT_CACHE", "~/.cache/photoagent")
                cache_dir = os.path.join(base, "models")
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def ensure_available(
        self, model_key: str, interactive: bool = True, hub: str = "auto"
    ) -> Path:
        """
        确保模型可用，返回本地模型路径。

        - 若已下载 → 直接返回路径
        - 若未下载 + interactive → 显示信息并询问用户
        - 若未下载 + non-interactive → 抛出 ModelNotAvailableError
        """
        info = self._get_info(model_key)
        local_path = self._safe_model_path(model_key)

        if self._is_downloaded(local_path):
            logger.debug(f"[ModelHub] {info['name']} 已缓存: {local_path}")
            return local_path

        if not interactive:
            raise ModelNotAvailableError(
                f"模型 {info['name']} 未下载，非交互模式无法自动下载。"
            )

        if not self._prompt_download(info, hub=hub):
            raise ModelNotAvailableError(
                f"用户取消了 {info['name']} 的下载。"
            )

        return self._download_staged(model_key, info, local_path, hub=hub)

    def is_available(self, model_key: str) -> bool:
        """检查模型是否已下载到本地（不触发下载）。"""
        if model_key not in CURATED_MODELS:
            return False
        local_path = self.cache_dir / model_key
        return self._is_downloaded(local_path)

    def list_models(self) -> Dict[str, dict]:
        """返回所有精选模型的信息，并标注是否已下载。"""
        result = {}
        for key, info in CURATED_MODELS.items():
            result[key] = {
                **info,
                "downloaded": self.is_available(key),
                "local_path": str(self.cache_dir / key),
            }
        return result

    def get_local_path(self, model_key: str) -> Optional[Path]:
        """返回已下载模型的本地路径，若未下载返回 None。"""
        if not self.is_available(model_key):
            return None
        return self.cache_dir / model_key

    # ------------------------------------------------------------------
    # 安装 / 远端发现
    # ------------------------------------------------------------------

    def _safe_model_path(self, model_key: str) -> Path:
        """Validate *model_key* and confine the cache destination without following symlinks."""
        self._get_info(model_key)
        if not model_key or model_key in (".", "..") or "/" in model_key or "\\" in model_key:
            raise ValueError(f"Unsafe model_key: {model_key!r}")
        root = self.cache_dir.resolve()
        candidate = root / model_key
        if candidate.is_symlink():
            raise ValueError(f"Refusing symlink cache destination: {candidate}")
        if candidate.parent != root:
            raise ValueError(f"Unsafe model_key path outside cache_dir: {model_key!r}")
        return candidate

    @staticmethod
    def _assert_replaceable_destination(local_path: Path) -> None:
        if local_path.is_symlink():
            raise RuntimeError(f"Refusing to replace symlink destination: {local_path}")
        if not local_path.exists():
            return
        if not local_path.is_dir():
            raise RuntimeError(f"Refusing to replace non-directory destination: {local_path}")
        marker = local_path / _MANAGED_MARKER
        has_valid_marker = (
            not marker.is_symlink() and marker.is_file()
        )
        if any(local_path.iterdir()) and not has_valid_marker:
            raise RuntimeError(
                f"Refusing to replace unmanaged non-empty directory without {_MANAGED_MARKER}: "
                f"{local_path}"
            )

    def install(
        self,
        model_key: str,
        *,
        interactive: bool = False,
        force: bool = False,
        hub: str = "auto",
    ) -> Path:
        """Install a validated curated model into ``cache_dir`` without destructive pre-deletes."""
        info = self._get_info(model_key)
        local_path = self._safe_model_path(model_key)
        if not force and self._is_downloaded(local_path):
            logger.debug(f"[ModelHub] {info['name']} 已缓存: {local_path}")
            return local_path
        self._assert_replaceable_destination(local_path)
        if interactive and not self._prompt_download(info, hub=hub):
            raise ModelNotAvailableError(f"用户取消了 {info['name']} 的下载。")
        return self._download_staged(model_key, info, local_path, hub=hub)

    def discover_remote(
        self, repo_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        从 HuggingFace 拉取候选仓库的 ``.photoagent_card.yaml``，注入 ``CURATED_MODELS``。

        若 ``repo_id`` 为空，则枚举 ``CURATED_MODELS`` 中的 ``hf_id`` 检查每个仓库
        是否带有更新过的模型卡。
        """
        from huggingface_hub import hf_hub_download

        targets: List[str]
        if repo_id:
            targets = [repo_id]
        else:
            targets = [v["hf_id"] for v in CURATED_MODELS.values() if v.get("hf_id")]

        new_or_updated: Dict[str, Dict[str, Any]] = {}
        for rid in targets:
            try:
                fp = hf_hub_download(
                    repo_id=rid, filename=CARD_FILENAME, repo_type="model"
                )
            except Exception:
                continue
            card = self._read_card(Path(fp))
            if not card:
                continue
            key = card.get("key") or rid.split("/")[-1].lower().replace("-", "_")
            CURATED_MODELS[key] = {
                "name": card.get("name", key),
                "hf_id": rid,
                "task": card.get("task", "edit"),
                "description": card.get("description", ""),
                "size": card.get("size", "?"),
                "pip": card.get("pip", []),
                "import_check": card.get("import_check", []),
                "op_strengths": card.get("op_strengths", []),
            }
            new_or_updated[key] = CURATED_MODELS[key]
            logger.info(f"[ModelHub] discover: 注册 {key} ← {rid}")
        return new_or_updated

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _get_info(self, model_key: str) -> dict:
        if model_key not in CURATED_MODELS:
            raise ValueError(
                f"未知模型 key: {model_key}。"
                f"可用: {list(CURATED_MODELS.keys())}"
            )
        return CURATED_MODELS[model_key]

    def _is_downloaded(self, local_path: Path) -> bool:
        """目录存在且非空视为已下载。"""
        return local_path.exists() and any(local_path.iterdir())

    def _prompt_download(self, info: dict, hub: str = "auto") -> bool:
        """显示模型信息，询问用户是否下载。返回 True 表示同意。"""
        from .model_download import pick_hub

        chosen = pick_hub(hub)
        source = info.get("ms_id") or info["hf_id"]
        if chosen == "modelscope":
            source_label = f"ModelScope: {source}"
        else:
            source_label = f"https://huggingface.co/{info['hf_id']}"
        print("\n" + "=" * 56)
        print(f"  需要下载专业模型: {info['name']}")
        print(f"  来源:  {source_label}")
        print(f"  Hub:   {chosen}")
        print(f"  大小:  {info['size']}")
        print(f"  功能:  {info['description']}")
        if info.get("pip"):
            print(f"  依赖:  pip install {' '.join(info['pip'])}")
        print("=" * 56)
        try:
            ans = input("  是否下载？[Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        return ans != "n"

    def _download_staged(
        self, model_key: str, info: dict, local_path: Path, hub: str = "auto"
    ) -> Path:
        """Stage download in a sibling temp dir; replace *local_path* atomically on success."""
        import shutil
        import tempfile

        root = self.cache_dir.resolve()
        staging = Path(tempfile.mkdtemp(prefix=f".{model_key}.staging.", dir=str(root)))
        backup: Optional[Path] = None
        try:
            self._download(model_key, info, staging, hub=hub)
            (staging / _MANAGED_MARKER).write_text(
                f"managed by photoagent model_hub ({model_key})\n", encoding="utf-8"
            )
            with _INSTALL_LOCK:
                self._assert_replaceable_destination(local_path)
                if local_path.exists():
                    backup = root / f".{model_key}.backup.{os.getpid()}.{id(staging)}"
                    local_path.rename(backup)
                try:
                    staging.rename(local_path)
                except Exception:
                    if backup is not None and backup.exists() and not local_path.exists():
                        backup.rename(local_path)
                    raise
            if backup is not None and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            return local_path
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def _download(
        self, model_key: str, info: dict, local_path: Path, hub: str = "auto"
    ) -> Path:
        """安装 pip 依赖并下载模型到本地。"""
        from .model_download import download_model_to_dir, pick_hub

        if info.get("pip"):
            print(f"\n  [ModelHub] 安装依赖: {info['pip']} ...")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet"]
                    + info["pip"]
                )
                print("  [ModelHub] 依赖安装完成。")
            except subprocess.CalledProcessError as e:
                logger.warning(f"[ModelHub] pip 安装失败: {e}，尝试继续...")

        chosen = pick_hub(hub)
        repo = info.get("ms_id") or info["hf_id"]
        print(f"\n  [ModelHub] 下载 {info['name']} ({info['size']}) via {chosen} ...")
        print(f"  模型: {repo}")
        try:
            download_model_to_dir(
                info["hf_id"],
                local_path,
                hub=chosen,
                ms_id=info.get("ms_id"),
            )
            print(f"  [ModelHub] ✓ 下载完成: {local_path}")
            logger.info(f"[ModelHub] {info['name']} 下载到: {local_path}")
            return local_path
        except Exception as e:
            if local_path.exists():
                import shutil

                shutil.rmtree(local_path, ignore_errors=True)
            raise RuntimeError(
                f"[ModelHub] {info['name']} 下载失败: {e}"
            ) from e

    @staticmethod
    def _read_card(path: Path) -> Optional[Dict[str, Any]]:
        try:
            import yaml
        except ImportError:
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @staticmethod
    def _write_card(local_dir: Path, card: Dict[str, Any]) -> None:
        try:
            import yaml
        except ImportError as e:
            raise RuntimeError("写入 .photoagent_card.yaml 需要 PyYAML") from e
        target = local_dir / CARD_FILENAME
        with open(target, "w", encoding="utf-8") as f:
            yaml.safe_dump(card, f, allow_unicode=True, sort_keys=False)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m photoagent.sub_agents.model_hub",
        description="PhotoAgent ModelHub: list / install / discover.",
    )
    p.add_argument("--cache-dir", default="~/.cache/photoagent/models")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List curated models and download status.")

    p_install = sub.add_parser("install", help="Install a curated model.")
    p_install.add_argument("model_key")
    p_install.add_argument("--force", action="store_true")
    p_install.add_argument("--interactive", action="store_true")
    p_install.add_argument(
        "--hub",
        default="auto",
        choices=["auto", "huggingface", "modelscope", "hf", "ms"],
        help="Download source: huggingface or modelscope (魔搭)",
    )

    p_dis = sub.add_parser("discover", help="Discover/refresh remote model cards.")
    p_dis.add_argument("repo_id", nargs="?", default=None)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _build_cli().parse_args(argv)
    hub = ModelHub(cache_dir=args.cache_dir)

    if args.cmd == "list":
        for key, info in hub.list_models().items():
            mark = "✓" if info["downloaded"] else "·"
            print(f"  {mark} {key:18s} {info['name']:30s} {info['size']}")
        if API_ONLY_MODELS:
            print("\n  API-only models (no local install):")
            for key, info in API_ONLY_MODELS.items():
                print(
                    f"  · {key:18s} {info.get('name', key):40s}"
                    f" via {info.get('recommended_model_type', 'openai_image')}"
                )
        return 0

    if args.cmd == "install":
        path = hub.install(
            args.model_key,
            interactive=args.interactive,
            force=args.force,
            hub=args.hub,
        )
        print(f"installed: {path}")
        return 0

    if args.cmd == "discover":
        found = hub.discover_remote(args.repo_id)
        if not found:
            print("no .photoagent_card.yaml discovered.")
        else:
            for k in found:
                print(f"registered: {k}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
