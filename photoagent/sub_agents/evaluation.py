"""
多模态价值评估器
Multimodal Value Evaluator

使用预训练多模态模型作为"即插即用"的价值评估器：
1. CLIPScore - 图像与指令的相似度
2. 美学评分 - LAION-Aesthetic Predictor
3. ImageReward - 人类偏好评分
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    from transformers import StoppingCriteria, StoppingCriteriaList
except ImportError:
    StoppingCriteria = object  # type: ignore[misc,assignment]
    StoppingCriteriaList = None  # type: ignore[assignment]

from photoagent.config_loader import _is_hf_repo_id
from photoagent.sub_agents.evaluation_brisque import (
    BRISQUE,
    BRISQUE_AVAILABLE,
    score_brisque_compat,
)
from photoagent.sub_agents.evaluation_fusion import (
    blend_weighted_scores,
    build_combined_score_result,
    redistribute_ugc_weight,
    resolve_combined_weights,
    resolve_min_improvement_config,
)
from photoagent.sub_agents.evaluation_fusion import (
    resolve_multimodal_value_evaluator_config as _resolve_multimodal_value_evaluator_config,
)
from photoagent.sub_agents.evaluation_scorers import (
    _ArcFaceSimilarityScorer,
    _DINOStyleConsistencyScorer,
    _InstructionFollowAPIJudge,
    _LocalInstructionFollowScorer,
    _PickScorePreferenceScorer,
    _RealismScorer,
    _ResNetPairCosineScorer,
)


class StopOnAnswer(StoppingCriteria):
    """
    StoppingCriteria that triggers when the last tokens equal the tokenized stop sequence.
    Works at token-id level (robust and fast).
    """
    def __init__(self, tokenizer, stop_str="</answer>"):
        super().__init__()
        # token ids for the stop string (no special tokens)
        self.stop_ids = tokenizer.encode(stop_str, add_special_tokens=False)
        if len(self.stop_ids) == 0:
            raise ValueError(f"stop_str {stop_str!r} tokenized to empty sequence")
        self.stop_len = len(self.stop_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # input_ids: (batch_size, seq_len)
        # We'll check each element in the batch; if any ends with stop_ids, we stop.
        if input_ids is None:
            return False
        # ensure CPU list for comparison (small overhead)
        batch_size, seq_len = input_ids.shape
        if seq_len < self.stop_len:
            return False

        # get the tail tokens for each batch element: shape (batch_size, stop_len)
        tail = input_ids[:, -self.stop_len:].cpu().tolist()
        # stop_ids is Python list
        for t in tail:
            if t == self.stop_ids:
                return True
        return False

logger = logging.getLogger(__name__)


def torch_device_from_config(
    config: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Resolve evaluator device from config (`device: cuda:N` / `cpu` / omitted)."""
    if torch is None:
        return "cpu"
    cfg = config or {}
    raw = cfg.get("device")
    if raw is None or str(raw).strip() == "":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s = str(raw).strip()
    if s.lower().startswith("auto:"):
        try:
            from photoagent.sub_agents.device_planner import plan_devices, resolve_device_value

            resolved = resolve_device_value(s, plan_devices(), default_role="evaluator")
            return torch.device(str(resolved))
        except Exception as e:
            logger.debug("auto device resolve failed for %r: %s", raw, e)
    if s.lower() in ("auto", "cuda"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if s.lower() == "cpu":
        return torch.device("cpu")
    try:
        return torch.device(s)
    except Exception:
        logger.warning("invalid evaluator.device=%r, falling back to cuda/cpu", raw)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 简单的图像resize函数 - 与训练阶段保持一致
def resize_image_simple(image, max_size=512):
    """
    将图像resize到最大尺寸，保持宽高比

    Args:
        image: PIL Image对象
        max_size: 最大尺寸（宽或高的最大值）

    Returns:
        resized_image: 调整大小后的图像
    """
    w, h = image.size
    if max(w, h) <= max_size:
        return image  # 如果图像已经足够小，直接返回

    # 计算缩放比例，保持宽高比
    scale = max_size / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    # 使用LANCZOS重采样方法进行resize
    return image.resize((new_w, new_h), Image.LANCZOS)


class MultimodalValueEvaluator:

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.device = torch_device_from_config(self.config)
        logger.info("🧪 MultimodalValueEvaluator device=%s", self.device)

        from photoagent.sub_agents.execution_common import parse_strict_bool

        # 是否启用各个模型
        self.use_clip = parse_strict_bool(self.config.get("use_clip"), default=False)
        self.use_aesthetic = parse_strict_bool(self.config.get("use_aesthetic"), default=True)
        self.use_perceptual = False
        self.use_imagereward = parse_strict_bool(
            self.config.get("use_imagereward"), default=True
        )
        self.use_brisque = (
            parse_strict_bool(self.config.get("use_brisque"), default=False)
            and BRISQUE_AVAILABLE
        )

        # 各模型权重
        self.clip_weight = self.config.get('clip_weight', 0.3) if self.use_clip else 0.0
        self.aesthetic_weight = (
            self.config.get("aesthetic_weight", 0.3) if self.use_aesthetic else 0.0
        )
        self.perceptual_weight = 0.0
        self.imagereward_weight = (
            self.config.get("imagereward_weight", 0.2) if self.use_imagereward else 0.0
        )
        self.brisque_weight = self.config.get('brisque_weight', 0.2) if self.use_brisque else 0.0

        # 初始化模型
        if self.use_clip:
            self._init_clip_model()
        if self.use_aesthetic:
            self._init_aesthetic_model()
        if self.use_imagereward:
            self._init_imagereward_model()
        if self.use_brisque:
            self._init_brisque_model()

        # 缓存指令特征
        self.current_instruction = None
        self.instruction_features = None

        logger.info("🎯 多模态价值评估器初始化完成")

    def _init_clip_model(self):
        """初始化CLIP模型"""
        if torch is None:
            raise ImportError(
                "evaluator.use_clip requires PyTorch. Install local dependencies with: "
                "pip install -e '.[local]'"
            )

        try:
            import clip
        except ImportError as e:
            raise ImportError(
                "evaluator.use_clip needs OpenAI CLIP: "
                "pip install 'clip @ git+https://github.com/openai/CLIP.git' "
                "(or pip install -e '.[local]')"
            ) from e
        self._clip = clip
        self.clip_model, self.clip_processor = clip.load("ViT-B/32", device=self.device)
        logger.info("Loaded CLIP ViT-B/32")

    def _init_aesthetic_model(self):
        """初始化LAION美学评分模型"""
        if str(self.config.get("aesthetic_backend", "laion")).lower() == "vlm":
            from photoagent.sub_agents.evaluation_scorers import _VLMAestheticScorer

            self._vlm_aesthetic = _VLMAestheticScorer(self.config.get("aesthetic_vlm") or {})
            logger.info("Aesthetic score from VLM %s", self._vlm_aesthetic.client.describe())
            return
        if torch is None:
            raise ImportError(
                "Local LAION aesthetic scoring requires PyTorch. Install with: "
                "pip install -e '.[local]'"
            )
        try:
            from imscore.aesthetic.model import LAIONAestheticScorer
        except ImportError as e:
            raise ImportError("evaluator.use_aesthetic needs `pip install imscore`") from e
        self.aesthetic_model = LAIONAestheticScorer.from_pretrained("RE-N-Y/laion-aesthetic")
        self.aesthetic_model = self.aesthetic_model.to(self.device).eval()
        logger.info("✅ 加载LAION Aesthetic模型")


    def _init_imagereward_model(self):
        """初始化ImageReward模型"""
        if torch is None:
            raise ImportError(
                "evaluator.use_imagereward requires PyTorch. Install with: "
                "pip install -e '.[local]'"
            )
        try:
            from imscore.imreward.model import ImageReward
        except ImportError as e:
            raise ImportError("evaluator.use_imagereward needs `pip install imscore`") from e
        self.imagereward_model = ImageReward.from_pretrained("RE-N-Y/ImageReward")
        self.imagereward_model = self.imagereward_model.to(self.device).eval()
        logger.info("✅ 加载ImageReward模型")

    def _init_brisque_model(self):
        """初始化 BRISQUE 无参考图像质量评估器（依赖 pip install brisque）"""
        if not BRISQUE_AVAILABLE:
            raise RuntimeError("BRISQUE 未安装或导入失败，请 pip install brisque")
        self.brisque_model = BRISQUE()
        logger.info("✅ 加载 BRISQUE 模型")

    def set_reference(self, instruction: str = None):
        """
        设置参考指令，用于计算CLIP相似度

        Args:
            instruction: 编辑指令，用于计算CLIP相似度
        """
        # 缓存指令特征 - 如果没有指令，使用默认指令
        if instruction:
            self.current_instruction = instruction
        else:
            self.current_instruction = "This picture is beautiful with vivid color."
            logger.debug("使用默认CLIP指令: 'this is a beautiful picture'")

        if (
            self.use_clip
            and getattr(self, "_clip", None) is not None
            and getattr(self, "clip_model", None) is not None
        ):
            self.instruction_features = self._encode_text(self.current_instruction)
        else:
            self.instruction_features = None
        logger.info(f"📝 设置参考指令: {self.current_instruction}")



    def score(self, image: Image.Image) -> Union[float, Dict[str, float]]:
        """
        综合评估图像价值
        """
        start_time = time.time()

        # 详细时间统计
        timing = {
            'clip': 0.0,
            'aesthetic': 0.0,
            'imagereward': 0.0,
            'total': 0.0
        }

        clip_start = time.time()
        clip_score = self._calculate_clip_score(image) if self.use_clip else 0.0
        timing['clip'] = time.time() - clip_start

        aesthetic_start = time.time()
        aesthetic_score = self._calculate_aesthetic_score(image) if self.use_aesthetic else 0.0
        timing['aesthetic'] = time.time() - aesthetic_start

        imagereward_start = time.time()
        imagereward_score = (
            self._calculate_imagereward_score(image) if self.use_imagereward else 0.0
        )
        timing['imagereward'] = time.time() - imagereward_start

        brisque_start = time.time()
        brisque_score = self._calculate_brisque_score(image) if self.use_brisque else None
        timing['brisque'] = time.time() - brisque_start

        eff_brisque_w = self.brisque_weight if brisque_score is not None else 0.0
        brisque_higher_better = (1.0 - float(brisque_score)) if brisque_score is not None else 0.0
        total_score = (
            self.clip_weight * clip_score +
            self.aesthetic_weight * aesthetic_score +
            self.imagereward_weight * imagereward_score +
            eff_brisque_w * brisque_higher_better
        )
        sum_w = (
            self.clip_weight + self.aesthetic_weight
            + self.imagereward_weight + eff_brisque_w
        )
        overall_score = float(total_score / sum_w) if sum_w > 0 else 0.0

        timing['total'] = time.time() - start_time
        self.last_eval_timing = timing

        logger.info(f"⏱️ 多模态评估耗时: {timing['total']:.2f}秒")
        brisque_str = f"{brisque_score:.3f}" if brisque_score is not None else "N/A"
        logger.debug(
            f"评分详情 - CLIP:{clip_score:.3f}, 美学:{aesthetic_score:.3f}, "
            f"ImageReward:{imagereward_score:.3f}, BRISQUE:{brisque_str}, 总分:"
            f"{overall_score:.3f}"
        )

        return {
            'clip_score': clip_score,
            'aesthetic_score': aesthetic_score,
            'imagereward_score': imagereward_score,
            'brisque_score': brisque_score,
            'overall_score': overall_score,
            'clip_weight': self.clip_weight,
            'aesthetic_weight': self.aesthetic_weight,
            'imagereward_weight': self.imagereward_weight,
            'evaluation_time': timing['total'],
            'clip_time': timing['clip'],
            'aesthetic_time': timing['aesthetic'],
            'imagereward_time': timing['imagereward']
        }


    def get_last_timing(self) -> Dict[str, float]:
        """获取最后一次评估的详细时间统计"""
        return getattr(self, 'last_eval_timing', {})

    def _calculate_clip_score(self, image: Image.Image) -> float:
        """
        计算CLIPScore: V_clip(I_t, instr) = cos(φ_img(I_t), φ_text(instr))
        """
        # 使用当前指令或缓存的指令
        text_features = self.instruction_features
        # 如果没有文本特征，使用默认指令
        if text_features is None:
            default_instruction = "this is a beautiful picture"
            text_features = self._encode_text(default_instruction)
            logger.debug(f"使用默认CLIP指令: '{default_instruction}'")

        # 编码图像
        image_features = self._encode_image(image)

        # 计算余弦相似度
        similarity = F.cosine_similarity(image_features, text_features, dim=-1)

        # 返回相似度分数，确保在[0,1]范围内
        return float((similarity + 1) / 2)  # 从[-1,1]映射到[0,1]

    def _imscore_pixels(self, image: Image.Image):
        # Both imscore models resize, center-crop and normalize in score().
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _calculate_aesthetic_score(self, image: Image.Image) -> float:
        """
        使用LAION Aesthetic Predictor计算美学评分
        """
        if getattr(self, "_vlm_aesthetic", None) is not None:
            return self._vlm_aesthetic.compute(image)
        with torch.no_grad():
            aesthetic_score = self.aesthetic_model.score(self._imscore_pixels(image))
            # LAION模型通常输出0-10的分数，需要归一化到0-1
            aesthetic_score = float(aesthetic_score.squeeze()) / 10.0

        return np.clip(aesthetic_score, 0, 1)


    def _calculate_imagereward_score(self, image: Image.Image) -> float:
        """
        使用ImageReward计算人类偏好评分
        """
        img_tensor = self._imscore_pixels(image)

        # 使用当前指令或默认指令作为prompts
        prompt = (
            self.current_instruction
            if self.current_instruction
            else "This picture is beautiful with vivid color."
        )

        # 获取ImageReward评分
        with torch.no_grad():
            scores = self.imagereward_model.score(img_tensor, [prompt])
            # ImageReward输出偏好分值，需要归一化到[0,1]范围
            # 假设原始分值范围大约在[-10,10]之间，使用sigmoid映射到[0,1]
            imagereward_score = float(scores.squeeze())
            imagereward_score = 1 / (1 + math.exp(-imagereward_score * 0.5))  # sigmoid缩放

        return np.clip(imagereward_score, 0, 1)

    def _calculate_brisque_score(self, image: Image.Image) -> Optional[float]:
        """
        使用BRISQUE计算图像质量分数
        BRISQUE值越小越好，范围通常在0-100之间
        这里归一化到[0,1]范围，值越小表示质量越好；失败时返回 None 以排除该项权重。
        """
        if not self.use_brisque:
            return None

        try:
            # BRISQUE需要numpy数组格式
            img_array = np.array(image.convert('RGB'))
            # 计算BRISQUE分数（值越小越好）
            brisque_value = score_brisque_compat(self.brisque_model, img_array)
            if not math.isfinite(float(brisque_value)):
                return None
            normalized = min(max(float(brisque_value) / 100.0, 0.0), 1.0)
            return float(normalized)
        except Exception as e:
            logger.warning(f"BRISQUE计算失败，将跳过该项权重: {e}")
            return None

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        """编码图像为特征向量"""
        # 使用OpenAI CLIP的预处理和编码
        image_tensor = self.clip_processor(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.encode_image(image_tensor)
        return F.normalize(image_features, dim=-1)

    def _encode_text(self, text: str) -> torch.Tensor:
        """编码文本为特征向量"""
        # ViT-B/32 上下文长度为 77；长风格指令须截断，否则会告警且可能索引越界
        text_tokens = self._clip.tokenize([text], truncate=True).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
        return F.normalize(text_features, dim=-1)



_LOCAL_UGC_MODEL_SINGLETON: Dict[tuple, tuple] = {}
_LOCAL_UGC_LOAD_LOCK = threading.Lock()


class LocalUGCEvaluator:
    """
    本地UGC质量评估器：使用训练好的Qwen2_5_VL模型进行本地图像质量评估。

    配置项:
    - model_path: 训练好的模型路径
    - question: 自定义评估问题，默认使用标准问题
    - max_size: 图像预处理最大尺寸，默认512
    - max_new_tokens: 生成token数量限制，默认32
    - Greedy decoding for reproducible scoring (no temperature or top-p sampling).
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.model_path = _resolve_env_text(
            self.config.get('model_path') or 'env:PHOTOAGENT_UGC_MODEL_PATH'
        )
        self.question = self.config.get('question', None)
        self.max_size = self.config.get('max_size', 512)
        self.max_new_tokens = self.config.get('max_new_tokens', 32)

        # 模型和处理器初始化标志
        self.model = None
        self.processor = None
        self.device = torch_device_from_config(self.config)

        # Optional vLLM endpoint takes precedence over local loading.
        # Apply joint credential/endpoint isolation so custom endpoints never inherit
        # ambient PHOTOAGENT_UGC_VLLM_KEY and explicit blank keys never fall back.
        from photoagent.sub_agents.execution_common import (
            parse_strict_bool,
            resolve_credential_and_endpoint,
        )

        self.enabled = parse_strict_bool(self.config.get("enabled"), default=True)
        self.strict = parse_strict_bool(self.config.get("strict"), default=False)
        if self.enabled:
            self.vllm_api_key, self.vllm_base_url = resolve_credential_and_endpoint(
                self.config,
                default_key_envs=("PHOTOAGENT_UGC_VLLM_KEY",),
                default_base_url="",
                default_base_envs=("PHOTOAGENT_UGC_VLLM_URL",),
                base_fields=("vllm_base_url", "base_url", "api_base"),
                key_fields=("vllm_api_key", "vllm_api_key_env", "api_key", "api_key_env"),
                allow_official_for_literal_key=False,
                allow_default_on_unset_standard_base_env=False,
                require_explicit_base=False,
            )
        else:
            self.vllm_api_key, self.vllm_base_url = "", ""
        self.vllm_model = str(
            self.config.get("vllm_model")
            or os.environ.get("PHOTOAGENT_UGC_VLLM_MODEL")
            or "ugc-reward-7b"
        ).strip()
        # 延迟加载模型，只在第一次使用时加载
        self._model_loaded = False

        logger.info(
            "✅ LocalUGCEvaluator 已初始化，模型路径=%s device=%s",
            self.model_path,
            self.device,
        )

    def _load_model_if_needed(self):
        """延迟加载模型（启用进程级单例，避免重复加载 16GB 权重）"""
        if self._model_loaded or self.vllm_base_url:
            return
        if torch is None or StoppingCriteriaList is None:
            raise ImportError(
                "LocalUGCEvaluator requires PyTorch and Transformers. "
                "Install local dependencies with: pip install -e '.[local]' "
                "(or set PHOTOAGENT_UGC_VLLM_URL to use a remote vLLM server)."
            )
        key = (str(self.model_path), str(self.device))
        with _LOCAL_UGC_LOAD_LOCK:
            if key in _LOCAL_UGC_MODEL_SINGLETON:
                self.model, self.processor = _LOCAL_UGC_MODEL_SINGLETON[key]
                self._model_loaded = True
                logger.info("♻️ 复用已加载的本地UGC模型单例 (%s @ %s)", self.model_path, self.device)
                return

        if not os.path.exists(self.model_path) and not _is_hf_repo_id(self.model_path):
            logger.error(f"模型路径不存在: {self.model_path}")
            raise FileNotFoundError(f"模型路径不存在: {self.model_path}")

        logger.info(f"正在加载本地UGC模型: {self.model_path}")

        try:
            device_map = "auto"
            if self.device.type == "cuda" and self.device.index is not None:
                device_map = {"": str(self.device)}
            elif self.device.type == "cpu":
                device_map = {"": "cpu"}
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
            )
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, use_fast=False
            )
            self.model.eval()

            _LOCAL_UGC_MODEL_SINGLETON[(str(self.model_path), str(self.device))] = (
                self.model,
                self.processor,
            )
            logger.info("✅ 本地UGC模型加载完成")
            self._model_loaded = True

        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise e

    def _resize_image_simple(self, image: Image.Image, max_size: int = 512) -> Image.Image:
        """使用全局resize函数"""
        return resize_image_simple(image, max_size)

    def _extract_rating_from_response(self, response: str) -> Optional[float]:
        """Accept a numeric answer or the legacy JSON rating inside the first answer tag."""
        match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
        if not match:
            return None
        value = match.group(1).strip()
        if value.startswith("{"):
            try:
                value = json.loads(value).get("rating")
            except (ValueError, AttributeError):
                return None
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", str(value)):
            return None
        rating = float(value)
        return rating if 1 <= rating <= 5 else None

    def _evaluate_image_quality(
        self, image: Image.Image, question: Optional[str] = None
    ) -> Tuple[str, Optional[float]]:
        """评估图像质量"""
        self._load_model_if_needed()

        # 使用与训练阶段相同的图像resize方式
        image = self._resize_image_simple(image, max_size=self.max_size)

        # 默认问题
        if question is None:
            question = (
                self.question
                or (
                    "Rate the overall image quality from 1 to 5, where 1 is very poor and 5 is "
                    "excellent. Consider factors like clarity, sharpness, and visual appeal."
                )
            )

        # 使用与训练阶段相同的question template
        question_template = (
            "{Question} Output the final answer in <answer> </answer> tags. "
            "The final answer should be a float between 1 and 5, rounded to two decimal places, "
            "with 1 representing poor and 5 representing excellent. "
            "Output only the numerical score in the answer tags."
        )

        # 构建消息格式 - 与训练阶段保持一致
        SYSTEM_PROMPT = "You are a helpful assistant."

        if self.vllm_base_url:
            import base64 as _b64
            import io as _io

            import requests

            buf = _io.BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            img_uri = "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode("ascii")
            payload = {
                "model": self.vllm_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": question_template.format(Question=question)},
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": int(self.max_new_tokens),
                "stop": ["</answer>"],
            }
            hdrs = {"Content-Type": "application/json"}
            if self.vllm_api_key:
                hdrs["Authorization"] = f"Bearer {self.vllm_api_key}"
            resp = requests.post(
                f"{self.vllm_base_url}/chat/completions", json=payload, headers=hdrs,
                timeout=30, allow_redirects=False,
            )
            if not 200 <= resp.status_code < 300:
                raise RuntimeError(f"UGC server returned HTTP {resp.status_code}")
            data = resp.json()
            response = (data["choices"][0]["message"]["content"] or "").strip()
            if "<answer>" in response and "</answer>" not in response:
                response = response + "</answer>"
            rating = self._extract_rating_from_response(response)
            return response, rating

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question_template.format(Question=question)}
                ]
            }
        ]

        # 使用chat template
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # 构建输入
        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            padding=True,
            padding_side="left"
        )

        # 输入张量必须与 UGC 模型位于同一设备；多卡下不能硬编码到 cuda:0。
        model_device = self.device
        inputs = {
            k: (v.to(model_device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }

        stopping_criteria = StoppingCriteriaList([StopOnAnswer(self.processor.tokenizer)])

        # 生成回答
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                stopping_criteria=stopping_criteria
            )

        # 解码输出 - 只取生成的部分
        input_length = inputs['input_ids'].shape[1]
        generated_ids = outputs[0][input_length:]
        response = self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

        # 提取评分
        rating = self._extract_rating_from_response(response)

        return response, rating

    def score(self, image: Image.Image) -> Dict[str, float]:
        """
        计算并返回图像质量分数。
        返回字段:
        - rating: 模型原始分数
        - overall_score: 归一化到[0,1]的分数
        - evaluation_time: 评估耗时（秒）
        """
        if not getattr(self, "enabled", True):
            return {
                'overall_score': None,
                'rating': None,
                'available': False,
                'evaluation_time': 0.0,
            }
        start_time = time.time()

        available = True
        try:
            response, rating = self._evaluate_image_quality(image)

            if rating is None:
                if getattr(self, "strict", False):
                    raise ValueError("UGC response has no valid 1–5 rating")
                logger.warning("本地UGC评估未能提取有效评分，标记为不可用")
                available = False
            else:
                logger.info(f"🔍 本地UGC模型原始评分: {rating}")
                logger.debug(f"🔍 本地UGC模型完整响应: {response}")

        except Exception as e:
            if getattr(self, "strict", False):
                raise
            logger.warning("UGC evaluation unavailable (%s); excluding UGC term", type(e).__name__)
            rating = None
            available = False
            response = f"Error: {type(e).__name__}"

        # The prompt specifies 1–5. A response of 1 is the lowest possible rating.
        overall: Optional[float] = (
            max(0.0, min(1.0, (rating - 1.0) / 4.0))
            if (available and isinstance(rating, (int, float)))
            else None
        )

        end_time = time.time()
        evaluation_time = end_time - start_time
        logger.info(f"⏱️ 本地UGC评估耗时: {evaluation_time:.2f}秒")

        return {
            "rating": rating,
            "overall_score": overall,
            "available": available,
            "evaluation_time": evaluation_time,
        }


def _resolve_env_text(raw: Any) -> Any:
    if raw is None:
        return raw
    from photoagent.sub_agents.execution_common import parse_env_ref

    s = str(raw).strip()
    is_ref, env_name = parse_env_ref(s)
    if is_ref:
        return (os.environ.get(env_name, "") or "").strip() if env_name else ""
    return raw


class CombinedQualityEvaluator:
    """
    组合评估器：统一使用多个评估模型进行评分，并进行加权合成。
    所有评估模型（包括 CLIP、Aesthetic、ImageReward、UGC）都统一对待，权重统一配置。

    配置结构示例：
    evaluator:
      type: combined
      weights:
        clip: 0.1
        aesthetic: 0.3
        imagereward: 0.2
        ugc: 1.0
      min_improvement:
        clip: null            # null 表示不约束该子项
        aesthetic: 0.01
      use_clip: true
      use_aesthetic: true
      use_imagereward: true
      ugc:
        type: local  # 只支持local
        # 本地模型配置
        model_path: env:PHOTOAGENT_UGC_MODEL_PATH
        max_size: 512
        max_new_tokens: 32
        temperature: 0.7
        top_p: 0.9
    """

    @property
    def _pairwise_decision(self) -> bool:
        return getattr(self, "_pair_judge", None) is not None

    def _min_needs_dino(self) -> bool:
        thresholds = getattr(self, "_min_improvement_by_detail_key", None) or {}
        return isinstance(thresholds, dict) and (
            "resnet_cos_score" in thresholds or "dino_cos_score" in thresholds
        )

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.device = torch_device_from_config(self.config)
        logger.info("🧪 CombinedQualityEvaluator device=%s", self.device)
        self.local_cfg = _resolve_multimodal_value_evaluator_config(self.config)
        if isinstance(self.local_cfg, dict):
            self.local_cfg = dict(self.local_cfg)
            self.local_cfg.setdefault("device", str(self.device))
        self.ugc_cfg = dict(self.config.get('ugc', {}) or {})
        if self.ugc_cfg.get("model_path") is not None:
            self.ugc_cfg["model_path"] = _resolve_env_text(
                self.ugc_cfg.get("model_path")
            )
        self.ugc_cfg.setdefault("device", str(self.device))
        # 各子评估器上的最小可接受增益（原始分之差，须严格大于阈值）；未配置或为 null 的子项不检查
        (
            self._min_improvement_by_detail_key,
            self._overall_improvement_margin,
        ) = resolve_min_improvement_config(self.config)

        # 统一处理权重：所有评估模型的权重都在 weights 下配置
        weights_cfg = self.config.get('weights', {})
        resolved_weights = resolve_combined_weights(weights_cfg, self.local_cfg)
        self.weight_clip = resolved_weights["weight_clip"]
        self.weight_aesthetic = resolved_weights["weight_aesthetic"]
        self.weight_imagereward = resolved_weights["weight_imagereward"]
        self.weight_ugc = resolved_weights["weight_ugc"]
        self.weight_brisque = resolved_weights["weight_brisque"]
        self.weight_instruction = resolved_weights["weight_instruction"]
        self.weight_dino = resolved_weights["weight_dino"]
        self.weight_arcface = resolved_weights["weight_arcface"]
        self.weight_realism = resolved_weights["weight_realism"]
        self.weight_preference = resolved_weights["weight_preference"]
        self.weight_style = resolved_weights["weight_style"]
        self.weight_local = resolved_weights["weight_local"]

        if self.weight_brisque and self.local_cfg.get("use_brisque") and not BRISQUE_AVAILABLE:
            logger.warning("BRISQUE disabled. Install with pip install -e '.[brisque]'")
        self.local_evaluator = MultimodalValueEvaluator(self.local_cfg)
        self._pair_judge = None
        self._pair_base_cache: Dict[str, Dict[str, float]] = {}
        if str(self.config.get("decision", "absolute")).lower() == "pairwise":
            from photoagent.sub_agents.evaluation_scorers import _VLMPairwiseJudge

            self._pair_judge = _VLMPairwiseJudge(self.config.get("pairwise_judge") or {})
        from photoagent.sub_agents.execution_common import parse_strict_bool

        self._face_guard = None
        fcfg = self.config.get("face_identity") or {}
        # InsightFace buffalo_l is restricted to non-commercial research; require explicit opt-in.
        # Validate boolean fields unconditionally so invalid config never passes silently.
        face_identity_enable = parse_strict_bool(fcfg.get("enable"), default=False)
        if self._pair_judge is not None and face_identity_enable:
            from photoagent.sub_agents.evaluation_scorers import FaceIdentityGuard

            self._face_guard = FaceIdentityGuard(
                min_similarity=float(fcfg.get("min_similarity", 0.55)),
                min_face_frac=float(fcfg.get("min_face_frac", 0.05)),
            )
        self._score_lock = threading.RLock()

        # 成对评估（可选）
        pair_cfg = self.config.get("pairwise", {}) or {}
        self._use_pairwise = parse_strict_bool(pair_cfg.get("enable"), default=False)
        self._judge_vote_weight = float(pair_cfg.get("judge_vote_weight", 0.0))
        self._pair_resnet = (
            _ResNetPairCosineScorer(device=self.device) if self._use_pairwise else None
        )
        instr_cfg = pair_cfg.get("instruction_judge", {}) or {}
        instr_enable = parse_strict_bool(instr_cfg.get("enable"), default=True)
        self._pair_instr = (
            _InstructionFollowAPIJudge(instr_cfg)
            if self._use_pairwise and instr_enable
            else None
        )
        # API judge 关闭时用本地启发式，保证 instruction 权重真正生效
        use_local_instr = parse_strict_bool(instr_cfg.get("local_fallback"), default=True)
        self._local_instr = (
            _LocalInstructionFollowScorer()
            if self._use_pairwise and self._pair_instr is None and use_local_instr
            else None
        )
        if self._use_pairwise and not instr_enable and self._local_instr is None:
            self._judge_vote_weight = 0.0
        arc_cfg = pair_cfg.get("arcface", {}) or {}
        # InsightFace buffalo_l is restricted to non-commercial research; require explicit opt-in.
        arcface_enable = parse_strict_bool(arc_cfg.get("enable"), default=False)
        self._pair_arcface = (
            _ArcFaceSimilarityScorer(arc_cfg, device=self.device)
            if self._use_pairwise and arcface_enable
            else None
        )
        self._eval_before_image: Optional[Image.Image] = None
        self._eval_instruction: Optional[str] = None
        self._eval_style_reference: Optional[Image.Image] = None

        # M1.1 / M1.2 / M2.3：真实感 / 偏好 / 风格一致性评分器
        realism_cfg = self.config.get("realism", {}) or {}
        self._use_realism = parse_strict_bool(
            realism_cfg.get("enable"), default=(self.weight_realism > 0)
        )
        self._realism_scorer = (
            _RealismScorer(realism_cfg) if self._use_realism else None
        )

        preference_cfg = self.config.get("preference", {}) or {}
        self._use_preference = parse_strict_bool(
            preference_cfg.get("enable"), default=(self.weight_preference > 0)
        )
        self._preference_scorer = (
            _PickScorePreferenceScorer(preference_cfg)
            if self._use_preference
            else None
        )

        style_cfg = dict(self.config.get("style_consistency", {}) or {})
        style_cfg.setdefault("device", str(self.device))
        self._use_style = parse_strict_bool(
            style_cfg.get("enable"), default=(self.weight_style > 0)
        )
        self._style_scorer = (
            _DINOStyleConsistencyScorer(style_cfg, device=self.device)
            if self._use_style
            else None
        )

        # 上一次 score() 计算时 instruction judge 解析到的 region masks（normalized bboxes）
        self.last_failed_regions: List[Dict[str, Any]] = []

        # 只支持本地UGC评估器
        ugc_type = self.ugc_cfg.get('type', 'local').lower()
        if ugc_type == 'local':
            self.ugc_evaluator = LocalUGCEvaluator(self.ugc_cfg)
            logger.info("🔧 使用本地UGC评估器")
        else:
            logger.warning(f"不支持的UGC类型: {ugc_type}，回退到本地UGC评估器")
            self.ugc_evaluator = LocalUGCEvaluator(self.ugc_cfg)
            logger.info("🔧 使用本地UGC评估器")

        self._maybe_disable_ugc_for_missing_model()

        # 缓存基线分数用于对比
        self.baseline_scores = None

    def _redistribute_ugc_weight(self) -> None:
        """将 weight_ugc 按当前 CLIP/美学/ImageReward/BRISQUE 权重比例分摊。"""
        le = self.local_evaluator
        enabled_local_weights = {
            "weight_clip": bool(getattr(le, "use_clip", False)),
            "weight_aesthetic": bool(getattr(le, "use_aesthetic", False)),
            "weight_imagereward": bool(getattr(le, "use_imagereward", False)),
            "weight_brisque": bool(getattr(le, "use_brisque", False)),
        }
        updated = redistribute_ugc_weight(
            {
                "weight_clip": self.weight_clip,
                "weight_aesthetic": self.weight_aesthetic,
                "weight_imagereward": self.weight_imagereward,
                "weight_ugc": self.weight_ugc,
                "weight_brisque": self.weight_brisque,
                "weight_instruction": self.weight_instruction,
                "weight_dino": self.weight_dino,
                "weight_arcface": self.weight_arcface,
                "weight_realism": self.weight_realism,
                "weight_preference": self.weight_preference,
                "weight_style": self.weight_style,
                "weight_local": self.weight_local,
            },
            enabled_local_weights,
        )
        if float(updated.get("weight_ugc", 0.0)) > 1e-12:
            logger.warning("UGC 权重无法分摊：没有启用的本地子评估项")
            return
        self.weight_clip = updated["weight_clip"]
        self.weight_aesthetic = updated["weight_aesthetic"]
        self.weight_imagereward = updated["weight_imagereward"]
        self.weight_brisque = updated["weight_brisque"]
        self.weight_ugc = updated["weight_ugc"]
        self.weight_local = updated["weight_local"]

    def _maybe_disable_ugc_for_missing_model(self) -> None:
        """未启用或 checkpoint 不存在时关闭 UGC，避免反复报错且修正综合分权重。"""
        from photoagent.sub_agents.execution_common import parse_strict_bool

        ugc_on = parse_strict_bool(self.ugc_cfg.get("enabled"), default=True)
        mp = self.ugc_evaluator.model_path
        if not ugc_on:
            if self.weight_ugc > 1e-12:
                logger.warning("evaluator.ugc.enabled=false，已关闭 UGC 并重新分配其权重")
                self._redistribute_ugc_weight()
                self.weight_ugc = 0.0
            return
        if self.weight_ugc <= 1e-12:
            return
        if self.ugc_evaluator.vllm_base_url or _is_hf_repo_id(mp):
            return
        if not mp or not os.path.exists(mp):
            if getattr(self.ugc_evaluator, "strict", False):
                raise FileNotFoundError(
                    "The paper preset requires PHOTOAGENT_UGC_MODEL_PATH (Hub ID or local "
                    "directory) or PHOTOAGENT_UGC_VLLM_URL. Set ugc.enabled=false on both "
                    "evaluators only for an ablation."
                )
            logger.warning(
                "本地 UGC 模型路径不存在或为空 (%s)，已关闭 UGC 并将其权重分摊到 "
                "CLIP/美学/ImageReward/BRISQUE",
                mp or "(empty)",
            )
            self._redistribute_ugc_weight()
            self.weight_ugc = 0.0

    def set_eval_pair(
        self,
        before_image: Optional[Image.Image],
        instruction: Optional[str] = None,
        style_reference: Optional[Image.Image] = None,
    ) -> None:
        """为下一轮 score() 设置「编辑前」图与指令（用于成对子项）。"""
        self._eval_before_image = before_image
        self._eval_instruction = instruction
        if style_reference is not None:
            self._eval_style_reference = style_reference

    def clear_eval_pair(self) -> None:
        self._eval_before_image = None
        self._eval_instruction = None
        self._eval_style_reference = None

    def get_min_improvement_thresholds(self) -> Dict[str, float]:
        """当前配置的各评估字段最小增益阈值（原始分差，须严格大于）。"""
        return dict(self._min_improvement_by_detail_key)

    def _detail_key_active_for_threshold(self, detail_key: str) -> bool:
        le = self.local_evaluator
        if detail_key == 'overall_score':
            return True
        if detail_key == 'ugc_score':
            return self.weight_ugc > 1e-12
        if detail_key == 'clip_score':
            return bool(getattr(le, 'use_clip', False))
        if detail_key == 'aesthetic_score':
            return bool(getattr(le, 'use_aesthetic', False))
        if detail_key == 'imagereward_score':
            return bool(getattr(le, 'use_imagereward', False))
        if detail_key == 'brisque_score':
            return bool(getattr(le, 'use_brisque', False))
        if detail_key == 'instruction_follow_score':
            return (
                self.weight_instruction > 0
                and self._use_pairwise
                and (self._pair_instr is not None or self._local_instr is not None)
            )
        if detail_key in ("resnet_cos_score", "dino_cos_score"):
            return self.weight_dino > 0 and self._use_pairwise
        if detail_key == 'arcface_sim_score':
            return self.weight_arcface > 0 and self._use_pairwise and self._pair_arcface is not None
        if detail_key == 'realism_score':
            return self._use_realism and self.weight_realism > 0
        if detail_key == 'preference_score':
            return self._use_preference and self.weight_preference > 0
        if detail_key == 'style_consistency_score':
            return self._use_style and self.weight_style > 0
        return False

    @staticmethod
    def comparable_overall_scores(
        base_detail: Mapping[str, Any],
        cand_detail: Mapping[str, Any],
    ) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """Compute comparable ``(base_overall, cand_overall, fail_reason)`` over shared metrics."""
        if (
            base_detail.get("quality_available") is False
            or cand_detail.get("quality_available") is False
        ):
            return (
                None,
                None,
                "overall_score(incomparable: missing usable quality metrics)",
            )
        if "overall_score" not in base_detail or "overall_score" not in cand_detail:
            return None, None, None
        try:
            b = float(base_detail["overall_score"])
            a = float(cand_detail["overall_score"])
        except (TypeError, ValueError):
            return None, None, "overall_score(unparseable values)"

        base_terms = base_detail.get("_non_id_terms")
        cand_terms = cand_detail.get("_non_id_terms")
        if isinstance(base_terms, dict) and isinstance(cand_terms, dict):
            base_abs = {
                k: v for k, v in base_terms.items() if k != "weight_instruction"
            }
            cand_abs = {
                k: v for k, v in cand_terms.items() if k != "weight_instruction"
            }
            common_abs = sorted(set(base_abs.keys()) & set(cand_abs.keys()))
            if not common_abs:
                return (
                    None,
                    None,
                    "overall_score(incomparable: no shared quality metrics)",
                )
            if set(base_abs.keys()) != set(cand_abs.keys()):
                w_b = sum(float(base_abs[k][0]) for k in common_abs)
                w_c = sum(float(cand_abs[k][0]) for k in common_abs)
                if w_b <= 0.0 or w_c <= 0.0:
                    return (
                        None,
                        None,
                        "overall_score(incomparable: zero shared quality weight)",
                    )
                b = (
                    sum(float(base_abs[k][0]) * float(base_abs[k][1]) for k in common_abs)
                    / w_b
                )
                cand_num = sum(
                    float(cand_abs[k][0]) * float(cand_abs[k][1]) for k in common_abs
                )
                cand_den = w_c
                if "weight_instruction" in cand_terms:
                    iw, iv = cand_terms["weight_instruction"]
                    if float(iw) > 0.0:
                        cand_num += float(iw) * float(iv)
                        cand_den += float(iw)
                cand_q = cand_num / cand_den
                cand_id = cand_detail.get("_id_terms")
                if isinstance(cand_id, dict) and cand_id:
                    w_id = sum(
                        float(w) for w, _ in cand_id.values() if float(w) > 0.0
                    )
                    drift = sum(
                        float(w) * max(0.0, 1.0 - float(s))
                        for w, s in cand_id.values()
                        if float(w) > 0.0
                    )
                    a = (
                        max(0.0, cand_q - drift / (cand_den + w_id))
                        if w_id > 0.0
                        else cand_q
                    )
                else:
                    a = cand_q
            return b, a, None

        _abs_w_keys = (
            "weight_clip",
            "weight_aesthetic",
            "weight_imagereward",
            "weight_brisque",
            "weight_ugc",
            "weight_realism",
            "weight_preference",
            "weight_style_consistency",
        )
        if any(k in base_detail for k in _abs_w_keys) and any(
            k in cand_detail for k in _abs_w_keys
        ):
            b_act = {k for k in _abs_w_keys if float(base_detail.get(k) or 0.0) > 0.0}
            c_act = {k for k in _abs_w_keys if float(cand_detail.get(k) or 0.0) > 0.0}
            if not (b_act & c_act) and (b_act or c_act):
                return (
                    None,
                    None,
                    "overall_score(incomparable: no shared active quality weights)",
                )
        return b, a, None

    def improvement_acceptable(
        self,
        base_detail: Mapping[str, Any],
        cand_detail: Mapping[str, Any],
    ) -> Tuple[bool, str, Dict[str, float]]:
        """
        是否接受「编辑前 -> 编辑后」的分数变化。
          对 min_improvement 中配置的每一项（且当前评估器启用该子项），
        要求 (cand - base) > 阈值；未配置的子项不检查。

        Returns:
            (是否通过, 说明文案, 各受检查字段的 raw delta)
        """
        deltas: Dict[str, float] = {}
        failed: List[str] = []

        cmp_b, cmp_a, cmp_fail = self.comparable_overall_scores(base_detail, cand_detail)
        if cmp_fail is not None:
            failed.append(cmp_fail)

        for detail_key, threshold in self._min_improvement_by_detail_key.items():
            if not self._detail_key_active_for_threshold(detail_key):
                continue
            if detail_key == "overall_score" and cmp_fail is not None:
                continue
            if detail_key not in base_detail or detail_key not in cand_detail:
                failed.append(
                    f"{detail_key}(missing, cannot verify Δ>{threshold})"
                )
                continue
            raw_b = base_detail[detail_key]
            raw_a = cand_detail[detail_key]
            # Pairwise identity similarity of an unedited baseline image against itself is 1.0.
            if raw_b is None and detail_key in ("resnet_cos_score", "arcface_sim_score"):
                raw_b = 1.0
            if raw_a is None and detail_key != "overall_score":
                # Optional metric genuinely unavailable (e.g. missing weights/no face).
                continue
            try:
                b = float(raw_b)
                a = float(raw_a)
            except (TypeError, ValueError):
                failed.append(f"{detail_key}(unparseable values)")
                continue

            if detail_key == "overall_score" and cmp_b is not None and cmp_a is not None:
                b, a = cmp_b, cmp_a

            delta = a - b
            deltas[detail_key] = delta
            eff_threshold = float(threshold)
            if detail_key == "overall_score" and self._overall_improvement_margin > 0:
                eff_threshold = float(threshold) + float(self._overall_improvement_margin)
            if delta <= eff_threshold:
                if detail_key == "overall_score" and eff_threshold > threshold:
                    failed.append(
                        f"{detail_key}(Δ={delta:+.4f}≤{eff_threshold:.4f}="
                        f"{threshold:.4f}+margin{self._overall_improvement_margin:.4f})"
                    )
                else:
                    failed.append(f"{detail_key}(Δ={delta:+.4f}≤{threshold})")

        if failed:
            has_overall = any("overall_score" in f for f in failed)
            has_clip = any("clip_score" in f for f in failed)
            if has_overall and has_clip:
                prefix = "未通过: overall 主准入与 clip 护栏同时触发"
            elif has_overall:
                prefix = "未通过: overall 主准入未满足"
            elif has_clip:
                prefix = "未通过: clip 护栏触发"
            else:
                prefix = "未满足评估器改进阈值"
            return False, prefix + ": " + "; ".join(failed), deltas
        return True, "ok", deltas

    def set_reference(self, instruction: str = None):
        if hasattr(self.local_evaluator, 'set_reference'):
            self.local_evaluator.set_reference(instruction)
        # UGC无需参考图像/文本，忽略

    def set_baseline(self, baseline_image: Image.Image):
        """设置基线分数用于对比"""
        baseline_local = self.local_evaluator.score(baseline_image)
        baseline_ugc = (
            self.ugc_evaluator.score(baseline_image)
            if self.weight_ugc > 1e-12
            else {'overall_score': None, 'rating': None, 'available': False}
        )
        self.baseline_scores = {
            'local': baseline_local,
            'ugc': baseline_ugc
        }

    def score_fast(self, image: Image.Image) -> Dict[str, float]:
        """
        仅使用本地多模态子项、不计 UGC；权重与 score() 一致地按「启用子项」归一，用于 pre-rank。
        """
        with self._score_lock:
            le = self.local_evaluator
            local_start = time.time()
            local_scores = le.score(image)
            _ = time.time() - local_start
            clip_score = float(local_scores.get('clip_score', 0.0))
            aesthetic_score = float(local_scores.get('aesthetic_score', 0.0))
            imagereward_score = float(local_scores.get('imagereward_score', 0.0))
            raw_brisque = local_scores.get('brisque_score')
            brisque_score = (
                float(raw_brisque)
                if isinstance(raw_brisque, (int, float)) and not isinstance(raw_brisque, bool)
                else None
            )
            brisque_better = (1.0 - brisque_score) if brisque_score is not None else 0.0
            weights = {
                "weight_clip": self.weight_clip if le.use_clip else 0.0,
                "weight_aesthetic": self.weight_aesthetic if le.use_aesthetic else 0.0,
                "weight_imagereward": self.weight_imagereward if le.use_imagereward else 0.0,
                "weight_brisque": (
                    self.weight_brisque
                    if (le.use_brisque and brisque_score is not None)
                    else 0.0
                ),
            }
            if sum(weights.values()) <= 0:
                overall = float(local_scores.get("overall_score", 0.0))
            else:
                overall = blend_weighted_scores(
                    {
                        "weight_clip": clip_score,
                        "weight_aesthetic": aesthetic_score,
                        "weight_imagereward": imagereward_score,
                        "weight_brisque": brisque_better,
                    },
                    weights,
                )
            out = dict(local_scores)
            out["overall_score"] = float(overall)
            return out

    def score(self, image: Image.Image, **kwargs) -> Dict[str, float]:
        """
        统一评估图像质量，所有评估模型（包括 CLIP、Aesthetic、ImageReward、UGC）都统一对待

        Returns:
            包含 overall_score 和各个评估模型分数的字典

        Optional kwargs:
            before_image: 编辑前图像（启用 pairwise 时）
            instruction: 当前编辑指令（启用 instruction judge 时）
        """
        with self._score_lock:
            if self._pairwise_decision and kwargs.get("before_image") is not None:
                return self._score_pairwise(image, **kwargs)
            return self._score_unlocked(image, **kwargs)

    # ---- pairwise decision mode (evaluator.decision: pairwise) --------------------------
    def _score_pairwise(self, image: Image.Image, **kwargs) -> Dict[str, float]:
        """overall = absolute score of BEFORE (cached) + judged improvement of AFTER over it.
        An unfaithful edit (invented content, changed people, artifacts) is pushed below
        BEFORE so the closed loop rejects it."""
        import hashlib

        before = kwargs["before_image"]
        key = hashlib.md5(before.convert("RGB").resize((64, 64)).tobytes()).hexdigest() + str(
            before.size
        )
        base = self._pair_base_cache.get(key)
        if base is None:
            base = self._score_unlocked(before)
            self._pair_base_cache[key] = base
        verdict = self._pair_judge.compute(before, image, str(kwargs.get("instruction") or ""))
        if self._face_guard is not None and verdict["faithful"]:
            face_problem = self._face_guard.check(before, image)
            if face_problem:
                verdict = {**verdict, "faithful": False,
                           "problems": f"{face_problem}; {verdict['problems']}".strip("; ")}
        scale = float(self.config.get("pairwise_scale", 0.1))
        delta = verdict["preference"] * scale
        if not verdict["faithful"]:
            delta = -scale
        out = dict(base)
        out["overall_score"] = float(base["overall_score"]) + delta
        out["pairwise_parse_ok"] = float(verdict.get("parse_ok") is True)
        out["pairwise_preference"] = verdict["preference"]
        out["pairwise_faithful"] = 1.0 if verdict["faithful"] else 0.0
        self.last_pairwise_verdict = verdict
        logger.info(
            "Pairwise judge: preference=%+.2f faithful=%s problems=%s",
            verdict["preference"], verdict["faithful"], verdict["problems"] or "-",
        )
        return out

    def _score_unlocked(self, image: Image.Image, **kwargs) -> Dict[str, float]:
        # 详细时间统计
        eval_timing = {
            'local_evaluator': 0.0,
            'ugc_evaluator': 0.0,
            'clip': 0.0,
            'aesthetic': 0.0,
            'imagereward': 0.0,
            'ugc': 0.0,
            'total': 0.0
        }
        total_start = time.time()

        # 获取所有评估模型的分数
        local_start = time.time()
        local_scores = self.local_evaluator.score(image)
        eval_timing['local_evaluator'] = time.time() - local_start

        if self.weight_ugc > 1e-12:
            ugc_start = time.time()
            ugc_scores = self.ugc_evaluator.score(image)
            eval_timing['ugc_evaluator'] = time.time() - ugc_start
            if (
                not getattr(self.ugc_evaluator, "strict", False)
                and isinstance(ugc_scores, dict)
                and ugc_scores.get("available") is False
            ):
                logger.warning(
                    "UGC reward unavailable during evaluation; redistributing UGC weight."
                )
                self._redistribute_ugc_weight()
                self.weight_ugc = 0.0
        else:
            ugc_scores = {'overall_score': None, 'rating': None, 'available': False}
            eval_timing['ugc_evaluator'] = 0.0

        # 从local_scores中提取各子模块时间（如果可用）
        if isinstance(local_scores, dict):
            if 'clip_time' in local_scores:
                eval_timing['clip'] = local_scores['clip_time']
            if 'aesthetic_time' in local_scores:
                eval_timing['aesthetic'] = local_scores['aesthetic_time']
            if 'imagereward_time' in local_scores:
                eval_timing['imagereward'] = local_scores['imagereward_time']

        # 从ugc_scores中提取时间（如果可用）
        if isinstance(ugc_scores, dict) and 'evaluation_time' in ugc_scores:
            eval_timing['ugc'] = ugc_scores['evaluation_time']

        eval_timing['total'] = time.time() - total_start
        self.last_eval_timing = eval_timing  # 保存供外部访问

        # 获取各个评估模型的分数
        clip_score = float(local_scores.get('clip_score', 0.0))
        aesthetic_score = float(local_scores.get('aesthetic_score', 0.0))
        imagereward_score = float(local_scores.get('imagereward_score', 0.0))
        raw_brisque = local_scores.get('brisque_score')
        brisque_score: Optional[float] = (
            float(raw_brisque) if isinstance(raw_brisque, (int, float)) else None
        )
        raw_ugc = ugc_scores.get('overall_score')
        ugc_score: Optional[float] = (
            float(raw_ugc) if isinstance(raw_ugc, (int, float)) else None
        )

        # BRISQUE 分项为越大越差（归一化到约 [0,1]），与其他「越大越好」项对齐时用 (1 - score)
        brisque_as_higher_better: Optional[float] = (
            (1.0 - brisque_score) if brisque_score is not None else None
        )

        before_img = kwargs.get("before_image") or self._eval_before_image
        instr_txt = kwargs.get("instruction") or self._eval_instruction or ""

        instruction_follow_score: Optional[float] = None
        resnet_cos_score: Optional[float] = None
        arcface_sim_score: Optional[float] = None
        self.last_failed_regions = []
        if self._use_pairwise and before_img is not None and self._pair_resnet is not None:
            # ResNet-18 feature similarity; skipped (no model download) when its weight is 0.
            if self.weight_dino > 0 or self._judge_vote_weight > 0 or self._min_needs_dino():
                resnet_cos_score = self._pair_resnet.compute(before_img, image)
            if self._pair_instr is not None and instr_txt.strip():
                instruction_follow_score = self._pair_instr.compute(
                    before_img, image, instr_txt
                )
                # M1.3：region-grounded critic：把 judge 输出的 normalized bbox 缓存
                self.last_failed_regions = list(
                    getattr(self._pair_instr, "last_regions", []) or []
                )
            elif self._local_instr is not None and instr_txt.strip():
                instruction_follow_score = self._local_instr.compute(
                    before_img, image, instr_txt
                )
            if self._pair_arcface is not None:
                arcface_sim_score = self._pair_arcface.compute(before_img, image)

        # M1.1 / M1.2 / M2.3
        realism_score: Optional[float] = None
        preference_score: Optional[float] = None
        style_consistency_score: Optional[float] = None
        if self._use_realism and self._realism_scorer is not None:
            try:
                realism_score = self._realism_scorer.compute(image)
            except Exception as e:
                logger.debug("realism scorer failed: %s", e)
        if self._use_preference and self._preference_scorer is not None and instr_txt.strip():
            try:
                preference_score = self._preference_scorer.compute(image, instr_txt)
            except Exception as e:
                logger.debug("preference scorer failed: %s", e)
        ref_img = kwargs.get("style_reference") or self._eval_style_reference
        if self._use_style and self._style_scorer is not None and ref_img is not None:
            try:
                style_consistency_score = self._style_scorer.compute(ref_img, image)
            except Exception as e:
                logger.debug("style scorer failed: %s", e)

        le = self.local_evaluator
        wc = self.weight_clip if le.use_clip else 0.0
        wa = self.weight_aesthetic if le.use_aesthetic else 0.0
        wir = self.weight_imagereward if le.use_imagereward else 0.0
        wb = (
            self.weight_brisque
            if (le.use_brisque and brisque_as_higher_better is not None)
            else 0.0
        )
        wu = self.weight_ugc if ugc_score is not None else 0.0
        winst = (
            self.weight_instruction
            if (
                instruction_follow_score is not None
                and self._use_pairwise
                and before_img is not None
                and (self._pair_instr is not None or self._local_instr is not None)
            )
            else 0.0
        )
        wdino = (
            self.weight_dino
            if (resnet_cos_score is not None and self._use_pairwise and before_img is not None)
            else 0.0
        )
        warc = (
            self.weight_arcface
            if (arcface_sim_score is not None and self._use_pairwise and before_img is not None)
            else 0.0
        )
        wreal = self.weight_realism if (self._use_realism and realism_score is not None) else 0.0
        wpref = (
            self.weight_preference
            if (self._use_preference and preference_score is not None and instr_txt.strip())
            else 0.0
        )
        wstyle = (
            self.weight_style
            if (self._use_style and style_consistency_score is not None and ref_img is not None)
            else 0.0
        )
        effective_weights = {
            "weight_clip": wc,
            "weight_aesthetic": wa,
            "weight_imagereward": wir,
            "weight_brisque": wb,
            "weight_ugc": wu,
            "weight_instruction": winst,
            "weight_dino": wdino,
            "weight_arcface": warc,
            "weight_realism": wreal,
            "weight_preference": wpref,
            "weight_style": wstyle,
        }
        component_scores = {
            "weight_clip": clip_score,
            "weight_aesthetic": aesthetic_score,
            "weight_imagereward": imagereward_score,
            "weight_brisque": brisque_as_higher_better,
            "weight_ugc": ugc_score,
            "weight_instruction": instruction_follow_score,
            "weight_dino": resnet_cos_score,
            "weight_arcface": arcface_sim_score,
            "weight_realism": realism_score,
            "weight_preference": preference_score,
            "weight_style": style_consistency_score,
        }
        # Score non-identity quality on the same baseline scale, then apply pairwise identity
        # drift penalties relative to exact baseline self-similarity (1.0). This guarantees:
        # - No artificial positive gain from candidate-only ResNet/ArcFace contributions.
        # - No artificial negative penalty when an identity scorer is unavailable (returns None).
        # - Exact parity between raw overall_score deltas and improvement_acceptable deltas.
        non_id_weights = {
            k: v for k, v in effective_weights.items() if k not in ("weight_dino", "weight_arcface")
        }
        w_non_id = sum(v for v in non_id_weights.values() if v > 0.0)
        w_id = wdino + warc
        if w_non_id > 0.0:
            base_quality = blend_weighted_scores(component_scores, non_id_weights)
            if w_id > 0.0:
                drift = 0.0
                if wdino > 0.0 and resnet_cos_score is not None:
                    drift += wdino * max(0.0, 1.0 - float(resnet_cos_score))
                if warc > 0.0 and arcface_sim_score is not None:
                    drift += warc * max(0.0, 1.0 - float(arcface_sim_score))
                combined = max(0.0, base_quality - drift / (w_non_id + w_id))
            else:
                combined = base_quality
        else:
            # Fail closed when no comparable non-identity quality evidence is available;
            # never manufacture positive overall gain from candidate-only identity similarity.
            combined = 0.0

        # 详细分析各评估模型贡献度
        try:
            # 计算各评估模型的实际贡献（统一处理）
            # ImageReward是越大越好，直接使用即可
            clip_contrib = wc * clip_score
            aesthetic_contrib = wa * aesthetic_score
            imagereward_contrib = wir * imagereward_score
            brisque_contrib = wb * (brisque_as_higher_better or 0.0)
            ugc_contrib = wu * (ugc_score or 0.0)

            logger.info("📊 详细评分贡献分析（所有评估模型统一处理）:")

            def _pct(c):
                return (c / combined * 100.0) if abs(combined) > 1e-12 else 0.0

            # 如果有基线分数，显示变化
            if self.baseline_scores:
                baseline_local = self.baseline_scores['local']
                baseline_ugc = self.baseline_scores['ugc']

                raw_bu = baseline_ugc.get('overall_score')
                baseline_ugc_score = float(raw_bu) if isinstance(raw_bu, (int, float)) else 0.0
                baseline_clip = float(baseline_local.get('clip_score', 0.0))
                baseline_aesthetic = float(baseline_local.get('aesthetic_score', 0.0))
                baseline_imagereward = float(baseline_local.get('imagereward_score', 0.0))
                baseline_b_raw = baseline_local.get('brisque_score')
                baseline_brisque = (
                    float(baseline_b_raw) if isinstance(baseline_b_raw, (int, float)) else 0.0
                )

                logger.info(
                    f"   🔸 CLIP评估模型: {baseline_clip:.4f}→{clip_score:.4f} × {wc:.1f} = "
                    f"{clip_contrib:.4f} ({_pct(clip_contrib):.1f}%)"
                )
                logger.info(
                    f"   🔸 美学评估模型: {baseline_aesthetic:.4f}→{aesthetic_score:.4f} × "
                    f"{wa:.1f} = {aesthetic_contrib:.4f} ({_pct(aesthetic_contrib):.1f}%)"
                )
                logger.info(
                    f"   🔸 ImageReward评估模型: {baseline_imagereward:.4f}→"
                    f"{imagereward_score:.4f} (越大越好) × {wir:.1f} = {imagereward_contrib:.4f} "
                    f"({_pct(imagereward_contrib):.1f}%)"
                )
                if brisque_score is not None:
                    logger.info(
                        f"   🔸 BRISQUE(越大越差; 综合按1-s): {baseline_brisque:.4f}→"
                        f"{brisque_score:.4f} × {wb:.1f} = {brisque_contrib:.4f} ("
                        f"{_pct(brisque_contrib):.1f}%)"
                    )
                if ugc_score is not None:
                    logger.info(
                        f"   🔸 UGC评估模型: {baseline_ugc_score:.4f}→{ugc_score:.4f} × {wu:.1f} = "
                        f"{ugc_contrib:.4f} ({_pct(ugc_contrib):.1f}%)"
                    )
            else:
                # 没有基线时的原始显示（统一处理所有评估模型）
                logger.info(
                    f"   🔸 CLIP评估模型: 分数={clip_score:.4f}, 有效权重={wc:.1f}, 贡献="
                    f"{clip_contrib:.4f} ({_pct(clip_contrib):.1f}%)"
                )
                logger.info(
                    f"   🔸 美学评估模型: 分数={aesthetic_score:.4f}, 有效权重={wa:.1f}, 贡献="
                    f"{aesthetic_contrib:.4f} ({_pct(aesthetic_contrib):.1f}%)"
                )
                logger.info(
                    f"   🔸 ImageReward评估模型: 分数={imagereward_score:.4f} (越大越好), "
                    f"有效权重={wir:.1f}, 贡献={imagereward_contrib:.4f} ("
                    f"{_pct(imagereward_contrib):.1f}%)"
                )
                if brisque_score is not None and brisque_as_higher_better is not None:
                    logger.info(
                        f"   🔸 BRISQUE: 分项={brisque_score:.4f}(越大越差), 折算="
                        f"{brisque_as_higher_better:.4f}, 有效权重={wb:.1f}, 贡献="
                        f"{brisque_contrib:.4f} ({_pct(brisque_contrib):.1f}%)"
                    )
                if ugc_score is not None:
                    logger.info(
                        f"   🔸 UGC评估模型: rating={ugc_scores.get('rating', 'N/A')}, 分数="
                        f"{ugc_score:.4f}, 有效权重={wu:.1f}, 贡献={ugc_contrib:.4f} ("
                        f"{_pct(ugc_contrib):.1f}%)"
                    )

            logger.info(
                f"   📈 计算过程: {clip_contrib:.4f} + {aesthetic_contrib:.4f} + "
                f"{imagereward_contrib:.4f} + {brisque_contrib:.4f} + {ugc_contrib:.4f} = "
                f"{combined:.4f}"
            )
            logger.info(f"   📈 最终综合分: {combined:.4f}")

            # 找出贡献最大的评估模型（统一处理）
            contribs = [
                ("CLIP", clip_contrib),
                ("美学", aesthetic_contrib),
                ("ImageReward", imagereward_contrib),
                ("BRISQUE", brisque_contrib),
                ("UGC", ugc_contrib)
            ]
            max_contrib = max(contribs, key=lambda x: abs(x[1]))
            logger.info(f"   🏆 最大贡献评估模型: {max_contrib[0]} ({max_contrib[1]:.4f})")

        except Exception as e:
            logger.debug(f"评分贡献分析失败: {e}")
            pass

        non_id_terms = {
            k: (float(w), float(component_scores[k]))
            for k, w in non_id_weights.items()
            if w > 0.0 and component_scores.get(k) is not None
        }
        id_terms = {
            k: (float(w), float(component_scores[k]))
            for k, w in (("weight_dino", wdino), ("weight_arcface", warc))
            if w > 0.0 and component_scores.get(k) is not None
        }

        # 返回统一的结果，汇报本次实际生效的有效权重（不可用项权重为 0）
        return build_combined_score_result(
            combined=combined,
            weights=effective_weights,
            component_scores={
                "instruction_follow_score": instruction_follow_score,
                "resnet_cos_score": resnet_cos_score,
                "arcface_sim_score": arcface_sim_score,
                "realism_score": realism_score,
                "preference_score": preference_score,
                "style_consistency_score": style_consistency_score,
            },
            failed_regions=self.last_failed_regions,
            local_scores=local_scores,
            ugc_scores=ugc_scores,
            judge_vote_weight=self._judge_vote_weight,
            quality_available=(w_non_id > 0.0),
            non_id_terms=non_id_terms,
            id_terms=id_terms,
        )
