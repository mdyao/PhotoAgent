"""
基于标签匹配的规则化工具选择器（LEGACY）。

新代码应使用 ``HybridImageEditor`` + ``IntelligentRouter``。
本模块仅保留向后兼容；``editor.use_dual_tool_selection: true`` 时
主路径已改为 ``edit_with_router_topk``，不再依赖本选择器。
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class ToolInfo:
    """工具信息"""
    name: str
    tags: Set[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


TOOL_TAGS = {
    "SimpleImageEditor": {"local_edit", "fast", "traditional_cv", "filter", "enhance", "geometric"},
    "Step1X-Edit": {
        "local_edit", "mask_support", "high_fidelity",
        "texture_detail", "semantic_relation", "complex_instruction",
    },
    "ICEdit": {
        "local_edit", "mask_support", "high_fidelity",
        "texture_detail", "semantic_relation", "complex_instruction",
    },
    "Lumina-DiMOO": {
        "local_edit", "mask_support", "high_fidelity",
        "texture_detail", "semantic_relation", "complex_instruction",
    },
    "Flux.1-Kontext": {
        "multi_turn", "identity_consistency", "global_edit",
        "style_transfer", "semantic_relation", "complex_instruction",
    },
    "FLUX.2 [klein] 4B": {
        "global_edit", "style_transfer", "semantic_relation",
        "complex_instruction", "fast", "low_latency",
    },
    "RotationCorrection": {"geometric", "rotation", "correction", "orientation", "fast"},
    "GPT-4o": {
        "semantic_relation", "complex_instruction", "global_edit",
        "style_transfer", "high_fidelity",
    },
    "GPT-Image-2": {
        "semantic_relation", "complex_instruction", "global_edit",
        "style_transfer", "high_fidelity", "high_resolution",
    },
    "Gemini-Flash-Image": {
        "semantic_relation", "complex_instruction", "global_edit",
        "style_transfer", "high_fidelity",
    },
    "Gemini-Nano": {"semantic_relation", "global_edit", "fast", "low_cost"},
    "Gemini-Pro": {
        "semantic_relation", "complex_instruction", "global_edit",
        "style_transfer", "high_fidelity", "high_quality",
    },
    "Layered": {
        "local_edit", "region_edit", "layered", "sky",
        "face", "background", "semantic_region",
    },
    "Crop": {"crop", "geometric", "fast"},
}

# 关键词到标签的映射（从VLM输出的文本中匹配关键词）
# 使用正则表达式匹配完整单词，找到匹配的关键词并提取对应的标签
KEYWORD_TO_TAGS = {
    # 基础关键词
    'crop': ['crop', 'fast'],
    'rotate': ['geometric', 'fast', 'rotation'],
    'rotation': ['rotation', 'geometric', 'correction', 'orientation'],
    'correct': ['correction', 'rotation'],
    'correction': ['correction', 'rotation'],
    'orientation': ['orientation', 'rotation', 'correction'],
    'straighten': ['geometric', 'fast', 'rotation', 'correction'],
    'resize': ['geometric', 'fast'],
    'blur': ['filter', 'traditional_cv', 'fast'],
    'sharp': ['enhance', 'traditional_cv', 'fast'],
    'bright': ['enhance', 'traditional_cv', 'fast'],
    'contrast': ['enhance', 'traditional_cv', 'fast'],
    'brightness': ['enhance', 'traditional_cv', 'fast'],
    'saturate': ['enhance', 'traditional_cv', 'fast'],
    'saturation': ['enhance', 'traditional_cv', 'fast'],
    'denoise': ['enhance', 'traditional_cv', 'fast'],
    'dehaze': ['enhance', 'traditional_cv', 'fast'],
    'equaliz': ['enhance', 'traditional_cv', 'fast'],
    'mask': ['mask_support', 'local_edit'],
    'local': ['local_edit'],
    'global': ['global_edit'],
    'style': ['style_transfer', 'global_edit'],
    'semantic': ['semantic_relation'],
    'complex': ['complex_instruction'],
    'multi': ['multi-object'],
    'identity': ['identity_consistency'],
    'fidelity': ['high_fidelity'],
    'texture': ['texture_detail'],

    # 扩展关键词（包含更多操作相关的词汇）
    'inpainting': ['local_edit', 'mask_support'],
    'inpaint': ['local_edit', 'mask_support'],
    'replace': ['semantic_relation', 'local_edit'],
    'replacement': ['semantic_relation', 'local_edit'],
    'brighten': ['traditional_cv', 'fast', 'enhance'],
    'sharpen': ['traditional_cv', 'fast', 'enhance'],
    'gaussian': ['traditional_cv', 'fast', 'filter'],
    'bilateral': ['traditional_cv', 'fast', 'filter'],
    'histogram': ['traditional_cv', 'fast', 'enhance'],
    'edge': ['traditional_cv', 'fast'],
    'morphological': ['traditional_cv', 'fast'],
    'artistic': ['global_edit', 'style_transfer'],
    'freeform': ['semantic_relation', 'complex_instruction'],
    'object': ['semantic_relation'],
    'turn': ['multi_turn', 'identity_consistency'],
    'consistency': ['identity_consistency'],

    # 从正则匹配合并的关键词 - （人像修复类）
    'retouch': ['local_edit', 'high_fidelity', 'texture_detail'],
    'skin': ['local_edit', 'high_fidelity', 'texture_detail'],
    'face': ['local_edit', 'high_fidelity', 'texture_detail'],
    'acne': ['local_edit', 'high_fidelity', 'texture_detail'],
    'blemish': ['local_edit', 'high_fidelity', 'texture_detail'],
    'wrinkle': ['local_edit', 'high_fidelity', 'texture_detail'],
    'whiten': ['local_edit', 'high_fidelity', 'texture_detail'],
    'teeth': ['local_edit', 'high_fidelity', 'texture_detail'],
    # 从正则匹配合并的关键词 - （语义/风格/重绘类）
    'cinematic': ['global_edit', 'style_transfer'],
    'realistic': ['global_edit', 'style_transfer'],
    'anime': ['global_edit', 'style_transfer'],
    'painter': ['global_edit', 'style_transfer'],
    'redraw': ['semantic_relation', 'complex_instruction'],
    'recompose': ['semantic_relation', 'complex_instruction'],
    'background': ['semantic_relation', 'local_edit'],
    'scene': ['semantic_relation', 'complex_instruction'],
    'remove': ['semantic_relation', 'local_edit'],
    'add': ['semantic_relation', 'local_edit'],

    # 分层/区域编辑关键词
    'layer': ['layered', 'region_edit', 'local_edit'],
    'region': ['region_edit', 'layered', 'local_edit'],
    'sky': ['sky', 'region_edit', 'layered'],
    'cloud': ['sky', 'region_edit', 'layered'],
    'horizon': ['sky', 'region_edit', 'layered'],
    'ground': ['region_edit', 'layered'],
    'foreground': ['region_edit', 'layered', 'local_edit'],
    'portrait': ['face', 'region_edit', 'layered', 'local_edit', 'high_fidelity'],
    'selective': ['region_edit', 'layered', 'local_edit'],
    'only': ['region_edit', 'layered', 'local_edit'],
    'separate': ['region_edit', 'layered'],
    'independent': ['region_edit', 'layered'],

    # 高质量/高分辨率关键词
    'resolution': ['high_resolution', 'high_quality'],
    'highres': ['high_resolution', 'high_quality'],
    'detailed': ['high_fidelity', 'high_quality'],
    'quality': ['high_quality', 'high_fidelity'],
}


class RuleBasedToolSelector:
    """基于标签匹配的规则化工具选择器"""

    def __init__(self, w_rule: float = 1.0, fallback_tool: Optional[str] = None):
        """
        初始化工具选择器

        Args:
            w_rule: 规则权重
            fallback_tool: 兜底工具名称（当匹配失败时使用），如 'SimpleImageEditor',
              'Lumina-DiMOO' 等
                          如果为 None，则使用默认策略（优先选择 SimpleImageEditor）
        """
        self.w_rule = w_rule
        self.fallback_tool = fallback_tool
        self.tools: Dict[str, ToolInfo] = {}

        # 统计计数器：记录每种编辑器类型的选择频率
        self.stats: Dict[str, int] = {
            "cv2": 0,
            "step1x_api": 0,
            "icedit": 0,
            "lumina": 0,
            "flux_local": 0,
            "flux2_local": 0,
            "rotation": 0,
            "gpt4o": 0,
            "gpt_image1": 0,
            "gpt_image2": 0,
            "gemini": 0,
            "gemini_nano": 0,
            "gemini_pro": 0,
            "nano_banana": 0,
            "nano_banana_2": 0,
            "nano_banana_pro": 0,
            "zimage_turbo": 0,
            "zimage_base": 0,
            "zimage_edit": 0,
            "zimage_inpaint": 0,
            "layered": 0,
            "crop": 0,
            "total": 0
        }

        # Editor Memory 加权（长期记忆提供的历史偏好分数）
        self._memory_boosts: Dict[str, float] = {}
        self._w_memory: float = 0.3

        for tool_name, tags in TOOL_TAGS.items():
            self.tools[tool_name] = ToolInfo(name=tool_name, tags=tags)

        logger.info(
            f"工具选择器初始化完成 (w_rule={w_rule}, fallback_tool={fallback_tool}, "
            f"{len(self.tools)} 个工具)"
        )

    def set_memory_boosts(self, boosts: Dict[str, float], weight: float = 0.3):
        """
        Set editor memory boost scores for the current action.
        Called by the agent before tool selection, using EditorMemory.get_boost_scores().

        Args:
            boosts: {tool_display_name: boost_score (0~1)}
            weight: weight for memory boost relative to rule score
        """
        self._memory_boosts = boosts or {}
        self._w_memory = weight

    def register_tool(self, tool_name: str, tags: Set[str], metadata: Dict[str, Any] = None):
        """注册工具及其标签"""
        self.tools[tool_name] = ToolInfo(
            name=tool_name,
            tags=set(tags),
            metadata=metadata or {}
        )

    def rule_score(self, intent_tags: Set[str], tool_tags: Set[str]) -> float:
        """计算标签匹配得分"""
        if not intent_tags:
            return 0.0
        overlap = len(intent_tags & tool_tags)
        penalty = max(0, len(intent_tags) - overlap)
        return overlap / (overlap + penalty + 1e-6)

    def get_intent_tags(self, action: Dict[str, Any]) -> Set[str]:
        """从VLM输出的文本中提取意图标签（仅基于文本匹配，不使用action_type）"""
        intent_tags = set()

        # 从VLM输出的文本中提取关键词（尝试多个可能的字段名）
        # 支持: description, prompt, instruction, steps (如果是列表则取第一个)
        text_parts = []

        # 尝试获取文本内容（支持多种字段名）
        if 'description' in action:
            text_parts.append(str(action['description']))
        if 'prompt' in action:
            text_parts.append(str(action['prompt']))
        if 'instruction' in action:
            text_parts.append(str(action['instruction']))
        if 'steps' in action and isinstance(action['steps'], list) and len(action['steps']) > 0:
            # 如果 steps 是列表，取第一个元素的 prompt
            first_step = action['steps'][0]
            if isinstance(first_step, dict):
                text_parts.append(str(first_step.get('prompt', first_step.get('instruction', ''))))
            else:
                text_parts.append(str(first_step))

        # 如果所有字段都为空，尝试将整个 action 转为字符串（作为最后的备选）
        if not text_parts:
            # 尝试从 action 的所有字符串值中提取
            for value in action.values():
                if isinstance(value, str) and value.strip():
                    text_parts.append(value)

        text_content = ' '.join(text_parts).lower().strip()

        # 如果文本内容为空，直接返回空集合
        if not text_content:
            logger.debug(
                "⚠️ 无法提取意图标签: action 中没有找到有效的文本内容。action keys: "
                f"{list(action.keys())}"
            )
            return intent_tags

        # 使用正则表达式匹配完整单词，找到匹配的关键词并提取对应的标签
        matched_keywords = []
        for keyword, tags in KEYWORD_TO_TAGS.items():
            # 使用正则表达式匹配完整单词边界，避免误匹配（如 "contrast" 不会匹配到 "contrasting"）
            pattern = re.compile(rf"\b{re.escape(keyword)}\b", re.I)
            if pattern.search(text_content):
                intent_tags.update(tags)
                matched_keywords.append(keyword)

        # 如果未匹配到任何关键词，记录调试信息
        if not intent_tags:
            logger.debug(
                f"⚠️ 无法提取意图标签: 文本 '{text_content[:100]}...' 中没有匹配到任何关键词。"
                f"可用的关键词: {list(KEYWORD_TO_TAGS.keys())[:20]}..."
            )
        else:
            logger.debug(f"✅ 成功提取意图标签: {intent_tags} (匹配的关键词: {matched_keywords})")

        return intent_tags

    # Display-name -> internal editor kind (mirrors EditorMemory._DISPLAY_TO_INTERNAL)
    _DISPLAY_TO_INTERNAL: Dict[str, str] = {
        'SimpleImageEditor': 'cv2',
        'Step1X-Edit': 'step1x_api',
        'ICEdit': 'icedit',
        'Lumina-DiMOO': 'lumina',
        'Flux.1-Kontext': 'flux_local',
        'FLUX.2 [klein] 4B': 'flux2_local',
        'RotationCorrection': 'rotation',
        'GPT-4o': 'gpt4o',
        'Gemini-Flash-Image': 'gemini',
        'Crop': 'crop',
    }

    def _calculate_scores(
        self, intent_tags: Set[str], candidate_tools: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """计算候选工具的得分 = rule_score * w_rule + memory_boost * w_memory"""
        if candidate_tools is None:
            candidate_tools = list(self.tools.keys())

        scores = {}
        for tool_name in candidate_tools:
            if tool_name in self.tools:
                tool = self.tools[tool_name]
                base_score = self.rule_score(intent_tags, tool.tags)
                score = self.w_rule * base_score
                if self._memory_boosts:
                    internal_key = self._DISPLAY_TO_INTERNAL.get(tool_name, tool_name.lower())
                    boost = self._memory_boosts.get(internal_key, 0.0)
                    if not boost:
                        boost = self._memory_boosts.get(tool_name, 0.0)
                    score += self._w_memory * boost
                scores[tool_name] = score
        return scores

    def select_best_tool(self, action: Dict[str, Any],
                        candidate_tools: Optional[List[str]] = None) -> tuple[str, float]:
        """选择最佳匹配工具"""
        intent_tags = self.get_intent_tags(action)
        if not intent_tags:
            logger.debug("无法提取意图标签，将返回默认工具选择")
            return None, 0.0

        scores = self._calculate_scores(intent_tags, candidate_tools)
        if not scores:
            return None, 0.0

        tool_name, score = max(scores.items(), key=lambda x: x[1])
        logger.info(f"工具选择: {tool_name} (得分: {score:.3f})")
        return tool_name, score

    def get_tool_ranking(self, action: Dict[str, Any],
                        candidate_tools: Optional[List[str]] = None) -> List[tuple[str, float]]:
        """获取工具的排序列表（按得分降序）"""
        intent_tags = self.get_intent_tags(action)
        if not intent_tags:
            return []

        scores = self._calculate_scores(intent_tags, candidate_tools)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def select_editor_for_step(
        self,
        step: Dict[str, Any],
        stage: str = "search",
        allow_api: bool = True,
        available_tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """根据 planner 的 step（包含 prompt/instruction）使用标签匹配选择编辑器。

        Args:
            step: 规划器的单步动作，如 {"type":"instruction", "prompt":"..."}
            stage: "search" | "final"（搜索/预览阶段优先 step1x_api，最终出图优先 flux_local）
            allow_api: 是否允许使用在线 API（离线时应传 False）
            available_tools: 已启用的工具列表（只从这些工具中选择），如果为 None 则使用所有工具

        Returns:
            {"editor_kind": "...", "matched_keywords": [...], "reason": "...", "overrides": {}}
        """
        # 辅助函数：将工具名称映射到编辑器类型
        def tool_name_to_editor_kind(tool_name: str) -> tuple[str, str]:
            """将工具名称映射到编辑器类型和原因描述"""
            _MAP = {
                "SimpleImageEditor": ("cv2", "SimpleImageEditor (CV2)"),
                "Step1X-Edit": ("step1x_api", "Step1XImageEditor (API)"),
                "ICEdit": ("icedit", "ICEdit (local)"),
                "Lumina-DiMOO": ("lumina", "LuminaDiMOOImageEditor (API)"),
                "Flux.1-Kontext": ("flux_local", "FluxImageEditor (FLUX.1-Kontext)"),
                "FLUX.2 [klein] 4B": ("flux2_local", "FluxImageEditor (FLUX.2 Klein)"),
                "RotationCorrection": ("rotation", "RotationCorrectionImageEditor (API)"),
                "GPT-4o": ("gpt4o", "GPT4oImageEditor (gpt-image-2.6-flare)"),
                "GPT-Image-1": ("gpt_image1", "GPT4oImageEditor (gpt-image-2.6-flare)"),
                "GPT-Image-2": ("gpt_image2", "GPTImage2ImageEditor (gpt-image-2.6-sunburst)"),
                "Gemini-Flash-Image": ("gemini", "GeminiImageEditor (Flash)"),
                "Gemini-Nano": ("gemini_nano", "GeminiNanoImageEditor (Nano/快速)"),
                "Gemini-Pro": ("gemini_pro", "GeminiProImageEditor (Pro/高质量)"),
                "Nano Banana": ("nano_banana", "NanoBananaImageEditor (gemini-3.1-flash-image)"),
                "Nano Banana 2": (
                    "nano_banana_2",
                    "NanoBanana2ImageEditor (gemini-3.1-flash-image)",
                ),
                "Nano Banana Pro": (
                    "nano_banana_pro",
                    "NanoBananaProImageEditor (gemini-3-pro-image)",
                ),
                "Z-Image-Turbo": ("zimage_turbo", "ZImageImageEditor (Z-Image-Turbo)"),
                "Z-Image": ("zimage_base", "ZImageImageEditor (Z-Image)"),
                "Z-Image-Edit": ("zimage_edit", "ZImageImageEditor (Z-Image-Edit)"),
                "Z-Image-Inpaint": ("zimage_inpaint", "ZImageImageEditor (Z-Image-Inpaint)"),
                "Layered": ("layered", "LayeredImageEditor (分层编辑)"),
                "Crop": ("crop", "CropImageEditor (API)"),
            }
            if tool_name in _MAP:
                return _MAP[tool_name]
            return "cv2", f"未知工具 {tool_name}，默认使用 CV2"

        # 使用标签匹配选择最佳工具（只从已启用的工具中选择）
        tool_name, score = self.select_best_tool(step, candidate_tools=available_tools)

        # 如果工具名称为 None，使用兜底策略
        if tool_name is None:
            # 优先使用配置的兜底工具（如果它在已启用工具列表中）
            if self.fallback_tool and available_tools and self.fallback_tool in available_tools:
                # 对于备选工具，直接映射到对应的编辑器类型，不考虑 stage
                # 因为备选编辑器应该使用配置的编辑器，而不是根据 stage 自动切换
                if self.fallback_tool == "SimpleImageEditor":
                    editor_kind = "cv2"
                    editor_desc = "SimpleImageEditor (CV2)"
                elif self.fallback_tool == "Step1X-Edit":
                    editor_kind = "step1x_api"
                    editor_desc = "Step1XImageEditor (API)"
                elif self.fallback_tool == "ICEdit":
                    editor_kind = "icedit"
                    editor_desc = "ICEdit (local)"
                elif self.fallback_tool == "Lumina-DiMOO":
                    editor_kind = "lumina"
                    editor_desc = "LuminaDiMOOImageEditor (API)"
                elif self.fallback_tool == "Flux.1-Kontext":
                    editor_kind = "flux_local"
                    editor_desc = "FluxImageEditor (FLUX.1-Kontext)"
                elif self.fallback_tool == "FLUX.2 [klein] 4B":
                    editor_kind = "flux2_local"
                    editor_desc = "FluxImageEditor (FLUX.2 Klein)"
                elif self.fallback_tool == "RotationCorrection":
                    editor_kind = "rotation"
                    editor_desc = "RotationCorrectionImageEditor (API)"
                elif self.fallback_tool == "GPT-4o":
                    editor_kind = "gpt4o"
                    editor_desc = "GPT4oImageEditor (API)"
                elif self.fallback_tool == "Gemini-Flash-Image":
                    editor_kind = "gemini"
                    editor_desc = "GeminiImageEditor (API)"
                elif self.fallback_tool == "Crop":
                    editor_kind = "crop"
                    editor_desc = "CropImageEditor (API)"
                else:
                    # 如果无法识别，使用默认映射函数
                    editor_kind, editor_desc = tool_name_to_editor_kind(self.fallback_tool)
                reason = f"未匹配到关键词，使用配置的兜底工具: {editor_desc}"
            # 如果配置的兜底工具不可用，优先选择 SimpleImageEditor（CV2），如果它可用的话
            elif available_tools and "SimpleImageEditor" in available_tools:
                editor_kind = "cv2"
                reason = "未匹配到关键词，使用默认策略: 从已启用工具中选择 SimpleImageEditor (CV2)"
            elif available_tools and len(available_tools) > 0:
                # 如果 SimpleImageEditor 不可用，选择第一个已启用的工具
                first_tool = available_tools[0]
                editor_kind, editor_desc = tool_name_to_editor_kind(first_tool)
                reason = f"未匹配到关键词，使用默认策略: 从已启用工具中选择 {editor_desc}"
            else:
                # 如果没有已启用工具列表，使用原来的默认策略
                editor_kind = "step1x_api" if (stage == "search" and allow_api) else "flux_local"
                reason = (
                    f"未匹配到关键词，使用默认策略: stage={stage}, allow_api={allow_api} → 使用 "
                    f"{editor_kind}"
                )
        # 将工具名称映射到编辑器类型
        else:
            editor_kind, editor_desc = tool_name_to_editor_kind(tool_name)
            reason = f"标签匹配选择: {tool_name} (得分: {score:.3f}) → 使用 {editor_desc}"

        # 提取匹配的关键词（从意图标签中推断）
        matched_keywords = []
        text_content = (
            f"{step.get('description', '')} {step.get('prompt', '')} "
            f"{step.get('instruction', '')}"
        ).lower()
        for keyword in KEYWORD_TO_TAGS.keys():
            pattern = re.compile(rf"\b{re.escape(keyword)}\b", re.I)
            if pattern.search(text_content):
                matched_keywords.append(keyword)

        result = {
            "editor_kind": editor_kind,
            "matched_keywords": matched_keywords,
            "reason": reason,
            "overrides": {},
        }

        # 记录统计
        if editor_kind:
            self.stats[editor_kind] = self.stats.get(editor_kind, 0) + 1
            self.stats["total"] = self.stats.get("total", 0) + 1

        return result

    def get_stats(self) -> Dict[str, Any]:
        """获取工具选择统计信息"""
        total = self.stats.get("total", 0)
        if total == 0:
            return {
                "total": 0,
                "counts": {},
                "percentages": {}
            }

        counts = {k: v for k, v in self.stats.items() if k != "total"}
        percentages = {k: (v / total * 100) for k, v in counts.items()}

        return {
            "total": total,
            "counts": counts,
            "percentages": percentages
        }

    def reset_stats(self):
        """重置统计计数器"""
        self.stats = {
            "cv2": 0,
            "step1x_api": 0,
            "icedit": 0,
            "lumina": 0,
            "flux_local": 0,
            "flux2_local": 0,
            "rotation": 0,
            "gpt4o": 0,
            "gpt_image1": 0,
            "gpt_image2": 0,
            "gemini": 0,
            "gemini_nano": 0,
            "gemini_pro": 0,
            "nano_banana": 0,
            "nano_banana_2": 0,
            "nano_banana_pro": 0,
            "zimage_turbo": 0,
            "zimage_base": 0,
            "zimage_edit": 0,
            "zimage_inpaint": 0,
            "layered": 0,
            "crop": 0,
            "total": 0,
        }
        logger.debug("工具选择统计已重置")


if __name__ == "__main__":
    # 配置日志级别
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # 初始化工具选择器
    selector = RuleBasedToolSelector()

    print("\n" + "="*60)
    print("工具选择器测试")
    print("="*60)

    # 测试用例
    test_cases = [
        {
            "name": "裁剪操作",
            "action": {"type": "crop", "description": "裁剪图片"}
        },
        {
            "name": "局部掩码编辑",
            "action": {"type": "inpainting", "description": "使用mask进行局部编辑"}
        },
        {
            "name": "风格迁移",
            "action": {"type": "style_transfer", "description": "转换为油画风格"}
        },
        {
            "name": "传统CV操作 - 锐化",
            "action": {"type": "sharpen", "description": "锐化图片"}
        },
        {
            "name": "复杂语义编辑",
            "action": {"type": "semantic_edit", "description": "将猫替换成狗"}
        },
        {
            "name": "几何变换 - 旋转",
            "action": {"type": "rotation_correction", "description": "自动校正旋转"}
        },
    ]

    # 运行测试
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {test_case['name']}")
        print(f"动作: {test_case['action']}")

        # 提取意图标签
        intent_tags = selector.get_intent_tags(test_case['action'])
        print(f"意图标签: {intent_tags}")

        # 选择最佳工具
        tool_name, score = selector.select_best_tool(test_case['action'])
        print(f"选择工具: {tool_name} (得分: {score:.3f})")

        # 显示工具排名（前3名）
        ranking = selector.get_tool_ranking(test_case['action'])
        print("工具排名 (前3名):")
        for rank, (tool, s) in enumerate(ranking[:3], 1):
            print(f"  {rank}. {tool}: {s:.3f}")

