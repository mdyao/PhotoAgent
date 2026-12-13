"""
轻量文本规划器（EditPlanner）— 与 VLMInstructionGenerator 解耦。

用于：
- 高阶策略摘要（可选，注入 perceiver 上下文）
- Reflexion：上一轮未通过评估器阈值时，根据失败原因改写提示
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class EditPlanner:
    """默认使用 OpenAI 兼容 Chat API（本地 Qwen3-4B 或 DashScope 等）。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        from photoagent.providers import capture_credential_binding

        self.config = config or {}
        # Provider-agnostic: see photoagent/providers.py (provider: auto|openai|anthropic|...).
        self.model = self.config.get("llm_model") or self.config.get("model") or ""
        self._client = None
        self._unavailable_reason = ""
        self._credential_binding = capture_credential_binding(self.config)

    def _get_client(self):
        if self._client is None:
            from photoagent.providers import OpenAIStyleTextClient, VLMClient

            cfg = dict(self.config)
            cfg.setdefault("timeout", 120)
            vlm = VLMClient(cfg, credential_binding=self._credential_binding)
            self.model = vlm.model
            self._client = OpenAIStyleTextClient(vlm)
        return self._client

    def is_available(self) -> bool:
        if self._client is not None:
            return True
        from photoagent.providers import CredentialBindingError

        try:
            self._get_client()
            return True
        except CredentialBindingError:
            raise
        except Exception as e:
            if not self._unavailable_reason:
                self._unavailable_reason = str(e)
                logger.warning("EditPlanner disabled: %s", e)
            return False

    @staticmethod
    def compute_budget_for_difficulty(diff: str) -> Dict[str, int]:
        """M3.1：根据难度返回 ``{n_candidates, max_reflexion_rounds}`` 预算。

        - simple: 1 / 0
        - medium: 4 / 1
        - hard:   8 / 2
        """
        d = (diff or "simple").lower()
        if d == "hard":
            return {"n_candidates": 8, "max_reflexion_rounds": 2}
        if d == "medium":
            return {"n_candidates": 4, "max_reflexion_rounds": 1}
        return {"n_candidates": 1, "max_reflexion_rounds": 0}

    def estimate_difficulty(
        self,
        user_goal: Optional[str],
        image_caption: Optional[str] = None,
    ) -> str:
        """M3.1：估计编辑难度，返回 ``simple`` / ``medium`` / ``hard``。"""
        text = (user_goal or "").lower() + " " + (image_caption or "").lower()
        hard_kw = (
            "multi-step", "compose", "scene change", "replace background",
            "multiple", "everyone", "all people", "rewrite", "redesign",
            "add and remove", "style transfer",
        )
        medium_kw = (
            "remove", "replace", "swap", "background", "lighting", "relight",
            "change color", "outfit", "hair",
        )
        if any(k in text for k in hard_kw):
            return "hard"
        if any(k in text for k in medium_kw):
            return "medium"
        if not self.is_available():
            return "simple"
        try:
            c = self._get_client()
            r = c.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Classify image editing difficulty into one word: "
                            "simple, medium, or hard. Output ONLY the word."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Goal: {user_goal or ''}\nScene: {image_caption or ''}",
                    },
                ],
                temperature=0.0,
                max_tokens=4,
            )
            ans = (r.choices[0].message.content or "").strip().lower()
            if ans in ("simple", "medium", "hard"):
                return ans
        except Exception as e:
            logger.debug("estimate_difficulty fallback: %s", e)
        return "simple"

    def plan_strategy(
        self,
        user_goal: Optional[str],
        image_caption: Optional[str] = None,
    ) -> str:
        """返回一段简短中文/英文策略，供 VLM 参考（失败时返回空串）。"""
        if not self.is_available():
            return ""
        sys_msg = (
            "You are an image editing strategist. Output ONE short paragraph (max 80 words) "
            "listing 2-4 concrete sub-goals for editing. No JSON."
        )
        user_msg = f"User goal: {user_goal or 'improve the image'}\n"
        if image_caption:
            user_msg += f"Scene: {image_caption}\n"
        try:
            c = self._get_client()
            r = c.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.4,
                max_tokens=256,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            logger.warning("EditPlanner.plan_strategy failed: %s", e)
            return ""

    def rewrite_for_reflexion(
        self,
        failed_instruction: str,
        evaluator_reason: str,
        user_prompt: Optional[str] = None,
        failed_regions: Optional[list] = None,
    ) -> str:
        """根据失败原因生成下一轮应强调的编辑要点（注入 VLM 上下文）。

        ``failed_regions``: instruction-judge 返回的 normalized bbox 列表（M1.3）。
        若非空，会建议下一轮走 inpaint / 局部编辑路径。
        """
        if not self.is_available():
            base = (
                f"The previous edit did not pass quality gates: {evaluator_reason}. "
                f"Try a different approach with simpler, more local changes."
            )
            if failed_regions:
                base += (
                    " Focus the new edit on the failed bounding boxes only (use mask-based "
                    "inpaint)."
                )
            return base
        sys_msg = (
            "You help fix image editing plans. Given a failed instruction, evaluator feedback "
            "and optional failed_regions (normalized bboxes 0-1 on AFTER image), output a short "
            "bullet list (max 5 bullets) of NEW concrete editing directions. "
            "If failed_regions is provided, recommend mask-based inpaint focused on those areas. "
            "Avoid repeating the exact same global style change. Output plain text."
        )
        user_msg = json.dumps(
            {
                "failed_instruction": failed_instruction,
                "evaluator_reason": evaluator_reason,
                "user_intent": user_prompt or "",
                "failed_regions": failed_regions or [],
            },
            ensure_ascii=False,
        )
        try:
            c = self._get_client()
            r = c.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.5,
                max_tokens=320,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            logger.warning("EditPlanner.rewrite_for_reflexion failed: %s", e)
            return (
                f"Quality check failed ({evaluator_reason}). "
                f"Prefer smaller local edits and preserve identity."
            )
