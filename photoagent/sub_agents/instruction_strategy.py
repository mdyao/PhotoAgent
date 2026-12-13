"""Strategy-library helpers extracted from `instruction.py`."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def load_strategy_library(path: str) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        logger.info("📚 [Strategy Library] 策略库文件不存在，创建新策略库: %s", path)
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            strategies = json.load(f)
        logger.info(
            "📚 [Strategy Library] 成功加载策略库: %s (包含 %d 个任务类型)", path, len(strategies)
        )
        return strategies
    except Exception as e:
        logger.warning("📚 [Strategy Library] 加载策略库失败: %s，使用空策略库", e)
        return {}


def save_strategy_library(strategies: Dict[str, Any], path: str) -> None:
    try:
        dir_name = os.path.dirname(path) or "."
        os.makedirs(dir_name, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            suffix=".json",
            prefix=".strategy_lib_",
            dir=dir_name,
            text=True,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(strategies, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        logger.info(
            "📚 [Strategy Library] 成功保存策略库: %s (包含 %d 个任务类型)", path, len(strategies)
        )
    except Exception as e:
        logger.warning("📚 [Strategy Library] 保存策略库失败: %s", e)


def _quality_tier(overall_score: float) -> str:
    """Bucket an overall quality score into low / medium / high."""
    if overall_score < 0.4:
        return "low_quality"
    if overall_score < 0.65:
        return "medium_quality"
    return "high_quality"


def update_strategy_library(
    strategies: Dict[str, Any],
    operation_type: str,
    instruction: str,
    success: bool,
    score_change: float,
    score_deltas: Optional[Dict[str, float]] = None,
    initial_overall: Optional[float] = None,
) -> None:
    if operation_type not in strategies:
        strategies[operation_type] = {
            "success_count": 0,
            "fail_count": 0,
            "success_rate": 0.0,
            "avg_score_change": 0.0,
            "total_score_change": 0.0,
            "avg_score_delta": {},
            "quality_conditioned": {},
            "successful_instructions": [],
            "failed_instructions": [],
        }

    strategy = strategies[operation_type]

    if success:
        strategy["success_count"] += 1
        strategy["total_score_change"] += score_change
        if instruction not in strategy["successful_instructions"]:
            strategy["successful_instructions"].append(instruction)
            if len(strategy["successful_instructions"]) > 10:
                strategy["successful_instructions"].pop(0)
    else:
        strategy["fail_count"] += 1
        strategy["total_score_change"] += score_change
        if instruction not in strategy["failed_instructions"]:
            strategy["failed_instructions"].append(instruction)
            if len(strategy["failed_instructions"]) > 10:
                strategy["failed_instructions"].pop(0)

    total_count = strategy["success_count"] + strategy["fail_count"]
    strategy["success_rate"] = strategy["success_count"] / total_count if total_count > 0 else 0.0
    strategy["avg_score_change"] = (
        strategy["total_score_change"] / total_count if total_count > 0 else 0.0
    )

    if score_deltas:
        avg_delta = strategy.get("avg_score_delta", {})
        if not isinstance(avg_delta, dict):
            avg_delta = {}
        delta_counts = strategy.get("avg_score_delta_counts", {})
        if not isinstance(delta_counts, dict):
            delta_counts = {}
        for key, val in score_deltas.items():
            if val is None:
                continue
            prev = float(avg_delta.get(key, 0.0))
            n = int(delta_counts.get(key, 0)) + 1
            delta_counts[key] = n
            avg_delta[key] = prev + (float(val) - prev) / n
        strategy["avg_score_delta"] = avg_delta
        strategy["avg_score_delta_counts"] = delta_counts

    if initial_overall is not None:
        tier = _quality_tier(initial_overall)
        qc = strategy.get("quality_conditioned", {})
        if not isinstance(qc, dict):
            qc = {}
        if tier not in qc:
            qc[tier] = {"success_count": 0, "fail_count": 0, "count": 0, "success_rate": 0.0}
        bucket = qc[tier]
        bucket["count"] = bucket.get("count", 0) + 1
        if success:
            bucket["success_count"] = bucket.get("success_count", 0) + 1
        else:
            bucket["fail_count"] = bucket.get("fail_count", 0) + 1
        bucket["success_rate"] = (
            bucket["success_count"] / bucket["count"] if bucket["count"] > 0 else 0.0
        )
        strategy["quality_conditioned"] = qc


def get_strategy_guidance(
    strategies: Dict[str, Any],
    operation_type: str,
    current_quality_tier: Optional[str] = None,
) -> Optional[str]:
    if not strategies or operation_type not in strategies:
        return None

    strategy = strategies[operation_type]
    succ_count = int(strategy.get("success_count", 0))
    fail_count = int(strategy.get("fail_count", 0))
    total_count = succ_count + fail_count
    if total_count < 2:
        return None

    # Beta(1, 1) smoothed success rate avoids 1-sample 100% overconfidence.
    smoothed_rate = (succ_count + 1.0) / (total_count + 2.0)

    guidance_parts = []
    if smoothed_rate > 0.7:
        guidance_parts.append(
            f"✅ 此类型操作历史成功率较高 (平滑 {smoothed_rate:.1%}, "
            f"{succ_count}/{total_count}次成功)"
        )
    elif smoothed_rate < 0.35:
        guidance_parts.append(
            f"此类型操作历史成功率较低 (平滑 {smoothed_rate:.1%}, "
            f"{succ_count}/{total_count}次成功)，建议谨慎使用或尝试其他方法"
        )
    else:
        guidance_parts.append(
            f"📊 此类型操作历史成功率中等 (平滑 {smoothed_rate:.1%}, "
            f"{succ_count}/{total_count}次成功)"
        )

    if strategy.get("avg_score_change", 0) > 0.1:
        guidance_parts.append(f"📈 平均分数提升: {strategy['avg_score_change']:+.4f} (效果较好)")
    elif strategy.get("avg_score_change", 0) < -0.05:
        guidance_parts.append(
            f"📉 平均分数变化: {strategy['avg_score_change']:+.4f} (效果较差，需改进)"
        )

    avg_delta = strategy.get("avg_score_delta")
    if isinstance(avg_delta, dict) and avg_delta:
        delta_strs = [f"{k}={v:+.4f}" for k, v in sorted(avg_delta.items()) if v is not None]
        if delta_strs:
            guidance_parts.append(f"📊 平均子评分变化: {', '.join(delta_strs)}")

    qc = strategy.get("quality_conditioned")
    if isinstance(qc, dict) and qc:
        if current_quality_tier and current_quality_tier in qc:
            bucket = qc[current_quality_tier]
            n = bucket.get("count", 0)
            if n >= 3:
                tier_rate = bucket.get("success_rate", 0)
                guidance_parts.append(
                    f"🎯 当前质量等级({current_quality_tier})下的成功率: {tier_rate:.1%} (n={n})"
                )
        else:
            tier_strs = []
            for tier_name, bucket in sorted(qc.items()):
                n = bucket.get("count", 0)
                if n >= 2:
                    tier_strs.append(f"{tier_name}={bucket.get('success_rate', 0):.0%}(n={n})")
            if tier_strs:
                guidance_parts.append(f"📊 按质量等级成功率: {', '.join(tier_strs)}")

    if strategy.get("successful_instructions"):
        examples = strategy["successful_instructions"][:3]
        formatted_examples = [f'"{ex[:40]}..."' if len(ex) > 40 else f'"{ex}"' for ex in examples]
        guidance_parts.append(f"✅ 历史成功指令示例: {', '.join(formatted_examples)}")

    if strategy.get("failed_instructions"):
        examples = strategy["failed_instructions"][:3]
        formatted_examples = [f'"{ex[:40]}..."' if len(ex) > 40 else f'"{ex}"' for ex in examples]
        guidance_parts.append(f"❌ 历史失败指令（避免重复）: {', '.join(formatted_examples)}")

    return "\n".join(guidance_parts) if guidance_parts else None
