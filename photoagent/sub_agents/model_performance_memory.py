"""
ModelPerformanceMemory - 记录各编辑模型在不同场景下的表现

存储结构:
  {model_name: {op_type: {image_category: Stats}}}

Stats = {
  attempts: int,
  successes: int,
  total_score_delta: float,
  last_updated: str (ISO timestamp)
}

用途：
  1. 为 IntelligentRouter 提供历史成功率加成
  2. 为 Perceiver 提供"哪些模型擅长什么"的上下文
  3. 避免重复使用已知失败的 (op_type, model) 组合
"""

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_NEUTRAL_RATE = 0.5   # 样本不足时返回的中性成功率
_MIN_SAMPLES = 3      # 置信所需最少样本数
_DECAY_FACTOR = 0.95  # 每次更新时旧记录的衰减系数（0.95 = 近期数据权重更高）

# Canonicalize op_type aliases so planner/inference writes and router queries always hit.
_OP_TYPE_ALIASES: Dict[str, str] = {
    "composition": "layout_adjust",
    "framing": "layout_adjust",
    "recompose": "layout_adjust",
    "crop": "layout_adjust",
    "color": "color_grade",
    "color_adjustment": "color_grade",
    "tone": "color_grade",
    "exposure": "illumination_change",
    "lighting": "illumination_change",
    "relight": "illumination_change",
    "brightness": "illumination_change",
    "remove": "object_remove",
    "cleanup": "object_remove",
    "clutter_removal": "object_remove",
    "background": "background_change",
}


def canonical_op_type(op_type: Optional[str]) -> str:
    raw = (op_type or "").lower().strip()
    return _OP_TYPE_ALIASES.get(raw, raw)


class ModelPerformanceMemory:
    """
    持久化的模型性能记忆系统。
    线程安全（多线程 MCTS 并发写入）。
    """

    def __init__(self, save_path: Optional[str] = None, max_records: int = 10000):
        self._lock = threading.RLock()
        self._data: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        # {model: {op_type: {image_category: {attempts, successes, total_score_delta, ...}}}}
        self.save_path = Path(save_path) if save_path else None
        self.max_records = max_records
        self._dirty = False

        if self.save_path and self.save_path.exists():
            self._load()

    # ── 写入 ──────────────────────────────────────────────────────────────────

    def record(self, model: str, op_type: str, image_category: str,
               score_delta: float, success: bool) -> None:
        """记录一次编辑结果。"""
        if not model or not op_type:
            return
        op_type = canonical_op_type(op_type)
        image_category = (image_category or "general").lower().strip()

        with self._lock:
            m = self._data.setdefault(model, {})
            o = m.setdefault(op_type, {})
            stats = o.setdefault(image_category, {
                "attempts": 0.0,
                "raw_attempts": 0,
                "successes": 0.0,
                "total_score_delta": 0.0,
                "last_updated": "",
            })

            # 指数衰减旧记录，同时保留整数 raw_attempts 避免 3 次采样被衰减卡在 2.85
            prev_att = float(stats.get("attempts", 0.0))
            stats["attempts"] = prev_att * _DECAY_FACTOR + 1.0
            stats["raw_attempts"] = int(stats.get("raw_attempts", int(round(prev_att)))) + 1
            succ_inc = 1.0 if success else 0.0
            stats["successes"] = float(stats.get("successes", 0.0)) * _DECAY_FACTOR + succ_inc
            stats["total_score_delta"] = (
                float(stats.get("total_score_delta", 0.0)) * _DECAY_FACTOR + float(score_delta)
            )
            stats["last_updated"] = datetime.now(timezone.utc).isoformat()

            self._dirty = True

    def record_rollback(self, model: str, op_type: str, image_category: str,
                        prior_score_delta: float = 0.0) -> None:
        """撤销一条因最终复审回滚而不再成立的成功记录。"""
        if not model or not op_type:
            return
        op_type = canonical_op_type(op_type)
        image_category = (image_category or "general").lower().strip()
        with self._lock:
            stats = self._data.get(model, {}).get(op_type, {}).get(image_category)
            if not isinstance(stats, dict):
                return
            stats["successes"] = max(0.0, float(stats.get("successes", 0.0)) - 1.0)
            stats["total_score_delta"] = (
                float(stats.get("total_score_delta", 0.0)) - float(prior_score_delta)
            )
            stats["last_updated"] = datetime.now(timezone.utc).isoformat()
            self._dirty = True

    def clear_in_memory(self) -> None:
        """清空内存中的统计（用于 memory.preset=off 的无记忆独立实验）。"""
        with self._lock:
            self._data.clear()
            self._dirty = False

    def save(self) -> None:
        if not self.save_path or not self._dirty:
            return
        with self._lock:
            try:
                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.save_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False))
                tmp.replace(self.save_path)
                self._dirty = False
                logger.debug(f"ModelPerformanceMemory saved to {self.save_path}")
            except Exception as e:
                logger.warning(f"ModelPerformanceMemory save failed: {e}")

    # ── 查询 ──────────────────────────────────────────────────────────────────

    def _lookup_stats_unlocked(
        self, model: str, op_type: str, image_category: str
    ) -> Optional[Dict[str, Any]]:
        raw_op = (op_type or "").lower().strip()
        canon_op = canonical_op_type(raw_op)
        cat = (image_category or "general").lower().strip()
        m = self._data.get(model, {})
        for op_key in (canon_op, raw_op) if canon_op != raw_op else (canon_op,):
            o = m.get(op_key)
            if not isinstance(o, dict):
                continue
            stats = o.get(cat) or o.get("general")
            if isinstance(stats, dict):
                return stats
        return None

    @staticmethod
    def _has_enough_samples(stats: Optional[Dict[str, Any]], min_samples: int) -> bool:
        if not isinstance(stats, dict):
            return False
        if "raw_attempts" in stats:
            return int(stats["raw_attempts"]) >= min_samples
        # Legacy JSON fallback: 3 decayed samples = 1 + 0.95 + 0.9025 = 2.8525
        decayed_threshold = sum(_DECAY_FACTOR ** i for i in range(max(0, min_samples))) - 1e-6
        return float(stats.get("attempts", 0.0)) >= decayed_threshold

    def get_success_rate(self, model: str, op_type: str,
                         image_category: str = "general",
                         min_samples: int = _MIN_SAMPLES) -> float:
        """
        返回该 (model, op_type, image_category) 组合的历史成功率 [0, 1]。
        样本不足时返回 _NEUTRAL_RATE（0.5）。
        """
        with self._lock:
            stats = self._lookup_stats_unlocked(model, op_type, image_category)
            if not self._has_enough_samples(stats, min_samples):
                return _NEUTRAL_RATE
            return min(1.0, float(stats["successes"]) / max(float(stats["attempts"]), 1e-6))

    def get_avg_score_delta(self, model: str, op_type: str,
                            image_category: str = "general") -> float:
        """返回平均得分提升量（已归一化），样本不足返回 0.0。"""
        with self._lock:
            stats = self._lookup_stats_unlocked(model, op_type, image_category)
            if not self._has_enough_samples(stats, _MIN_SAMPLES):
                return 0.0
            return float(stats["total_score_delta"]) / max(float(stats["attempts"]), 1e-6)

    def get_best_model_for(self, op_type: str, image_category: str = "general",
                           candidates: Optional[List[str]] = None) -> Optional[str]:
        """返回在该 (op_type, image_category) 场景下历史表现最好的模型名称。"""
        op_type = canonical_op_type(op_type)
        image_category = (image_category or "general").lower().strip()

        with self._lock:
            models = candidates if candidates is not None else list(self._data.keys())
            best_model, best_rate = None, -1.0
            for model in models:
                rate = self.get_success_rate(model, op_type, image_category,
                                             min_samples=1)
                if rate > best_rate:
                    best_rate = rate
                    best_model = model
        return best_model

    def get_model_strengths(self, model: str,
                            min_samples: int = _MIN_SAMPLES) -> Dict[str, float]:
        """
        返回指定模型在各 op_type 上的成功率 dict。
        用于向 Perceiver 汇报模型能力，指导指令生成。
        """
        with self._lock:
            op_map = self._data.get(model, {})
            result = {}
            for op_type, cat_map in op_map.items():
                # 汇总所有 image_category
                total_attempts = sum(s["attempts"] for s in cat_map.values())
                total_successes = sum(s["successes"] for s in cat_map.values())
                if total_attempts >= min_samples:
                    result[op_type] = min(1.0, total_successes / max(total_attempts, 1e-6))
            return result

    def get_failed_ops(self, model: str,
                       failure_threshold: float = 0.2,
                       min_samples: int = _MIN_SAMPLES) -> List[str]:
        """返回该模型成功率低于阈值的操作类型列表（用于 Perceiver 避免推荐）。"""
        strengths = self.get_model_strengths(model, min_samples=min_samples)
        return [op for op, rate in strengths.items() if rate < failure_threshold]

    def get_top_models_for(self, op_type: str, image_category: str = "general",
                           top_k: int = 3,
                           candidates: Optional[List[str]] = None) -> List[Tuple[str, float]]:
        """返回在该场景下成功率最高的 top_k 个模型及其成功率。"""
        op_type = (op_type or "").lower().strip()
        image_category = (image_category or "general").lower().strip()

        with self._lock:
            models = candidates if candidates is not None else list(self._data.keys())
            rated = [
                (m, self.get_success_rate(m, op_type, image_category, min_samples=1))
                for m in models
            ]
            rated.sort(key=lambda x: -x[1])
            return rated[:top_k]

    def format_for_perceiver(self, available_models: List[str],
                             op_types: Optional[List[str]] = None) -> str:
        """
        生成用于注入 Perceiver prompt 的 memory context 字符串。
        描述各模型的历史能力，帮助生成更好的指令。
        """
        if not available_models:
            return ""

        lines = ["[历史经验 - 各模型能力概况]"]
        for model in available_models:
            strengths = self.get_model_strengths(model, min_samples=2)
            if not strengths:
                continue
            # 只展示成功率高于 0.6 的操作
            good_ops = sorted(
                [(op, rate) for op, rate in strengths.items() if rate >= 0.6],
                key=lambda x: -x[1]
            )[:5]
            if good_ops:
                ops_str = ", ".join(f"{op}({rate:.0%})" for op, rate in good_ops)
                lines.append(f"  - {model}: 擅长 {ops_str}")

        if len(lines) == 1:
            return ""  # 没有足够数据
        return "\n".join(lines)

    # ── 内部 ──────────────────────────────────────────────────────────────────

    def _load(self) -> None:
        try:
            self._data = json.loads(self.save_path.read_text())
            logger.info(
                f"ModelPerformanceMemory loaded: {len(self._data)} models from {self.save_path}"
            )
        except Exception as e:
            logger.warning(f"ModelPerformanceMemory load failed: {e}")
            self._data = {}

    def stats_summary(self) -> Dict[str, Any]:
        """返回统计摘要，用于调试和日志。"""
        with self._lock:
            total_records = sum(
                len(cats)
                for ops in self._data.values()
                for cats in ops.values()
            )
            return {
                "models": list(self._data.keys()),
                "total_op_category_records": total_records,
                "save_path": str(self.save_path) if self.save_path else None,
            }
