"""
编排辅助 — Plan / Edit / Critic 节点与 M3 模块接线。

主流程仍在 ``agent.py``；本模块提供可复用的编排原语，便于与
``multi_agent.run_pipeline`` 对齐，并集中 Reflexion / 评分融合 / Edit Graph 逻辑。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .edit_graph import graph_to_steps, steps_to_graph, topo_order
from .multi_agent import (
    CriticAgent,
    EditorAgent,
    EditState,
    PlannerAgent,
    run_pipeline,
)

__all__ = [
    "reorder_steps_via_edit_graph",
    "blend_scalar_and_judge",
    "run_reflexion_rewrite",
    "build_plan_edit_critic_pipeline",
    "run_single_round_pipeline",
    "run_end_critic_score",
]

logger = logging.getLogger(__name__)


def reorder_steps_via_edit_graph(
    steps: List[Dict[str, Any]], *, enabled: bool = True
) -> List[Dict[str, Any]]:
    """按 Edit Graph 拓扑序重排规划步骤（默认可并行节点仍线性消费）。"""
    if not enabled or not steps or len(steps) < 2:
        return steps
    try:
        graph = steps_to_graph(steps)
        graph["nodes"] = topo_order(graph)
        return graph_to_steps(graph)
    except Exception as e:
        logger.warning("[orchestration] edit_graph reorder failed: %s", e)
        return steps


def blend_scalar_and_judge(
    detail: Dict[str, Any],
    *,
    judge_vote_weight: float = 0.35,
) -> float:
    """
    将标量 ``overall_score`` 与成对 instruction judge 分融合（verifier-split）。

    ``judge_vote_weight`` 为 0 时仅返回 overall。
    """
    overall = float(detail.get("overall_score", 0.0))
    w = max(0.0, min(1.0, float(judge_vote_weight)))
    if w <= 1e-9:
        return overall
    instr = detail.get("instruction_score")
    if instr is None:
        instr = detail.get("instruction_follow_score")
    if instr is None:
        return overall
    try:
        judge = float(instr)
    except (TypeError, ValueError):
        return overall
    return (1.0 - w) * overall + w * judge


def run_reflexion_rewrite(
    edit_planner: Any,
    *,
    prompt: str,
    gain_reason: str,
    user_prompt: Optional[str],
    failed_regions: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[str], Optional[List[Dict[str, Any]]]]:
    """Critic 未通过时调用 EditPlanner 改写（原 agent 内嵌逻辑抽取）。"""
    if edit_planner is None or not getattr(edit_planner, "is_available", lambda: False)():
        return None, failed_regions
    try:
        hint = edit_planner.rewrite_for_reflexion(
            prompt,
            gain_reason,
            user_prompt or "",
            failed_regions=failed_regions or [],
        )
        return hint, failed_regions
    except Exception as e:
        logger.warning("[orchestration] reflexion rewrite failed: %s", e)
        return None, failed_regions


def build_plan_edit_critic_pipeline(
    edit_planner: Any,
    instruction_generator: Any,
    hybrid_editor: Any,
    evaluator: Any,
    *,
    min_improvement: float = 0.0,
):
    """
    构造 Plan→Edit→Critic 线性管线（LangGraph 可用时返回编译图，否则返回 runner）。
    """
    planner_agent = PlannerAgent(edit_planner, instruction_generator)
    editor_agent = EditorAgent(hybrid_editor)
    critic_agent = CriticAgent(evaluator, threshold=min_improvement)
    return run_pipeline, planner_agent, editor_agent, critic_agent


def run_single_round_pipeline(
    image: Image.Image,
    user_goal: str,
    edit_planner: Any,
    instruction_generator: Any,
    hybrid_editor: Any,
    evaluator: Any,
    *,
    min_improvement: float = 0.0,
    max_rounds: int = 1,
) -> EditState:
    """对单张图跑一轮 Plan→Edit→Critic（调试用或 ``use_multi_agent_helpers``）。"""
    runner, pa, ea, ca = build_plan_edit_critic_pipeline(
        edit_planner,
        instruction_generator,
        hybrid_editor,
        evaluator,
        min_improvement=min_improvement,
    )
    state = EditState(image=image, user_goal=user_goal or "")
    return runner(state, pa, ea, ca, max_rounds=max_rounds, min_improvement=min_improvement)


def run_end_critic_score(
    evaluator: Any,
    *,
    before_image: Image.Image,
    after_image: Image.Image,
    user_goal: str,
    instruction: Optional[str] = None,
) -> Dict[str, Any]:
    """
    会话收尾 Critic：对最终图打分，仅用于 sidecar 元数据，不参与选优。

    返回 ``{"critic_score", "critique"}``；失败时字段为 None / 空串。
    """
    out: Dict[str, Any] = {"critic_score": None, "critique": ""}
    if evaluator is None or after_image is None:
        return out
    goal = (user_goal or "").strip()
    instr = (instruction or goal).strip()
    try:
        if hasattr(evaluator, "set_eval_pair"):
            evaluator.set_eval_pair(before_image, instr or goal)
    except Exception:
        pass
    try:
        if hasattr(evaluator, "set_reference") and instr:
            evaluator.set_reference(instr)
    except Exception:
        pass
    try:
        res = evaluator.score(
            after_image,
            before_image=before_image,
            instruction=instr or goal,
        )
    except TypeError:
        try:
            res = evaluator.score(after_image)
        except Exception as e:
            logger.warning("[orchestration] end critic score failed: %s", e)
            return out
    except Exception as e:
        logger.warning("[orchestration] end critic score failed: %s", e)
        return out

    if isinstance(res, dict):
        out["critic_score"] = float(res.get("overall_score", 0.0))
        out["critique"] = str(res.get("reasoning", "") or res.get("critique", "") or "")
    else:
        try:
            out["critic_score"] = float(res)
        except (TypeError, ValueError):
            pass
    return out
