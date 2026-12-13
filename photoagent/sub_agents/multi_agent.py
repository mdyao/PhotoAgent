"""
Multi-agent skeleton: PlannerAgent / EditorAgent / CriticAgent.

P2 阶段的最小可运行骨架；如果安装了 ``langgraph``，``build_graph`` 会构造
StateGraph，否则退化为线性 ``run_pipeline`` 函数。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# State / Agents
# ----------------------------------------------------------------------------

@dataclass
class EditState:
    image: Image.Image
    user_goal: str
    strategy: str = ""
    actions: List[Dict[str, Any]] = field(default_factory=list)
    edited: Optional[Image.Image] = None
    score: Optional[float] = None
    critique: str = ""
    rounds: int = 0


class PlannerAgent:
    def __init__(self, planner: Any, instruction_generator: Any):
        self.planner = planner
        self.instruction_generator = instruction_generator

    def __call__(self, state: EditState) -> EditState:
        if self.planner is not None and getattr(self.planner, "is_available", lambda: False)():
            try:
                state.strategy = self.planner.plan_strategy(state.user_goal) or ""
            except Exception as e:
                logger.debug(f"[PlannerAgent] strategy failed: {e}")
        if hasattr(self.instruction_generator, "plan_atomic_steps"):
            steps = self.instruction_generator.plan_atomic_steps(
                state.image, state.user_goal, extra_context=state.strategy
            )
            state.actions = steps if isinstance(steps, list) else []
        return state


class EditorAgent:
    def __init__(self, hybrid_editor: Any):
        self.hybrid_editor = hybrid_editor

    def __call__(self, state: EditState) -> EditState:
        img = state.image
        for act in state.actions:
            try:
                img = self.hybrid_editor.edit(img, act)
            except Exception as e:
                logger.warning(f"[EditorAgent] step failed: {e}")
        state.edited = img
        return state


class CriticAgent:
    def __init__(self, evaluator: Any, threshold: float = 0.0):
        self.evaluator = evaluator
        self.threshold = threshold

    def __call__(self, state: EditState) -> EditState:
        if state.edited is None:
            return state
        try:
            self.evaluator.set_eval_pair(state.image, state.user_goal)
        except Exception:
            pass
        try:
            res = self.evaluator.score(
                state.edited, before_image=state.image, instruction=state.user_goal
            )
        except TypeError:
            res = self.evaluator.score(state.edited)
        if isinstance(res, dict):
            state.score = float(res.get("overall_score", 0.0))
            state.critique = str(res.get("reasoning", "")) or ""
        else:
            state.score = float(res)
        return state


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------

def run_pipeline(
    state: EditState,
    planner: PlannerAgent,
    editor: EditorAgent,
    critic: CriticAgent,
    *,
    max_rounds: int = 1,
    min_improvement: float = 0.0,
    on_round: Optional[Callable[[EditState], None]] = None,
) -> EditState:
    """线性顺序执行 Plan→Edit→Critic，支持 ``max_rounds`` 次重试。"""
    base_score: Optional[float] = None
    for r in range(max_rounds):
        state.rounds = r + 1
        state = planner(state)
        state = editor(state)
        state = critic(state)
        if on_round is not None:
            try:
                on_round(state)
            except Exception:
                pass
        if state.score is None:
            break
        if base_score is None:
            base_score = state.score
        elif state.score - base_score >= min_improvement:
            break
        if state.edited is not None:
            state.image = state.edited
    return state


def build_graph(
    planner: PlannerAgent,
    editor: EditorAgent,
    critic: CriticAgent,
):
    """若 ``langgraph`` 可用则构造 StateGraph，否则返回 ``run_pipeline`` 闭包。"""
    try:
        from langgraph.graph import END, StateGraph
    except ImportError:
        logger.info("[multi_agent] 未安装 langgraph，使用线性 run_pipeline 回退")

        def _runner(state: EditState, **kw):
            return run_pipeline(state, planner, editor, critic, **kw)

        return _runner

    g = StateGraph(EditState)
    g.add_node("planner", planner)
    g.add_node("editor", editor)
    g.add_node("critic", critic)
    g.set_entry_point("planner")
    g.add_edge("planner", "editor")
    g.add_edge("editor", "critic")
    g.add_edge("critic", END)
    return g.compile()
