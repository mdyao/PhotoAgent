"""Agent._steps_to_candidate_actions：难度字段传播（__new__，避免完整初始化）."""

import sys
import unittest
from unittest.mock import MagicMock

from PIL import Image

# agent → evaluation 会拉 clip/imscore；测试前注入桩模块
for _mod in (
    "clip",
    "open_clip",
    "imscore",
    "imscore.aesthetic",
    "imscore.aesthetic.model",
    "imscore.imreward",
    "imscore.imreward.model",
):
    sys.modules.setdefault(_mod, MagicMock())

from photoagent.agent import SimpleImageEditingAgent  # noqa: E402
from photoagent.sub_agents.search import MCTSNode  # noqa: E402


class TestPipelineSteps(unittest.TestCase):
    def _minimal_agent(self) -> SimpleImageEditingAgent:
        agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
        agent.config = {"perceiver": {"max_candidate_actions": 10}}
        agent._reflexion_mask = None
        agent._tt_difficulty = None
        agent._current_image_analysis = {}
        agent._current_image_category = "general"
        return agent

    def test_steps_propagate_per_step_difficulty(self):
        agent = self._minimal_agent()
        steps = [
            {
                "prompt": "warm the tones",
                "operation_type": "color_grade",
                "difficulty": "medium",
            },
            {
                "prompt": "sharpen face",
                "operation_type": "face_enhance",
                "difficulty": "hard",
            },
        ]
        matched = agent._steps_to_candidate_actions(steps, source="test")
        self.assertEqual(len(matched), 2)
        self.assertEqual(matched[0]["difficulty"], "medium")
        self.assertEqual(matched[1]["difficulty"], "hard")

    def test_session_difficulty_in_image_analysis(self):
        agent = self._minimal_agent()
        steps = [
            {
                "prompt": "global relight",
                "operation_type": "global_edit",
                "difficulty": "hard",
            },
            {"prompt": "local fix", "operation_type": "local_retouch"},
        ]
        matched = agent._steps_to_candidate_actions(steps, source="test")
        self.assertEqual(matched[0]["difficulty"], "hard")
        # 无 per-step difficulty 时继承首步 session_diff
        self.assertEqual(matched[1]["difficulty"], "hard")
        self.assertEqual(agent._current_image_analysis.get("difficulty"), "hard")

    def test_invalid_difficulty_falls_back_to_simple(self):
        agent = self._minimal_agent()
        steps = [{"prompt": "tweak", "difficulty": "extreme"}]
        matched = agent._steps_to_candidate_actions(steps, source="test")
        self.assertEqual(matched[0]["difficulty"], "simple")

    def test_prerank_plan_does_not_execute_editor(self):
        agent = self._minimal_agent()
        agent.planner = MagicMock()
        actions = [{"prompt": "first"}, {"prompt": "second"}]
        agent.planner.rank_actions.return_value = list(reversed(actions))
        image = Image.new("RGB", (2, 2), "black")

        plans = agent._plan_candidates(
            image,
            actions,
            top_k=1,
            base_score=0.0,
            use_mcts=False,
        )

        self.assertEqual([plan.action for plan in plans], [actions[1]])
        self.assertIs(plans[0].state_image, image)

    def test_execute_uses_exec_result_not_mcts_simulation_image(self):
        agent = self._minimal_agent()
        agent.config["max_parallel_edits"] = 1
        agent.editor = MagicMock()
        agent.editor.registry = None
        current = Image.new("RGB", (2, 2), "black")
        simulated = Image.new("RGB", (2, 2), "red")
        action = {
            "prompt": "make it green",
            "metadata": {"selected_editor": "simple_simulator"},
        }
        simulated_plan = MCTSNode(simulated, action=action, depth=1)
        calls = []

        def execute(image, selected_action):
            calls.append((image, selected_action))
            self.assertNotIn("selected_editor", selected_action["metadata"])
            selected_action["metadata"]["selected_editor"] = "exec_editor"
            return Image.new("RGB", image.size, "green")

        agent._run_editor_with_orchestration = execute
        executed = agent._execute_planned_candidates(current, [simulated_plan])

        self.assertEqual(len(executed), 1)
        self.assertIs(calls[0][0], current)
        self.assertIsNot(calls[0][1], action)
        self.assertEqual(
            action["metadata"]["selected_editor"], "simple_simulator"
        )
        self.assertEqual(
            executed[0].action["metadata"]["selected_editor"], "exec_editor"
        )
        self.assertEqual(executed[0].state_image.getpixel((0, 0)), (0, 128, 0))
        self.assertEqual(executed[0].planned_actions, [calls[0][1]])


if __name__ == "__main__":
    unittest.main()
