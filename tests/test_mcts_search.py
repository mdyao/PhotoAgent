"""MCTS simulation tree, reward ranking, and pool isolation."""

import unittest

from PIL import Image

from photoagent.sub_agents.search import ImprovedMCTSSearcher, MCTSNode


class _SimpleEditor:
    def __init__(self):
        self.input_sizes = []

    def edit(self, image, action):
        self.input_sizes.append(image.size)
        value = min(255, image.getpixel((0, 0))[0] + int(action["value"]))
        return Image.new("RGB", image.size, (value, 0, 0))


class _SimpleEvaluator:
    def __init__(self):
        self.instructions = []

    def set_reference(self, instruction):
        self.instructions.append(instruction)

    def score(self, image, **_kwargs):
        return {"overall_score": image.getpixel((0, 0))[0] / 255.0}


def _actions():
    return [
        {"description": "low", "plan_idx": 0, "value": 20},
        {"description": "medium", "plan_idx": 1, "value": 80},
        {"description": "high", "plan_idx": 2, "value": 180},
    ]


class TestImprovedMCTSSearcher(unittest.TestCase):
    def test_requires_independent_simulation_components(self):
        with self.assertRaises(ValueError):
            ImprovedMCTSSearcher(None, _SimpleEvaluator())
        with self.assertRaises(ValueError):
            ImprovedMCTSSearcher(_SimpleEditor(), None)

    def test_reward_ranking_uses_simulated_image_score(self):
        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {
                "max_simulations": 3,
                "max_depth": 1,
                "simulation_max_size": 64,
            },
        )
        root = MCTSNode(Image.new("RGB", (256, 128), "black"))

        ranked = searcher.search_topk(root, _actions(), K=3)

        self.assertEqual(ranked[0]["description"], "high")
        self.assertGreaterEqual(
            ranked[0]["metadata"]["mcts"]["average_reward"],
            ranked[1]["metadata"]["mcts"]["average_reward"],
        )

    def test_builds_deeper_tree_with_remaining_ordered_actions(self):
        editor = _SimpleEditor()
        searcher = ImprovedMCTSSearcher(
            editor,
            _SimpleEvaluator(),
            {
                "max_simulations": 8,
                "max_depth": 3,
                "simulation_max_size": 64,
                "exploration_weight": 1.4,
                "enable_early_stopping": False,  # 禁用 early stopping 以确保建立深层树
                "enable_dynamic_params": False,  # 禁用动态参数以保持测试可控
            },
        )
        root = MCTSNode(Image.new("RGB", (256, 128), "black"))

        searcher.search_topk(root, _actions(), K=3)

        descendants = [
            grandchild
            for child in root.children
            for grandchild in child.children
        ]
        self.assertTrue(descendants)
        for grandchild in descendants:
            self.assertGreater(
                grandchild.action["plan_idx"],
                grandchild.parent.action["plan_idx"],
            )
        self.assertTrue(editor.input_sizes)
        self.assertTrue(all(max(size) <= 64 for size in editor.input_sizes))

    def test_returns_multi_step_planned_actions(self):
        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {
                "max_simulations": 8,
                "max_depth": 3,
                "simulation_max_size": 64,
                "enable_early_stopping": False,
                "enable_dynamic_params": False,
            },
        )
        root = MCTSNode(Image.new("RGB", (64, 32), "black"))
        ranked = searcher.search_topk(root, _actions(), K=1)
        path = ranked[0]["metadata"]["mcts"]["planned_actions"]
        self.assertGreaterEqual(len(path), 2)
        self.assertEqual(path[0]["description"], ranked[0]["description"])

    def test_skips_failed_sim_editor_metadata(self):
        class FlagEditor:
            def edit(self, image, action):
                action.setdefault("metadata", {})["edit_failed"] = True
                return image

        searcher = ImprovedMCTSSearcher(
            FlagEditor(),
            _SimpleEvaluator(),
            {
                "max_simulations": 6,
                "max_depth": 1,
                "simulation_max_size": 64,
                "enable_early_stopping": False,
                "enable_dynamic_params": False,
            },
        )
        root = MCTSNode(Image.new("RGB", (32, 32), "black"))
        out = searcher.search_topk(root, _actions(), K=2)
        self.assertEqual(out, [])

    def test_plan_nodes_keep_multi_step_path(self):
        from photoagent.agent import SimpleImageEditingAgent

        actions = [{
            "description": "crop",
            "metadata": {
                "mcts": {
                    "average_reward": 0.5,
                    "visits": 3,
                    "planned_actions": [
                        {"description": "crop", "operation_type": "composition"},
                        {"description": "light", "operation_type": "illumination_change"},
                    ],
                }
            },
        }]
        nodes = SimpleImageEditingAgent._plan_nodes_from_mcts_actions(
            Image.new("RGB", (8, 8), "black"),
            actions,
        )
        path = SimpleImageEditingAgent._actions_from_plan(nodes[0])
        self.assertEqual(
            [a["operation_type"] for a in path],
            ["composition", "illumination_change"],
        )

    def test_simulation_resize_keeps_aspect_ratio(self):
        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {"simulation_max_size": 512},
        )
        image = Image.new("RGB", (1600, 800), "black")
        resized = searcher._resize_for_simulation(image)
        self.assertEqual(resized.size, (512, 256))
        self.assertAlmostEqual(
            resized.width / resized.height,
            image.width / image.height,
            places=5,
        )

    def test_simulation_scale_is_proportional(self):
        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {"simulation_scale": 0.25, "simulation_max_size": 9999},
        )
        image = Image.new("RGB", (800, 400), "black")
        resized = searcher._resize_for_simulation(image)
        self.assertEqual(resized.size, (200, 100))

    def test_dynamic_params_by_resolution(self):
        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {
                "max_simulations": 20,
                "max_depth": 3,
                "enable_dynamic_params": True,
            },
        )
        self.assertEqual(
            searcher._adjust_params_by_complexity(Image.new("RGB", (400, 300))),
            (10, 2),
        )
        self.assertEqual(
            searcher._adjust_params_by_complexity(Image.new("RGB", (1024, 768))),
            (20, 3),
        )
        self.assertEqual(
            searcher._adjust_params_by_complexity(Image.new("RGB", (2048, 1536))),
            (24, 3),
        )
        # 默认关闭动态参数
        off = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {"max_simulations": 20, "max_depth": 3},
        )
        self.assertFalse(off.enable_dynamic_params)
        self.assertEqual(
            off._adjust_params_by_complexity(Image.new("RGB", (400, 300))),
            (20, 3),
        )

    def test_early_stop_requires_visits_and_tight_gap(self):
        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {
                "early_stop_threshold": 0.008,
                "early_stop_relative_gap": 0.01,
                "early_stop_min_child_visits": 3,
            },
        )
        root = MCTSNode(Image.new("RGB", (8, 8), "black"))
        low = MCTSNode(
            Image.new("RGB", (8, 8), (10, 0, 0)),
            parent=root,
            action={"description": "low", "plan_idx": 0},
            depth=1,
        )
        high = MCTSNode(
            Image.new("RGB", (8, 8), (20, 0, 0)),
            parent=root,
            action={"description": "high", "plan_idx": 1},
            depth=1,
        )
        root.children = [low, high]

        # 分数接近但 visits 不足 → 不停
        low.visits, high.visits = 2, 2
        low.total_reward, high.total_reward = 1.0, 1.002
        stop, _ = searcher._should_early_stop(root, K=2)
        self.assertFalse(stop)

        # visits 够但极差过大 → 不停
        low.visits, high.visits = 5, 5
        low.total_reward, high.total_reward = 2.0, 2.5  # avg 0.4 vs 0.5
        stop, _ = searcher._should_early_stop(root, K=2)
        self.assertFalse(stop)

        # visits 够且极差/相对间隙都很小 → 停
        low.total_reward, high.total_reward = 2.5, 2.501
        stop, reason = searcher._should_early_stop(root, K=2)
        self.assertTrue(stop)
        self.assertIn("收敛", reason)

    def test_early_stopping_on_converged_rewards(self):
        class FlatEvaluator:
            def set_reference(self, instruction):
                return None

            def score(self, image, **_kwargs):
                return {"overall_score": 0.5}

        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            FlatEvaluator(),
            {
                "max_simulations": 20,
                "max_depth": 1,
                "simulation_max_size": 64,
                "enable_early_stopping": True,
                "early_stop_threshold": 0.008,
                "early_stop_relative_gap": 0.01,
                "early_stop_min_simulations": 10,
                "early_stop_min_child_visits": 3,
                "enable_dynamic_params": False,
            },
        )
        root = MCTSNode(Image.new("RGB", (128, 128), "black"))
        actions = [
            {"description": f"a{i}", "plan_idx": i, "value": 0} for i in range(5)
        ]
        out = searcher.search_topk(root, actions, K=2)
        timing = searcher.mcts_timing
        self.assertTrue(out)
        self.assertTrue(timing.get("early_stopped"))
        self.assertGreaterEqual(timing.get("actual_simulations"), 10)
        self.assertLess(timing.get("actual_simulations"), 20)

    def test_no_early_stop_when_rewards_diverge(self):
        searcher = ImprovedMCTSSearcher(
            _SimpleEditor(),
            _SimpleEvaluator(),
            {
                "max_simulations": 16,
                "max_depth": 1,
                "simulation_max_size": 64,
                "enable_early_stopping": True,
                "early_stop_threshold": 0.008,
                "early_stop_relative_gap": 0.01,
                "early_stop_min_simulations": 10,
                "early_stop_min_child_visits": 3,
                "enable_dynamic_params": False,
            },
        )
        root = MCTSNode(Image.new("RGB", (128, 128), "black"))
        out = searcher.search_topk(root, _actions(), K=2)
        timing = searcher.mcts_timing
        self.assertTrue(out)
        # low/medium/high 分差大，不应因「收敛」提前停满预算
        self.assertFalse(timing.get("early_stopped"))
        self.assertEqual(timing.get("actual_simulations"), 16)


if __name__ == "__main__":
    unittest.main()
