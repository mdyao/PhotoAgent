"""Edit graph 拓扑序与还原."""

import unittest

from photoagent.sub_agents.edit_graph import graph_to_steps, steps_to_graph, topo_order


class TestEditGraph(unittest.TestCase):
    def test_linear_topo_order(self):
        steps = [
            {"prompt": "step a", "operation_type": "semantic_edit"},
            {"prompt": "step b", "operation_type": "color_grade"},
        ]
        graph = steps_to_graph(steps)
        ordered = topo_order(graph)
        self.assertEqual(len(ordered), 2)
        restored = graph_to_steps(graph)
        self.assertEqual(len(restored), 2)
        self.assertIn("prompt", restored[0])


if __name__ == "__main__":
    unittest.main()
