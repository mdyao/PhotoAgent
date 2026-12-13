"""Dynamic CUDA role planning for perceiver / editor / bagel / evaluator."""

import unittest

from photoagent.sub_agents.device_planner import (
    apply_device_plan,
    plan_devices,
    resolve_device_value,
)


class TestPlanDevices(unittest.TestCase):
    def test_zero_gpu_uses_cpu(self):
        plan = plan_devices(0)
        self.assertEqual(plan["perceiver"], "cpu")
        self.assertEqual(plan["editor"], "cpu")
        self.assertEqual(plan["editor_b"], "cpu")
        self.assertEqual(plan["bagel"], "cpu")
        self.assertEqual(plan["evaluator"], "cpu")

    def test_one_gpu_shares(self):
        plan = plan_devices(1)
        self.assertEqual(plan, {
            "perceiver": "cuda:0",
            "editor": "cuda:0",
            "editor_b": "cuda:0",
            "bagel": "cuda:0",
            "evaluator": "cuda:0",
        })

    def test_two_gpu_keeps_vlm_alone(self):
        plan = plan_devices(2)
        self.assertEqual(plan["perceiver"], "cuda:0")
        self.assertEqual(plan["editor"], "cuda:1")
        self.assertEqual(plan["editor_b"], "cuda:1")
        self.assertEqual(plan["bagel"], "cuda:1")
        self.assertEqual(plan["evaluator"], "cuda:1")

    def test_three_gpu_splits_flux_families(self):
        plan = plan_devices(3)
        self.assertEqual(plan["perceiver"], "cuda:0")
        self.assertEqual(plan["editor"], "cuda:1")
        self.assertEqual(plan["editor_b"], "cuda:2")
        self.assertEqual(plan["bagel"], "cuda:2")
        self.assertEqual(plan["evaluator"], "cuda:2")

    def test_four_gpu_gives_flux2_own_card(self):
        plan = plan_devices(4)
        self.assertEqual(plan["perceiver"], "cuda:0")
        self.assertEqual(plan["editor"], "cuda:1")
        self.assertEqual(plan["editor_b"], "cuda:2")
        self.assertEqual(plan["bagel"], "cuda:3")
        self.assertEqual(plan["evaluator"], "cuda:3")

    def test_five_gpu_isolates_evaluator(self):
        plan = plan_devices(5)
        self.assertEqual(plan["perceiver"], "cuda:0")
        self.assertEqual(plan["editor"], "cuda:1")
        self.assertEqual(plan["editor_b"], "cuda:2")
        self.assertEqual(plan["bagel"], "cuda:3")
        self.assertEqual(plan["evaluator"], "cuda:4")

    def test_overrides_clamp_to_visible(self):
        plan = plan_devices(2, overrides={"bagel": "cuda:7"})
        self.assertEqual(plan["bagel"], "cuda:1")


class TestApplyDevicePlan(unittest.TestCase):
    def test_rewrites_auto_tags(self):
        cfg = {
            "devices": {"auto": True},
            "perceiver": {"device": "auto:perceiver"},
            "evaluator": {
                "device": "auto:evaluator",
                "simple_evaluator": {"device": "auto:evaluator"},
            },
            "editor": {
                "exec_editors": [
                    {
                        "name": "flux2",
                        "model_type": "local_diffusion",
                        "api_config": {"device": "auto:editor_b"},
                    },
                    {
                        "name": "bagel",
                        "model_type": "bagel",
                        "api_config": {"device": "auto:bagel"},
                    },
                ],
                "flux2_editor": {"device": "auto:editor_b"},
                "bagel_editor": {"device": "auto:bagel"},
                "layered_editor": {
                    "grounded_sam": {"device": "auto:editor"},
                },
            },
        }
        plan = apply_device_plan(cfg, n_gpu=4)
        self.assertEqual(cfg["perceiver"]["device"], "cuda:0")
        self.assertEqual(cfg["evaluator"]["device"], "cuda:3")
        self.assertEqual(cfg["evaluator"]["simple_evaluator"]["device"], "cuda:3")
        self.assertEqual(cfg["editor"]["exec_editors"][0]["api_config"]["device"], "cuda:2")
        self.assertEqual(cfg["editor"]["exec_editors"][1]["api_config"]["device"], "cuda:3")
        self.assertEqual(cfg["editor"]["flux2_editor"]["device"], "cuda:2")
        self.assertEqual(cfg["editor"]["bagel_editor"]["device"], "cuda:3")
        self.assertEqual(cfg["_resolved_devices"], plan)

    def test_injects_evaluator_device_when_missing(self):
        cfg = {
            "devices": {"auto": True},
            "evaluator": {"type": "combined"},
        }
        apply_device_plan(cfg, n_gpu=2)
        self.assertEqual(cfg["evaluator"]["device"], "cuda:1")

    def test_absolute_device_kept_unless_force_auto(self):
        cfg = {
            "devices": {"auto": True},
            "perceiver": {"device": "cuda:0"},
            "editor": {"flux2_editor": {"device": "cuda:3"}},
        }
        apply_device_plan(cfg, n_gpu=2)
        self.assertEqual(cfg["perceiver"]["device"], "cuda:0")
        self.assertEqual(cfg["editor"]["flux2_editor"]["device"], "cuda:3")

        cfg["devices"]["force_auto"] = True
        apply_device_plan(cfg, n_gpu=2)
        self.assertEqual(cfg["editor"]["flux2_editor"]["device"], "cuda:1")

        apply_device_plan(cfg, n_gpu=4)
        self.assertEqual(cfg["editor"]["flux2_editor"]["device"], "cuda:2")

    def test_auto_disabled(self):
        cfg = {
            "devices": {"auto": False},
            "perceiver": {"device": "auto:perceiver"},
        }
        plan = apply_device_plan(cfg, n_gpu=2)
        self.assertEqual(plan, {})
        self.assertEqual(cfg["perceiver"]["device"], "auto:perceiver")


class TestResolveDeviceValue(unittest.TestCase):
    def test_aliases(self):
        plan = {
            "perceiver": "cuda:0",
            "editor": "cuda:1",
            "editor_b": "cuda:2",
            "bagel": "cuda:3",
            "evaluator": "cuda:4",
        }
        self.assertEqual(resolve_device_value("auto", plan, default_role="editor"), "cuda:1")
        self.assertEqual(resolve_device_value("auto:editor_b", plan), "cuda:2")
        self.assertEqual(resolve_device_value("auto:flux2", plan), "cuda:2")
        self.assertEqual(resolve_device_value("auto:bagel", plan), "cuda:3")
        self.assertEqual(resolve_device_value("auto:evaluator", plan), "cuda:4")
        self.assertEqual(
            resolve_device_value(
                "auto:editor", plan, default_role="editor_b"
            ),
            "cuda:2",
        )


if __name__ == "__main__":
    unittest.main()
