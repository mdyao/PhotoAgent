"""Effective editor pool resolution (runtime / preflight shared)."""

import unittest

from photoagent.sub_agents.editor_pools import (
    attach_resolved_editors,
    resolve_editor_names,
    resolve_editor_profiles,
    simulation_pool_active,
)


def _cfg(
    *,
    use_mcts=False,
    exec_enabled=None,
    simple_enabled=None,
    exec_fallback="flux2",
    simple_fallback="flux2",
    extra_exec=None,
):
    exec_editors = [
        {"name": "flux2", "model_type": "local_diffusion", "api_config": {}},
        {"name": "nano_banana", "model_type": "nano_banana", "api_config": {}},
        {"name": "cv2", "model_type": "cv2", "api_config": {}},
    ]
    if extra_exec:
        exec_editors.extend(extra_exec)
    editor = {
        "exec_editors": exec_editors,
        "simple_editors": [
            {"name": "flux2", "model_type": "local_diffusion", "api_config": {}},
            {"name": "gemini_nano", "model_type": "gemini", "api_config": {}},
            {"name": "zimage_turbo", "model_type": "zimage", "api_config": {}},
        ],
        "exec_editor": {"fallback_editor": exec_fallback},
        "simple_editor": {"fallback_editor": simple_fallback},
    }
    if exec_enabled is not None:
        editor["exec_editor"]["enabled_editors"] = exec_enabled
    if simple_enabled is not None:
        editor["simple_editor"]["enabled_editors"] = simple_enabled
    return {
        "use_mcts": use_mcts,
        "editor": editor,
    }


class TestSimulationPoolActive(unittest.TestCase):
    def test_follows_mcts_flag(self):
        self.assertFalse(simulation_pool_active({"use_mcts": False}))
        self.assertTrue(simulation_pool_active({"use_mcts": True}))


class TestResolveEditorProfiles(unittest.TestCase):
    def test_filters_by_enabled(self):
        cfg = _cfg(exec_enabled=["flux2", "cv2"])
        names = resolve_editor_names(cfg, "exec")
        self.assertEqual(names, ["flux2", "cv2"])
        self.assertNotIn("nano_banana", names)

    def test_no_enabled_key_uses_all_profiles(self):
        cfg = _cfg()
        names = resolve_editor_names(cfg, "exec")
        self.assertEqual(names, ["flux2", "nano_banana", "cv2"])

    def test_fallback_auto_merged(self):
        cfg = _cfg(exec_enabled=["cv2"], exec_fallback="flux2")
        names = resolve_editor_names(cfg, "exec")
        self.assertEqual(names, ["cv2", "flux2"])

    def test_skips_enabled_without_profile(self):
        cfg = _cfg(exec_enabled=["flux2", "missing_model"])
        names = resolve_editor_names(cfg, "exec")
        self.assertEqual(names, ["flux2"])

    def test_simple_borrows_from_exec_catalog(self):
        cfg = _cfg(
            use_mcts=True,
            simple_enabled=["gemini_nano", "nano_banana"],
            simple_fallback="gemini_nano",
        )
        # nano_banana only in exec_editors of _cfg
        names = resolve_editor_names(cfg, "simple")
        self.assertEqual(names, ["gemini_nano", "nano_banana"])

    def test_mcts_raises_on_unresolved_simple_enabled(self):
        cfg = _cfg(
            use_mcts=True,
            simple_enabled=["gemini_nano", "totally_missing"],
            simple_fallback="gemini_nano",
        )
        with self.assertRaises(ValueError) as ctx:
            resolve_editor_profiles(cfg, "simple")
        self.assertIn("totally_missing", str(ctx.exception))

    def test_simple_phase_independent(self):
        cfg = _cfg(simple_enabled=["flux2", "gemini_nano"])
        names = resolve_editor_names(cfg, "simple")
        self.assertEqual(names, ["flux2", "gemini_nano"])
        self.assertNotIn("zimage_turbo", names)

    def test_profiles_are_copies(self):
        cfg = _cfg(exec_enabled=["flux2"])
        rows = resolve_editor_profiles(cfg, "exec")
        rows[0]["name"] = "mutated"
        again = resolve_editor_names(cfg, "exec")
        self.assertEqual(again, ["flux2"])


class TestAttachUsesResolvedPool(unittest.TestCase):
    def test_attach_filters_exec(self):
        cfg = _cfg(exec_enabled=["flux2", "cv2"])
        target: dict = {}
        attach_resolved_editors(cfg, target, "exec")
        self.assertEqual(
            [p["name"] for p in target["editors"]],
            ["flux2", "cv2"],
        )

    def test_simulation_inactive_skips_simple_preflight_phase(self):
        from photoagent.sub_agents.model_manifest import requirements_for_weights_check

        cfg = _cfg(
            use_mcts=False,
            exec_enabled=["flux2"],
            simple_enabled=["gemini_nano"],
        )
        # gemini_nano is API-only; presence of simple should not add local weights
        # when MCTS is off — assert simulation_pool_active gates the phase.
        self.assertFalse(simulation_pool_active(cfg))
        cfg["editor"]["simple_editors"] = [
            {
                "name": "gemini_nano",
                "model_type": "local_diffusion",
                "api_config": {
                    "model_id": "black-forest-labs/FLUX.1-Kontext-dev",
                },
            },
        ]
        cfg["editor"]["simple_editor"]["enabled_editors"] = ["gemini_nano"]
        ids = {r.id for r in requirements_for_weights_check(cfg)}
        self.assertNotIn("gemini_nano", ids)


class TestMergeEditorCatalog(unittest.TestCase):
    def test_loads_catalog_relative_to_config(self):
        import tempfile
        from pathlib import Path

        from photoagent.sub_agents.editor_pools import merge_editor_catalog_into_config

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            catalog = root / "editors_catalog.yaml"
            catalog.write_text(
                "exec_editors:\n"
                "  - name: flux2\n"
                "    model_type: local_diffusion\n"
                "    api_config: {}\n"
                "simple_editors:\n"
                "  - name: gemini_nano\n"
                "    model_type: gemini\n"
                "    api_config: {}\n"
                "icedit_editor:\n"
                "  clone_dir: third_party/ICEdit\n"
                "  num_steps: 28\n",
                encoding="utf-8",
            )
            main = root / "main.yaml"
            main.write_text("editor: {}\n", encoding="utf-8")
            cfg = {
                "editor": {
                    "catalog": "editors_catalog.yaml",
                    "exec_editor": {"enabled_editors": ["flux2"]},
                }
            }
            merge_editor_catalog_into_config(cfg, config_path=str(main))
            self.assertEqual(cfg["editor"]["exec_editors"][0]["name"], "flux2")
            self.assertEqual(cfg["editor"]["simple_editors"][0]["name"], "gemini_nano")
            self.assertEqual(cfg["editor"]["icedit_editor"]["num_steps"], 28)
            self.assertTrue(Path(cfg["editor"]["catalog"]).is_file())

    def test_inline_profiles_not_overwritten(self):
        import tempfile
        from pathlib import Path

        from photoagent.sub_agents.editor_pools import merge_editor_catalog_into_config

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "editors_catalog.yaml").write_text(
                "exec_editors:\n"
                "  - name: from_catalog\n"
                "    model_type: cv2\n"
                "icedit_editor:\n"
                "  num_steps: 28\n",
                encoding="utf-8",
            )
            main = root / "main.yaml"
            main.write_text("x: 1\n", encoding="utf-8")
            cfg = {
                "editor": {
                    "catalog": "editors_catalog.yaml",
                    "exec_editors": [
                        {"name": "inline", "model_type": "cv2", "api_config": {}}
                    ],
                    "icedit_editor": {"num_steps": 50},
                }
            }
            merge_editor_catalog_into_config(cfg, config_path=str(main))
            self.assertEqual(cfg["editor"]["exec_editors"][0]["name"], "inline")
            self.assertEqual(cfg["editor"]["icedit_editor"]["num_steps"], 50)


if __name__ == "__main__":
    unittest.main()
