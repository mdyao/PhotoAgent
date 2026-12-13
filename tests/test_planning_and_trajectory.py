"""API planning, bounded recovery and public decision reporting."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from photoagent.agent import SimpleImageEditingAgent
from photoagent.cli import _report_edit
from photoagent.config_loader import load_agent_config_file
from photoagent.result_serialization import build_repro_sidecar_meta
from photoagent.service import PhotoAgentService
from photoagent.sub_agents.hybrid_editor import HybridImageEditor
from photoagent.sub_agents.instruction import VLMInstructionGenerator
from photoagent.types import EditRequest


def planning_agent():
    agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
    agent.config = {"serial_beautify_plan": False}
    agent._session_gear = "standard"
    agent._raw_goal = "Keep colors neutral"
    agent.planner = VLMInstructionGenerator.__new__(VLMInstructionGenerator)
    agent.editor = HybridImageEditor({
        "editors": [
            {"name": "cv2", "model_type": "cv2"},
            {"name": "geom_crop", "model_type": "geom_crop"},
            {"name": "blocked", "model_type": "openai_image"},
        ],
        "fallback_editor": "cv2",
    })
    agent.editor.session_blocked_editors = ["blocked"]
    return agent


@pytest.mark.parametrize("failure", ["exception", "noop", "flag", "both_fail"])
def test_prerank_and_recovery_use_next_feasible_category_once(failure):
    agent = planning_agent()
    img = Image.new("RGB", (20, 20), "white")
    actions = [
        {"instruction_type": op, "description": op}
        for op in ("object_remove", "brightness", "crop", "composition", "contrast")
    ]
    pool, caps = agent._feasible_actions(actions)
    assert pool == actions[1:]
    assert set(caps) == {"geom_crop", "cv2"}
    rank = Mock(return_value="[3,2,4,1]")
    agent.planner._generate_text_with_backend = rank
    plans = agent._plan_candidates(
        img, pool, 1, 0.5, use_mcts=False, completed=["sharpness"], capabilities=caps,
    )
    prompt = rank.call_args.args[1]
    for value in ("Keep colors neutral", "standard", "sharpness", "cv2", "geom_crop"):
        assert value in prompt
    assert "blocked" not in prompt and "object_remove" not in prompt
    calls = []

    def edit(before, action):
        calls.append(action["instruction_type"])
        assert before is img
        if len(calls) == 1 or failure == "both_fail":
            if failure == "exception":
                raise RuntimeError("failed")
            if failure == "flag":
                action["metadata"]["edit_failed"] = True
                return Image.new("RGB", before.size, "red")
            return img.copy()
        return Image.new("RGB", before.size, "gray")

    agent._run_editor_with_orchestration = edit
    result = agent._execute_planned_candidates(img, plans, round_num=1)
    assert calls == ["composition", "contrast"]
    assert len(result) == int(failure != "both_fail")
    assert rank.call_count == 1


def test_no_backup_after_success_or_when_category_is_identical():
    agent = planning_agent()
    img = Image.new("RGB", (20, 20))
    pool = [{"instruction_type": op} for op in ("crop", "layout_adjust", "brightness")]
    agent.planner._generate_text_with_backend = Mock(return_value="[1,2,3]")
    agent._run_editor_with_orchestration = Mock(return_value=Image.new("RGB", img.size, "red"))
    plans = agent._plan_candidates(img, pool, 1, 0.5, use_mcts=False)
    assert len(agent._execute_planned_candidates(img, plans)) == 1
    assert agent._run_editor_with_orchestration.call_count == 1
    plans = agent._plan_candidates(img, pool[:2], 1, 0.5, use_mcts=False)
    agent._run_editor_with_orchestration.return_value = img
    assert not agent._execute_planned_candidates(img, plans)
    assert agent._run_editor_with_orchestration.call_count == 2
    agent._session_editor_blacklist = {"cv2"}
    assert agent._feasible_actions(pool)[0] == pool[:2]


def test_preset_inheritance_and_critic_default():
    api = load_agent_config_file("api")
    social = load_agent_config_file("retouch")
    assert api["retouch"] == {
        "enable": True, "style": "none", "use_scene_recipes": False, "holistic_gears": [],
    }
    assert social["retouch"]["use_scene_recipes"]
    assert social["retouch"]["holistic_gears"] == ["standard", "vivid", "bold"]
    assert social["retouch"]["style"] == "auto"
    assert social["retouch"]["holistic_editors"]
    for cfg in (api, social):
        assert not cfg["orchestration"]["use_end_critic_sidecar"]
        assert cfg["evaluator"]["decision"] == "pairwise"
        assert cfg["max_edit_rounds"] >= 2


@pytest.mark.parametrize("preset,style,pick,holistic", [
    ("api", None, False, False), ("api", "auto", True, False),
    ("api", "warm_film", False, False), ("retouch", None, True, True),
])
def test_style_and_scene_opt_in(tmp_path, preset, style, pick, holistic):
    src = tmp_path / "in.png"
    Image.new("RGB", (32, 20)).save(src)
    agent = SimpleNamespace(config=load_agent_config_file(preset), evaluator=Mock())

    def edit(**kwargs):
        assert "never crop people" in kwargs["user_prompt"]
        assert agent._session_raw_prompt == "Fix shadows"
        assert not SimpleImageEditingAgent._user_requests_crop(agent._session_raw_prompt)
        return {"success": True, "edits_applied": 1}

    agent.edit_image_with_instructions = Mock(side_effect=edit)
    with (
        patch("photoagent.retouch.load_scenes", return_value={"test": {"prompt": "RECIPE"}}),
        patch("photoagent.retouch.choose_scene_and_style",
              return_value=("test", "warm_film")) as select,
        patch("photoagent.retouch.holistic_pass", return_value=(None, [])) as run_h,
    ):
        result = PhotoAgentService(agent=agent).edit(
            EditRequest(str(src), str(tmp_path / "edit.png"), prompt="Fix shadows", style=style)
        )
    prompt = agent.edit_image_with_instructions.call_args.kwargs["user_prompt"]
    assert ("RECIPE" in prompt) == holistic
    assert ("Color style: warm film" in prompt) == (pick or style == "warm_film")
    assert select.call_count == int(pick)
    assert run_h.call_count == int(holistic)
    assert result.style == ("warm_film" if pick or style else "none")


def test_sidecar_decisions_are_ordered_and_prompt_free():
    rows = [
        {"round": 1, "op": "contrast", "editor": "cv2", "gain": 0.02, "accepted": True},
        {"round": 2, "op": "color_grade", "editor": "cv2", "gain": 0.01, "accepted": True},
        {"round": 3, "op": "private words", "editor": "https://invalid", "gain": -0.1},
    ]
    side = build_repro_sidecar_meta(
        config={}, config_path=None, user_prompt="secret", initial_score=0.5, final_score=0.52,
        edit_history=[{"round": 1, "editor_tool": "cv2"}], edit_summary={"rounds": rows},
    )
    steps = side["trajectory"]
    assert [s["status"] for s in steps] == ["kept", "reverted", "rejected"]
    assert steps[0] == dict(round=1, op="contrast", tool="cv2", status="kept", gain=0.02)
    assert steps[-1]["op"] == steps[-1]["tool"] == "unknown"
    assert "secret" not in json.dumps(steps)


def test_result_cli_and_sidecar_include_both_gear_attempts(tmp_path, capsys):
    side = tmp_path / "out.photoagent.json"
    agent = SimpleNamespace(config=load_agent_config_file("api"))

    def run(**kwargs):
        kept = agent._session_gear == "light"
        rounds = [{"round": 1, "op": "brightness", "accepted": kept, "editor": "cv2",
                   "gain": 0.033 if kept else -0.02, "chosen_prompt": "secret"}]
        if kept:
            rounds.append(dict(rounds[0], round=2, op="contrast", gain=0.067))
        data = {"edit_summary": {"rounds": rounds}}
        side.write_text(json.dumps(data))
        return dict(data, success=True, edits_applied=2 if kept else 0)

    agent.edit_image_with_instructions = run
    result = PhotoAgentService(agent=agent).edit(EditRequest("in.png", str(tmp_path / "out.png")))
    assert result.trajectory == result.to_dict()["trajectory"]
    assert result.trajectory == json.loads(side.read_text())["trajectory"]
    assert [s["status"] for s in result.trajectory] == ["rejected", "kept", "kept"]
    assert result.trajectory[1]["fallback_gear"] == "light"
    assert _report_edit(result, None) == 0
    output = capsys.readouterr().out
    assert "Trajectory: R1 brightness (cv2) -0.020 [rejected]" in output
    assert (
        "light R1 brightness (cv2) +0.033 [kept] -> light R2 contrast (cv2) +0.067 [kept]"
        in output
    )
    assert "secret" not in output
