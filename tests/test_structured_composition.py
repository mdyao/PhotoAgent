"""Exercise geometry on generated pixels only, without hosted or learned models."""

import pytest
from PIL import Image

from photoagent.agent import SimpleImageEditingAgent
from photoagent.sub_agents.execution import GeometricCropEditor
from photoagent.sub_agents.hybrid_editor import HybridImageEditor, _action_declares_layout
from photoagent.sub_agents.instruction import VLMInstructionGenerator


def test_recompose_is_layout_not_pose_through_planning_and_routing():
    step = {"prompt": "Recompose the tilted horizon", "instruction_type": "composition",
            "parameters": {"rotate_deg": 3}, "crop_box": [0.1, 0.1, 0.9, 0.9]}
    gen = VLMInstructionGenerator
    assert not gen._history_has_accepted_pose([step])
    assert gen._history_has_accepted_pose([{"prompt": "Improve the pose"}])
    plan = gen._enrich_plan_steps([step], gear="standard")
    comp = next(s for s in plan if s["prompt"] == step["prompt"])
    assert comp["metadata"]["preferred_editor"] == "geom_crop"
    agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
    agent.config = {"perceiver": {}}
    agent._reflexion_mask = None
    action, = agent._steps_to_candidate_actions([comp], source="test")
    assert agent._action_is_crop(action)
    assert _action_declares_layout(action, "composition")
    img = Image.new("RGB", (200, 160), "white")
    GeometricCropEditor().edit(img, action)
    crop = action["metadata"]["geom_crop"]
    assert crop["rotate_deg"] == 3
    assert crop["box"] == [20, 16, 180, 144]


@pytest.mark.parametrize("prompt,expected", [
    ("Crop again", True), ("reframe", True), ("裁剪一下", True),
    ("uncropped", False), ("microprocessor", False), ("", False),
])
def test_crop_request_word_boundaries(prompt, expected):
    assert SimpleImageEditingAgent._user_requests_crop(prompt) is expected


@pytest.mark.parametrize("location", ["action", "metadata", "parameters", "nested"])
def test_normalized_crop_matches_source_pixels(location):
    img = Image.linear_gradient("L").resize((200, 100)).convert("RGB")
    params = {"crop_box": [0.1, 0.2, 0.8, 0.9], "keep_box": [0.2, 0.4, 0.6, 0.6]}
    action = {"action": params, "metadata": {"metadata": params},
              "parameters": {"parameters": params},
              "nested": {"metadata": {"parameters": params}}}[location]
    out = GeometricCropEditor().edit(img, action)
    expected = img.crop((20, 20, 160, 90))
    assert out.size == expected.size and out.tobytes() == expected.tobytes()


@pytest.mark.parametrize("size", [(301, 201), (200, 300), (400, 100), (101, 401)])
@pytest.mark.parametrize("field,angle", [("straighten_deg", -35), ("angle", 5), ("rotate_deg", 30)])
def test_rotations_are_inscribed_and_border_free(size, field, angle):
    img = Image.new("RGB", size, "white")
    action = {"parameters": {field: angle}}
    out = GeometricCropEditor().edit(img, action)
    assert action["metadata"]["geom_crop"]["rotate_deg"] == min(10, max(-10, angle))
    assert out.getextrema() == ((255, 255),) * 3
    assert 0.30 * img.width * img.height <= out.width * out.height < img.width * img.height
    if size == (200, 300) and abs(angle) >= 10:
        assert out.size == (154, 277)


@pytest.mark.parametrize("ratio", ["1:1", "4:5", "3:4", "16:9"])
def test_aspect_ratio_survives_straightening_and_resolution_restore(ratio):
    img = Image.new("RGB", (500, 450), "white")
    out = GeometricCropEditor().edit(img, {"rotate_deg": 5, "aspect_ratio": ratio})
    a, b = map(int, ratio.split(":"))
    assert out.width / out.height == pytest.approx(a / b, abs=0.01)
    assert out.getextrema() == ((255, 255),) * 3
    agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
    agent.config = {}
    agent._session_input_image = img
    assert agent._restore_input_resolution(out) is out


@pytest.mark.parametrize("invalid", [
    {"crop_box": [0, 0, 1, 0.29]}, {"crop_box": [-0.1, 0, 1, 1]},
    {"crop_box": [0, 0, 1.1, 1]}, {"crop_box": [0.2, 0, 0.1, 1]},
    {"crop_box": [0, 0, float("nan"), 1]}, {"crop_box": [1, 2]},
    {"rotate_deg": float("inf")}, {"aspect_ratio": "1:0"}, {"aspect_ratio": "1:30"},
    {"crop_box": [0.2, 0, 1, 1], "keep_box": [0.1, 0.2, 0.4, 0.5]},
    {"crop_box": [0.2, 0, 1, 1], "keep_box": [0.2, 0.2, 0.4, 0.5]},
    {"rotate_deg": 10, "keep_box": [0, 0, 0.1, 0.2]},
    {"aspect_ratio": "1:1", "keep_box": [0.01, 0.1, 0.2, 0.3]},
])
def test_unsafe_frames_are_noops(invalid):
    img = Image.new("RGB", (200, 140), "red")
    action = {"metadata": invalid.copy()}
    out = GeometricCropEditor().edit(img, action)
    assert out.size == img.size and out.tobytes() == img.tobytes()
    assert action["metadata"]["geom_crop"]["rejected"]


def test_subject_veto_cannot_fall_through_to_another_editor():
    editor = HybridImageEditor({
        "editors": [{"name": n, "model_type": n} for n in ("geom_crop", "cv2")],
        "fallback_editor": "cv2",
    })
    img = Image.new("RGB", (200, 140), "red")
    action = {"instruction_type": "composition", "crop_box": [0, 0, 0.1, 0.1]}
    assert editor.edit(img, action) is img
    assert action["metadata"]["edit_failed"]
