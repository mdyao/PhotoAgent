"""Pairwise decisions use the actual goal, input and selected candidate."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from photoagent.agent import SimpleImageEditingAgent
from photoagent.sub_agents.evaluation_scorers import _VLMPairwiseJudge

WIN = {"faithful": True, "preference": 2 / 3, "parse_ok": True}


def judge_response(text, instruction=""):
    judge = _VLMPairwiseJudge.__new__(_VLMPairwiseJudge)
    judge.cfg = {}
    judge.client = Mock()
    judge.client.chat.return_value = text
    verdict = judge.compute(None, None, instruction)
    return verdict, judge.client.chat.call_args.args[0]


def test_long_gear_and_action_never_hide_user_goal():
    gear = "Gear constraints " * 50
    request = "Keep the original palette " * 44 + "including the final detail"
    verdict, prompt = judge_response(
        '{"better":"2","faithful":true,"margin":2}',
        gear + "Additional user request: " + request,
    )
    assert prompt.index(request) < prompt.index("Gear constraints")
    assert all(verdict[k] == v for k, v in WIN.items())
    _, prompt = judge_response("{}", request + " Action: reframe left")
    assert request + " Action: reframe left" in prompt


@pytest.mark.parametrize("text", [
    "invalid", '{"better":"2","margin":1}', '{"better":"2","faithful":"yes","margin":1}',
    '{"better":"2","faithful":true,"margin":"nan"}',
    '{"better":"unknown","faithful":true,"margin":1}',
])
def test_ambiguous_judgment_never_counts_as_a_win(text):
    verdict, _ = judge_response(text)
    assert not verdict["parse_ok"]
    assert verdict["preference"] == 0


def candidate(index, op, goal):
    return {
        "round": index, "image_after": Image.new("RGB", (20, 20)),
        "selected_action": {"instruction_type": op, "description": goal},
        "pairwise": WIN.copy(), "score_after": 0.6,
    }


@pytest.fixture
def decision():
    agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
    agent.config = {}
    agent._raw_goal = "Keep details"
    agent._perceiver_hint = "Preserve identity"
    agent._session_gear = "standard"
    agent._session_input_image = Image.new("RGB", (20, 20))
    agent._final_checks = []
    agent.evaluator = SimpleNamespace(
        _pair_judge=SimpleNamespace(allow_pose=False, cfg={"count_check": True}),
        score=Mock(return_value={"overall_score": 0.61}),
        last_pairwise_verdict=WIN.copy(),
    )
    first = candidate(1, "object_remove", "Remove the wire")
    goal = agent._judge_goal([first["selected_action"]])
    assert goal.index(agent._raw_goal) < goal.index("Remove the wire") < goal.index("Constraints")
    return agent, [first], (goal, agent._judge_policy())


def test_reuse_selected_verdict_even_when_last_candidate_lost(decision):
    agent, history, evidence = decision
    agent.evaluator.last_pairwise_verdict = dict(WIN, faithful=False)
    image = history[0]["image_after"]
    assert agent._final_pairwise(history, image, 0.5, evidence) == (image, 0.6)
    agent.evaluator.score.assert_not_called()
    assert agent._final_checks == [dict(WIN, round=1, reused=True)]


@pytest.mark.parametrize("change", [
    "tie", "negative", "missing", "unfaithful", "parse", "policy", "goal", "late", "repeat",
    "holistic",
])
def test_recheck_if_any_precondition_changes(decision, change):
    agent, history, evidence = decision
    entry = history[0]
    verdict = entry["pairwise"]
    original = agent._session_input_image
    if change == "tie":
        verdict["preference"] = 0
    elif change == "negative":
        verdict["preference"] = -0.1
    elif change == "missing":
        del verdict["faithful"]
    elif change == "unfaithful":
        verdict["faithful"] = False
    elif change == "parse":
        verdict["parse_ok"] = False
    elif change == "policy":
        agent.evaluator._pair_judge.allow_pose = True
    elif change == "goal":
        agent._raw_goal = "Preserve contrast"
    elif change == "late":
        entry["round"] = 2
    elif change == "repeat":
        evidence = None
    elif change == "holistic":
        original = agent._session_holistic_original = Image.new("RGB", (30, 30))
        agent.evaluator.score.side_effect = [{"overall_score": 0.5}, {"overall_score": 0.61}]
    _, score = agent._final_pairwise(history, entry["image_after"], 0.5, evidence)
    assert score == 0.61
    kwargs = agent.evaluator.score.call_args.kwargs
    assert kwargs["before_image"] is original
    assert agent._raw_goal in kwargs["instruction"]
    assert "Remove the wire" in kwargs["instruction"]
    assert not agent._final_checks[0]["reused"]


def test_drift_rollback_rebuilds_only_the_applied_prefix(decision):
    agent, history, evidence = decision
    history.append(candidate(2, "composition", "Crop the left edge"))

    def score(image, **kwargs):
        faithful = image is history[0]["image_after"]
        agent.evaluator.last_pairwise_verdict = dict(WIN, faithful=faithful)
        return {"overall_score": 0.62}

    agent.evaluator.score.side_effect = score
    image, _ = agent._final_pairwise(history, history[-1]["image_after"], 0.5, evidence)
    assert len(history) == 1 and image is history[0]["image_after"]
    first, second = agent.evaluator.score.call_args_list
    for call in (first, second):
        assert call.kwargs["before_image"] is agent._session_input_image
        assert "Keep details" in call.kwargs["instruction"]
        assert "Remove the wire" in call.kwargs["instruction"]
    assert "Crop the left edge" in first.kwargs["instruction"]
    assert "Crop the left edge" not in second.kwargs["instruction"]
