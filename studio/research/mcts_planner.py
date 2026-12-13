"""Algorithm 1 search, followed by full-size verification and a reversible commit."""
import base64
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass, field
import io
import math
import random
from typing import Optional

from PIL import Image, ImageOps

import switch_hub as hub
from .evaluator import EnsembleEvaluator
from .executors import ActionExecutor, downsample_for_simulation
from .prompts_and_memory import ActionMemory, ActionSpec, DefaultCPUActionProposer, VLMPerceiver, classify_scene


PAPER_MCTS_LIMITS = {
    "max_rounds": (1, 5), "max_simulations": (2, 30), "max_depth": (1, 4),
    "exploration_weight": (.5, 3.), "simulation_scale": (.25, 1.), "top_k": (1, 4),
}


@dataclass(frozen=True)
class MCTSConfig:
    max_rounds: int = 3
    max_simulations: int = 12
    max_depth: int = 3
    exploration_weight: float = 1.414
    simulation_scale: float = .5
    top_k: int = 2
    branch_factor: int = 4
    seed: int = 42
    allow_cloud: bool = False
    min_improvement: float = 0.

    def __post_init__(self):
        for key, (lo, hi) in PAPER_MCTS_LIMITS.items():
            value = getattr(self, key)
            types = (int,) if type(lo) is int else (int, float)
            if type(value) not in types or not lo <= value <= hi:
                raise ValueError(f"{key} must be in [{lo}, {hi}]")
        if type(self.branch_factor) is not int or self.branch_factor < 1:
            raise ValueError("Expected a positive integer branch factor")
        if type(self.seed) is not int or type(self.allow_cloud) is not bool:
            raise ValueError("Invalid seed or cloud setting")
        if type(self.min_improvement) not in (float, int) or not 0 <= self.min_improvement <= 10:
            raise ValueError("Invalid improvement threshold")


@dataclass(eq=False)
class MCTSNode:
    node_id: int = 0
    parent: Optional["MCTSNode"] = field(default=None, repr=False)
    action: Optional[ActionSpec] = None
    depth: int = 0
    visits: int = 0
    total_reward: float = 0.
    children: list = field(default_factory=list)
    expanded: bool = False
    sim_image: Optional[Image.Image] = field(default=None, repr=False)

    @property
    def mean_reward(self):
        return self.total_reward/self.visits if self.visits else 0.

    def uct(self, exploration_weight):
        if not self.visits:
            return math.inf
        return self.mean_reward + exploration_weight * math.sqrt(math.log(self.parent.visits)/self.visits)

    def backpropagate(self, reward):
        node = self
        while node is not None:
            node.visits += 1
            node.total_reward += reward
            node = node.parent


def encode_png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class PhotoAgentMCTSPlanner:
    def __init__(self, config=None, proposer=None, executor=None, evaluator=None):
        self.config = config or MCTSConfig()
        self.proposer = proposer or DefaultCPUActionProposer()
        self.executor = executor or ActionExecutor(seed=self.config.seed, allow_cloud=self.config.allow_cloud)
        self.evaluator = evaluator or EnsembleEvaluator()

    def _actions(self, image, memory):
        self._check()
        proposed = self.proposer.propose(image, self.scene, memory, self.instruction, self.config.branch_factor)
        self._check()
        seen, actions = set(), []
        for action in proposed:
            if action.signature() in seen or memory.has_conflict(action):
                continue
            seen.add(action.signature())
            actions.append(action)
            if len(actions) == self.config.branch_factor:
                break
        return actions

    def _check(self):
        if self.cancel is not None and self.cancel.is_set():
            raise CancelledError("MCTS cancelled")

    def _execute(self, image, action, low_res):
        self._check()
        result = self.executor.execute(image, action, low_res=low_res)
        self.used_cloud_api |= result.used_cloud_api
        self._check()
        return result.image

    def _search(self, current, original, memory):
        cfg = self.config
        root = MCTSNode(sim_image=downsample_for_simulation(current, cfg.simulation_scale))
        reference = root.sim_image if current is original else downsample_for_simulation(original, cfg.simulation_scale)
        nodes = [root]
        # Cache a bounded number of pixels. Uncached state can be reconstructed along its path.
        free_pixels = 16_000_000
        try:
            for _ in range(cfg.max_simulations):
                self._check()
                node, image, path = root, root.sim_image, memory
                # Selection. Each edge consumes one step of the horizon.
                while node.children:
                    node = max(node.children, key=lambda child: child.uct(cfg.exploration_weight))
                    path = path.branch(node.action)
                    image = node.sim_image or self._execute(image, node.action, True)

                # Expansion. Sample one new child as the first rollout step.
                if not node.expanded and node.depth < cfg.max_depth:
                    for action in self._actions(image, path):
                        child = MCTSNode(len(nodes), node, action, node.depth+1)
                        nodes.append(child)
                        node.children.append(child)
                    node.expanded = True
                    if node.children:
                        node = self.rng.choice(node.children)
                        image = self._execute(image, node.action, True)
                        path = path.branch(node.action)
                if not root.children:
                    break
                if node.sim_image is None and image.width*image.height <= free_pixels:
                    node.sim_image = image
                    free_pixels -= image.width*image.height

                # Random continuation outside the tree. Only tree edges receive visits.
                for _ in range(node.depth, cfg.max_depth):
                    if node.expanded and not node.children:
                        break
                    actions = self._actions(image, path)
                    if not actions:
                        break
                    action = self.rng.choice(actions)
                    image = self._execute(image, action, True)
                    path = path.branch(action)
                self._check()
                terminal = self.evaluator.evaluate(image, reference, self.instruction)
                node.backpropagate(terminal.overall_score if terminal.faithfulness_ok is True else 0.)

            ranked = sorted(root.children, key=lambda n: (n.visits, n.mean_reward), reverse=True)
            summary = dict(root_visits=root.visits, total_reward=root.total_reward, nodes=len(nodes),
                           depth=max(n.depth for n in nodes), simulation_size=list(root.sim_image.size),
                           children=[dict(action_id=n.action.action_id, visits=n.visits,
                                          mean_reward=n.mean_reward, total_reward=n.total_reward)
                                     for n in ranked])
            return [n.action for n in ranked[:cfg.top_k]], summary
        finally:
            for node in nodes:
                node.sim_image = None
                node.children.clear()

    def run(self, image_path_or_pil, user_instruction="", on_event=None, cancel_event=None):
        self.cancel, self.instruction = cancel_event, user_instruction
        self.rng = random.Random(self.config.seed)
        self.used_cloud_api = False
        for component in (self.proposer, self.executor, self.evaluator):
            if isinstance(component, (ActionExecutor, EnsembleEvaluator, VLMPerceiver)):
                component.used_cloud_api = False
        self._check()
        emit = on_event or (lambda event: None)
        if isinstance(image_path_or_pil, Image.Image):
            hub.check_image_size(*image_path_or_pil.size)
            original = ImageOps.exif_transpose(image_path_or_pil).convert("RGB")
        else:
            with hub.open_checked_image(image_path_or_pil) as source:
                original = ImageOps.exif_transpose(source).convert("RGB")
        current = original
        emit(dict(type="stage", stage="paper_baseline", message="MCTS · Full-resolution baseline"))
        self._check()
        baseline = score = self.evaluator.evaluate(original, original, user_instruction)
        if not baseline.weights_used:
            raise ValueError("No active baseline metrics")
        self.scene = classify_scene(original)
        memory, rounds, trees = ActionMemory(), [], []
        exit_kind = "max_rounds"
        for index in range(1, self.config.max_rounds+1):
            self._check()
            emit(dict(type="stage", stage="mcts_running", round=index, message=f"MCTS · Round {index}"))
            actions, tree = self._search(current, original, memory)
            if not actions:
                exit_kind = "converged"
                emit(dict(type="warning", round=index, message="MCTS · No novel actions remain"))
                break
            trees.append(tree)
            # Appendix A. Every candidate starts from the same full-size accepted state.
            before, best, best_image = score.overall_score, None, None
            results, topk = [], []
            for action in actions:
                candidate = self._execute(current, action, False)
                result = self.evaluator.evaluate(candidate, original, user_instruction)
                self._check()
                results.append((action, result))
                topk.append(dict(tool=action.tool, description=action.instruction,
                                 action_id=action.action_id, mean_score=result.overall_score,
                                 gain=result.overall_score-before, **asdict(result)))
                if result.faithfulness_ok is True and (best is None or result.overall_score > best[1].overall_score):
                    best, best_image = (action, result), candidate
                del candidate

            chosen, verdict = best or max(results, key=lambda pair: pair[1].overall_score)
            accepted = best is not None and verdict.overall_score > before + self.config.min_improvement
            for action, result in results:
                won = accepted and action is chosen
                faithful_gain = (
                    result.faithfulness_ok is True
                    and result.overall_score > before + self.config.min_improvement
                )
                if won:
                    outcome = "accepted"
                elif accepted and faithful_gain:
                    outcome = "not_selected"
                else:
                    outcome = "rejected"
                note = result.veto_reason or (
                    "accepted" if outcome == "accepted"
                    else "not selected" if outcome == "not_selected"
                    else "reverted"
                )
                memory.record(
                    index, action, before, result.overall_score, won,
                    result.faithfulness_ok, note, outcome=outcome,
                )
            row = dict(round=index, editor_tool=chosen.tool, instruction=chosen.instruction,
                       score_before=before, score_after=verdict.overall_score,
                       improvement=verdict.overall_score-before, accepted=accepted,
                       faithfulness_ok=verdict.faithfulness_ok, metrics_after=verdict.sub_scores,
                       evaluator_backends=verdict.active_backends, tree_summary=tree, topk=topk)
            rounds.append(row)
            if accepted:
                current, score = best_image, verdict
                row["image_base64"] = encode_png(current)
                self._check()
                emit(dict(type="paper_round", round=index, round_data=row,
                          message=f"MCTS R{index} · {before:.3f} → {score.overall_score:.3f}"))
            else:
                emit(dict(type="warning", round=index, message=f"MCTS R{index} · Reverted, no faithful gain"))
                if isinstance(self.proposer, DefaultCPUActionProposer) and not self._actions(current, memory):
                    exit_kind = "converged"
                    break
        self._check()
        cloud = self.used_cloud_api or any(getattr(obj, "used_cloud_api", False) is True
                                            for obj in (self.proposer, self.executor, self.evaluator))
        final_image = next((r["image_base64"] for r in reversed(rounds) if r["accepted"]), None)
        if final_image is None:
            final_image = encode_png(original)
        self._check()
        return dict(initial_score=baseline.overall_score, final_score=score.overall_score,
                    improvement=score.overall_score-baseline.overall_score, scene_category=self.scene,
                    rounds=rounds, tree_summary=trees, action_memory=memory.to_dict(),
                    evaluator_backends=score.active_backends, sub_scores=score.sub_scores,
                    baseline=asdict(baseline), effective_params=asdict(self.config),
                    session_exit_kind=exit_kind, used_cloud_api=cloud, zero_api_cost=not cloud,
                    image_base64=final_image)
