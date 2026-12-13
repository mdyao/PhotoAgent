"""
改进的MCTS搜索模块
Improved MCTS Search Module
"""

import logging
import math
import threading
import time
from copy import deepcopy
from datetime import datetime
from typing import Dict, List

from PIL import Image

logger = logging.getLogger(__name__)


class MCTSNode:
    def __init__(self, state_image: Image.Image, parent=None, action=None, depth=0):
        self.state_image = state_image
        self.parent = parent
        self.action = action
        self.depth = depth
        self.children = []
        self.untried_actions = []
        self.visits = 0
        self.total_reward = 0.0
        self._cached_score = None

    def get_cached_score(self, evaluator, instruction=None):
        del instruction  # 保留签名兼容；缓存仅按节点图像
        if self._cached_score is None:
            self._cached_score = evaluator.score(self.state_image)['overall_score']
        return self._cached_score

    def add_child(self, child_node):
        self.children.append(child_node)
        child_node.parent = self

    def is_fully_expanded(self):
        return len(self.untried_actions) == 0

    def is_terminal(self, max_depth=3):
        return self.depth >= max_depth

    def get_ucb1_score(self, parent_visits, exploration_weight=1.4):
        if self.visits == 0:
            return float('inf')
        exploitation = self.total_reward / self.visits
        safe_parent = max(parent_visits, 1)  # avoid log(0)
        exploration = exploration_weight * math.sqrt(math.log(safe_parent) / self.visits)
        return exploitation + exploration

    def select_best_child(self, exploration_weight=1.4):
        if not self.children:
            return None
        return max(self.children, key=lambda c: c.get_ucb1_score(self.visits, exploration_weight))

    def update_statistics(self, reward):
        self.visits += 1
        self.total_reward += reward

    def get_average_reward(self):
        if self.visits == 0:
            return 0.0
        return self.total_reward / self.visits


class ImprovedMCTSSearcher:

    def __init__(self, simple_editor, simple_evaluator, config=None):
        if simple_editor is None or simple_evaluator is None:
            raise ValueError("MCTS requires independent simple editor/evaluator")
        self.simple_editor = simple_editor
        self.simple_evaluator = simple_evaluator
        self.config = config or {}

        # 基础参数（可被动态调整覆盖）
        self.base_max_simulations = self.config.get('max_simulations', 5)
        self.base_max_depth = self.config.get('max_depth', 3)

        # 实际运行参数（初始等于基础值，会被 _adjust_params_by_complexity 动态调整）
        self.max_simulations = self.base_max_simulations
        self.max_depth = self.base_max_depth

        self.exploration_weight = self.config.get('exploration_weight', 1.8)
        self.simulation_max_size = int(
            self.config.get("simulation_max_size", 512)
        )

        # Early stopping：相对间隙 + 绝对极差 + 子节点 visits 门槛（避免「固定 7 次就停」）
        self.enable_early_stopping = bool(
            self.config.get("enable_early_stopping", True)
        )
        try:
            self.early_stop_threshold = float(
                self.config.get("early_stop_threshold", 0.008)
            )
        except (TypeError, ValueError):
            self.early_stop_threshold = 0.008
        try:
            self.early_stop_relative_gap = float(
                self.config.get("early_stop_relative_gap", 0.01)
            )
        except (TypeError, ValueError):
            self.early_stop_relative_gap = 0.01
        self.early_stop_min_simulations = max(
            1, int(self.config.get("early_stop_min_simulations", 10) or 10)
        )
        self.early_stop_min_child_visits = max(
            1, int(self.config.get("early_stop_min_child_visits", 3) or 3)
        )

        # 按分辨率调 sims/depth：对常见测试集几乎无效，默认关闭
        self.enable_dynamic_params = bool(
            self.config.get("enable_dynamic_params", False)
        )

        # 论文 Appendix A 使用 1/2、1/4 等相对分辨率；0 表示只用 max_size。
        try:
            self.simulation_scale = float(
                self.config.get("simulation_scale", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            self.simulation_scale = 0.0
        if self.simulation_scale < 0.0:
            self.simulation_scale = 0.0

        self.parallel_sims = max(1, int(self.config.get("parallel_sims", 1) or 1))
        self.virtual_loss = float(self.config.get("virtual_loss", 0.5) or 0.5)
        self.aux_sim_editor = None
        self.use_action_as_reference = False
        self.fixed_reference = None
        logger.info("🔍 改进的MCTS搜索器初始化完成")

        # 简化的日志记录
        self.search_log = {
            'session_start': datetime.now().isoformat(),
            'search_rounds': [],
            'final_selection_path': []
        }
        self.current_round = None

        self._start_new_round()

    def _start_new_round(self):
        self.current_round = {
            'round_number': len(self.search_log['search_rounds']) + 1,
            'timestamp': datetime.now().isoformat(),
            'simulations': [],
            'final_results': None
        }

    def set_root_node_info(self, root_image, available_actions):
        """设置根节点信息，用于日志记录"""
        if self.current_round:
            root_image = self._resize_for_simulation(root_image)
            self.current_round['root_node_info'] = {
                'image_score': self.simple_evaluator.score(root_image).get(
                    'overall_score', 0.0
                ),
                'available_actions_count': len(available_actions),
                'available_actions': available_actions
            }

    def _estimate_image_complexity(self, image: Image.Image) -> str:
        """
        评估图像复杂度（最简化版本，只基于分辨率）。

        Args:
            image: 输入图像

        Returns:
            'simple' / 'medium' / 'complex'
        """
        try:
            total_pixels = image.width * image.height

            # 只基于分辨率判断（最简单可靠）
            if total_pixels < 500_000:  # < 500K pixels
                complexity = 'simple'
            elif total_pixels < 2_000_000:  # < 2M pixels
                complexity = 'medium'
            else:
                complexity = 'complex'

            logger.debug(
                f"复杂度: {complexity} ({image.width}×{image.height}={total_pixels:,}px)"
            )
            return complexity

        except Exception as e:
            logger.debug(f"复杂度评估失败，默认 medium: {e}")
            return 'medium'

    def _adjust_params_by_complexity(self, image: Image.Image) -> tuple:
        """
        根据图像复杂度动态调整 MCTS 参数（简化版）。

        Args:
            image: 输入图像

        Returns:
            (adjusted_max_simulations, adjusted_max_depth)
        """
        if not self.enable_dynamic_params:
            return self.base_max_simulations, self.base_max_depth

        complexity = self._estimate_image_complexity(image)

        # 简单的离散调整
        if complexity == 'simple':
            sim_multiplier = 0.5
            depth_adjustment = -1
        elif complexity == 'complex':
            sim_multiplier = 1.2
            depth_adjustment = 0
        else:  # medium
            sim_multiplier = 1.0
            depth_adjustment = 0

        # 应用调整
        adjusted_sims = max(5, int(self.base_max_simulations * sim_multiplier))
        adjusted_depth = max(1, min(4, self.base_max_depth + depth_adjustment))

        logger.debug(
            f"参数调整: sims {self.base_max_simulations}→{adjusted_sims}, "
            f"depth {self.base_max_depth}→{adjusted_depth} ({complexity})"
        )

        return adjusted_sims, adjusted_depth

    def _resize_for_simulation(self, image: Image.Image) -> Image.Image:
        """
        按宽高比缩小模拟图（论文 Appendix A 的 reduced-resolution rollout）。

        优先使用 ``simulation_scale``（如 0.5 / 0.25）；否则把长边限制到
        ``simulation_max_size``，短边按同一比例缩放，绝不强制正方形。
        """
        img = image.convert("RGB") if image.mode != "RGB" else image
        scale = float(self.simulation_scale or 0.0)
        if scale > 0.0 and scale < 1.0:
            width = max(1, int(round(img.width * scale)))
            height = max(1, int(round(img.height * scale)))
            if (width, height) == img.size:
                return img.copy()
            return img.resize((width, height), Image.Resampling.LANCZOS)

        max_size = int(self.simulation_max_size or 0)
        if max_size <= 0 or max(img.size) <= max_size:
            return img.copy()
        ratio = max_size / float(max(img.size))
        width = max(1, int(round(img.width * ratio)))
        height = max(1, int(round(img.height * ratio)))
        return img.resize((width, height), Image.Resampling.LANCZOS)

    @staticmethod
    def _action_key(action: Dict) -> str:
        original = action.get("original_instruction")
        if isinstance(original, dict):
            original = original.get("prompt")
        return "|".join(
            (
                str(action.get("plan_idx", "")),
                str(action.get("description") or action.get("prompt") or original or ""),
            )
        )

    def _simulate_edit(self, image: Image.Image, action: Dict, editor_override=None):
        """Apply a sim editor; failed/no-op API results must not become tree children."""
        ed = editor_override if editor_override is not None else self.simple_editor
        edited_image = ed.edit(image, action)
        edited_image = self._resize_for_simulation(edited_image)
        meta = action.get("metadata") if isinstance(action, dict) else None
        if isinstance(meta, dict) and (meta.get("edit_failed") or meta.get("edit_noop")):
            raise RuntimeError("MCTS sim editor failed or no-op")
        return edited_image

    def _remaining_actions(
        self, node: MCTSNode, available_actions: List[Dict]
    ) -> List[Dict]:
        used = set()
        used_plan_indices = []
        current = node
        while current is not None:
            if isinstance(current.action, dict):
                used.add(self._action_key(current.action))
                try:
                    used_plan_indices.append(int(current.action.get("plan_idx")))
                except (TypeError, ValueError):
                    pass
            current = current.parent
        min_plan_idx = max(used_plan_indices) if used_plan_indices else None

        def is_remaining(action: Dict) -> bool:
            if self._action_key(action) in used:
                return False
            if min_plan_idx is None:
                return True
            try:
                return int(action.get("plan_idx")) > min_plan_idx
            except (TypeError, ValueError):
                return True

        return [
            deepcopy(action)
            for action in available_actions
            if is_remaining(action)
        ]

    def _score_node(self, node: MCTSNode) -> float:
        if node._cached_score is not None:
            return float(node._cached_score)
        instruction = self._get_action_desc(node.action)
        if hasattr(self.simple_evaluator, "set_reference"):
            ref = (
                instruction
                if getattr(self, "use_action_as_reference", False)
                else getattr(self, "fixed_reference", None)
            )
            self.simple_evaluator.set_reference(ref)
        scores = self.simple_evaluator.score(
            node.state_image,
            before_image=node.parent.state_image if node.parent else None,
            instruction=instruction,
        )
        reward = (
            scores.get("overall_score", 0.0)
            if isinstance(scores, dict)
            else scores
        )
        node._cached_score = float(reward)
        return float(reward)

    def _rollout(self, node: MCTSNode, editor_override=None) -> MCTSNode:
        """From an expanded node, play remaining ordered actions to max_depth."""
        current = node
        available = getattr(self, "_simulation_actions", None) or []
        while (
            current is not None
            and not current.is_terminal(self.max_depth)
            and current.untried_actions
        ):
            action = current.untried_actions.pop(0)
            try:
                edited_image = self._simulate_edit(
                    current.state_image, action, editor_override=editor_override
                )
            except Exception as e:
                logger.debug("MCTS rollout skip: %s", e)
                continue
            child = MCTSNode(
                edited_image,
                parent=current,
                action=action,
                depth=current.depth + 1,
            )
            child.untried_actions = self._remaining_actions(child, available)
            current.add_child(child)
            current = child
        return current

    def _best_path_actions(self, node: MCTSNode) -> List[Dict]:
        """Follow improving descendants, stopping at the peak reward."""
        path: List[Dict] = []
        current = node
        seen = set()
        while current is not None and current.action is not None:
            marker = id(current)
            if marker in seen:
                break
            seen.add(marker)
            path.append(deepcopy(current.action))
            if not current.children:
                break
            best_next = max(
                current.children,
                key=lambda c: (
                    float(c._cached_score)
                    if c._cached_score is not None
                    else c.get_average_reward(),
                    c.visits,
                ),
            )
            next_val = (
                float(best_next._cached_score)
                if best_next._cached_score is not None
                else best_next.get_average_reward()
            )
            # Rollout averages include the descendant's own reward. Only an
            # independently scored prefix can justify stopping at that prefix.
            if current._cached_score is not None and next_val <= current._cached_score + 0.0015:
                break
            current = best_next
        return path

    def _get_action_desc(self, action) -> str:
        if action is None:
            return 'root'
        elif isinstance(action, dict):
            return (
                action.get("prompt")
                or action.get("instruction")
                or action.get("text")
                or action.get("description", "unknown_prompt")
            )
        else:
            return str(action) if action else 'unknown_prompt'

    def _log_simulation(self, phase: str, data: Dict):
        """简化的日志记录"""
        if not self.current_round:
            return

        if phase == 'start':
            self.current_round['simulations'].append({
                'index': data['index'],
                'start_time': datetime.now().isoformat(),
                'selection': [],
                'expansion': [],
                'simulation': None,
                'backpropagation': []
            })
        elif phase == 'selection':
            sim = self.current_round['simulations'][-1]
            sim['selection'].append({
                'node_id': id(data['node']) % 10000,
                'depth': data['node'].depth,
                'action': self._get_action_desc(data['node'].action),
                'visits': data['node'].visits,
                'reward': data['node'].total_reward
            })
        elif phase == 'expansion':
            sim = self.current_round['simulations'][-1]
            sim['expansion'].append({
                'parent_id': id(data['parent']) % 10000,
                'child_id': id(data['child']) % 10000,
                'child_action': self._get_action_desc(data['child'].action),
                'child_depth': data['child'].depth
            })
        elif phase == 'simulation':
            sim = self.current_round['simulations'][-1]
            # 使用传入的reward，不再重复评估（避免重复耗时）
            # 如果data中包含详细的scores信息，则使用它
            detailed_scores = {}
            if 'eval_detail' in data and 'evaluator_details' in data['eval_detail']:
                # 从eval_detail中提取详细信息（如果可用）
                detailed_scores = {
                    'overall_score': data['reward'],
                    'evaluation_time': data['eval_detail'].get('evaluation_time', 0.0),
                    'is_cached': data['eval_detail'].get('is_cached', False)
                }
            else:
                detailed_scores = {'overall_score': data['reward']}

            sim['simulation'] = {
                'node_id': id(data['node']) % 10000,
                'action': self._get_action_desc(data['node'].action),
                'reward': data['reward'],
                'detailed_scores': detailed_scores
            }
        elif phase == 'backpropagation':
            sim = self.current_round['simulations'][-1]
            sim['backpropagation'].append({
                'path_length': data['path_length'],
                'reward': data['reward']
            })
        elif phase == 'final':
            self.current_round['final_results'] = data

    def search_topk(
        self, root_node: MCTSNode, available_actions: List[Dict], K: int = 3
    ) -> List[Dict]:
        """
        在 Plan 阶段执行 MCTS 模拟并返回 top-K 候选计划。

        Args:
            root_node: MCTS根节点（包含当前图像状态）
            available_actions: 可用的动作列表
            K: 返回的top-K数量

        Returns:
            top-K action；模拟图像和树节点不会越过 Plan/Execute 边界
        """
        # 初始化MCTS内部时间统计
        mcts_timing = {
            'selection': 0.0,      # 选择阶段耗时
            'expansion': 0.0,      # 扩展阶段耗时（包含编辑）
            'expansion_editing': 0.0,  # 扩展阶段中的编辑操作耗时
            'expansion_other': 0.0,   # 扩展阶段中的其他操作耗时
            'simulation': 0.0,     # 模拟阶段耗时（包含评估）
            'simulation_evaluations': [],  # 每次评估的详细时间
            'backpropagation': 0.0, # 回传阶段耗时
            'topk_selection': 0.0,  # top-K选择耗时
            'logging': 0.0,        # 日志记录耗时
            'loop_overhead': 0.0,  # 循环开销
            'other': 0.0,          # 其他未统计的操作
            'total': 0.0,
            'early_stopped': False,  # 是否提前停止
            'actual_simulations': 0,  # 实际执行的模拟次数
        }
        search_start_time = time.time()

        # 动态调整 MCTS 参数（简化版）
        setup_start = time.time()
        self.max_simulations, self.max_depth = self._adjust_params_by_complexity(
            root_node.state_image
        )

        # MCTS 始终在独立的低分辨率模拟状态上运行。
        root_node.state_image = self._resize_for_simulation(root_node.state_image)
        simulation_actions = deepcopy(available_actions)
        root_node.untried_actions = deepcopy(simulation_actions)
        self._simulation_actions = simulation_actions
        mcts_timing['other'] += time.time() - setup_start

        logger.info(
            f"🔍 MCTS搜索: 最多 {self.max_simulations} 次模拟, K={K}, depth={self.max_depth}"
        )

        # 执行MCTS模拟（支持 Layer 2 Virtual-Loss 多卡并行仿真）
        sim_editors = [self.simple_editor]
        if self.aux_sim_editor is not None:
            sim_editors.append(self.aux_sim_editor)
        effective_par = self.parallel_sims if self.parallel_sims > 1 else 1
        if effective_par >= 2:
            import concurrent.futures as _cf
            import contextvars

            logger.info(
                "⚡ 启用 Virtual-Loss 并行 MCTS (workers=%d, vl=%.2f)",
                effective_par,
                self.virtual_loss,
            )
            sim_done = 0
            eval_lock = threading.Lock()

            def _apply_vl(n: MCTSNode, sign: int):
                cur = n
                while cur is not None:
                    cur.visits += sign
                    cur.total_reward -= sign * self.virtual_loss
                    cur = cur.parent

            def _run_vl_worker(worker_idx: int, parent_node: MCTSNode, action_to_expand):
                ed = sim_editors[worker_idx % len(sim_editors)]
                leaf = parent_node
                expanded_child = None
                if action_to_expand is not None:
                    try:
                        edited_image = self._simulate_edit(
                            parent_node.state_image, action_to_expand, editor_override=ed
                        )
                        expanded_child = MCTSNode(
                            edited_image,
                            parent=parent_node,
                            action=action_to_expand,
                            depth=parent_node.depth + 1,
                        )
                        expanded_child.untried_actions = self._remaining_actions(
                            expanded_child, simulation_actions
                        )
                        leaf = expanded_child
                    except Exception as e:
                        logger.warning(f"MCTS并行扩展失败: {e}")
                leaf = self._rollout(leaf, editor_override=ed)
                try:
                    with eval_lock:
                        reward = self._score_node(leaf)
                except Exception as e:
                    logger.warning(f"MCTS并行评估失败: {e}")
                    reward = 0.0
                return parent_node, expanded_child, leaf, reward

            with _cf.ThreadPoolExecutor(max_workers=effective_par) as pool:
                while sim_done < self.max_simulations:
                    wave = min(effective_par, self.max_simulations - sim_done)
                    pending = []
                    for w in range(wave):
                        sel = self._select(root_node)
                        act = (
                            sel.untried_actions.pop()
                            if (sel.untried_actions and not sel.is_terminal(self.max_depth))
                            else None
                        )
                        _apply_vl(sel, +1)
                        pending.append(
                            (
                                sel,
                                pool.submit(
                                    contextvars.copy_context().run, _run_vl_worker, w, sel, act
                                ),
                            )
                        )
                    for sel, fut in pending:
                        parent_node, expanded_child, leaf, reward = fut.result()
                        _apply_vl(sel, -1)
                        if expanded_child is not None:
                            parent_node.add_child(expanded_child)
                        self._backpropagate(leaf, reward)
                        sim_done += 1
                        mcts_timing["actual_simulations"] = sim_done
                    if self.enable_early_stopping and sim_done >= self.early_stop_min_simulations:
                        should_stop, stop_reason = self._should_early_stop(root_node, K)
                        if should_stop:
                            mcts_timing["early_stopped"] = True
                            mcts_timing["early_stop_reason"] = stop_reason
                            break
        for sim_idx in range(0 if effective_par >= 2 else self.max_simulations):
            log_start = time.time()
            self._log_simulation('start', {'index': sim_idx + 1})
            mcts_timing['logging'] += time.time() - log_start

            # 1. Selection: 选择节点
            select_start = time.time()
            node = self._select(root_node)
            mcts_timing['selection'] += time.time() - select_start

            log_start = time.time()
            self._log_simulation('selection', {'node': node})
            mcts_timing['logging'] += time.time() - log_start

            # 2. Expansion: 扩展节点
            expand_phase_start = time.time()
            if node.untried_actions and not node.is_terminal(self.max_depth):
                action = node.untried_actions.pop()
                try:
                    # 编辑操作（始终保持等比低分辨率状态）
                    expand_edit_start = time.time()
                    edited_image = self._simulate_edit(node.state_image, action)
                    mcts_timing['expansion_editing'] += time.time() - expand_edit_start

                    # 其他扩展操作（创建节点、添加子节点等）
                    expand_other_start = time.time()
                    child = MCTSNode(edited_image, parent=node, action=action, depth=node.depth + 1)
                    child.untried_actions = self._remaining_actions(
                        child, simulation_actions
                    )
                    node.add_child(child)
                    mcts_timing['expansion_other'] += time.time() - expand_other_start

                    mcts_timing['expansion'] += time.time() - expand_phase_start

                    log_start = time.time()
                    self._log_simulation('expansion', {'parent': node, 'child': child})
                    mcts_timing['logging'] += time.time() - log_start

                    node = child
                except Exception as e:
                    logger.warning(f"MCTS扩展失败: {e}")
                    mcts_timing['expansion'] += time.time() - expand_phase_start
                    # 如果扩展失败，使用当前节点进行模拟
                    pass
            else:
                mcts_timing['expansion'] += time.time() - expand_phase_start

            rollout_start = time.time()
            node = self._rollout(node)
            mcts_timing['expansion_editing'] += time.time() - rollout_start

            # 3. Simulation: 评估 rollout 叶子（完整计划的终点）
            sim_start = time.time()
            eval_detail = {
                'simulation_idx': sim_idx + 1,
                'is_terminal': node.is_terminal(self.max_depth),
                'is_cached': node._cached_score is not None,
                'evaluation_time': 0.0,
                'evaluator_details': {},
                'total_simulation_time': 0.0
            }

            try:
                eval_start = time.time()
                reward = self._score_node(node)
                eval_detail['evaluation_time'] = time.time() - eval_start
                if hasattr(self.simple_evaluator, 'get_last_timing'):
                    eval_detail['evaluator_details'] = self.simple_evaluator.get_last_timing()
            except Exception as e:
                logger.warning(f"MCTS评估失败: {e}")
                reward = 0.0
                eval_detail['evaluation_time'] = 0.0

            sim_total_time = time.time() - sim_start
            eval_detail['total_simulation_time'] = sim_total_time
            mcts_timing['simulation'] += sim_total_time
            mcts_timing['simulation_evaluations'].append(eval_detail)

            log_start = time.time()
            self._log_simulation(
                "simulation", {"node": node, "reward": reward, "eval_detail": eval_detail}
            )
            mcts_timing['logging'] += time.time() - log_start

            # 4. Backpropagation: 回传奖励
            backprop_start = time.time()
            path_length = self._backpropagate(node, reward)
            mcts_timing['backpropagation'] += time.time() - backprop_start

            log_start = time.time()
            self._log_simulation('backpropagation', {'path_length': path_length, 'reward': reward})
            mcts_timing['logging'] += time.time() - log_start

            mcts_timing['actual_simulations'] = sim_idx + 1

            # 5. Early Stopping: 检查是否可以提前停止（简化版）
            if self.enable_early_stopping and sim_idx >= self.early_stop_min_simulations - 1:
                should_stop, stop_reason = self._should_early_stop(root_node, K)
                if should_stop:
                    logger.info(
                        f"⚡ Early stop: {stop_reason} ({sim_idx + 1}/{self.max_simulations})"
                    )
                    mcts_timing['early_stopped'] = True
                    mcts_timing['early_stop_reason'] = stop_reason
                    break

        # 选择top-K个最佳子节点
        if not root_node.children:
            logger.warning("MCTS搜索未找到任何子节点")
            mcts_timing['total'] = time.time() - search_start_time
            # 计算其他未统计的时间
            total_stat_time = (mcts_timing['selection'] + mcts_timing['expansion'] +
                              mcts_timing['simulation'] + mcts_timing['backpropagation'] +
                              mcts_timing['logging'])
            mcts_timing['other'] = max(0, mcts_timing['total'] - total_stat_time)
            self.mcts_timing = mcts_timing  # 保存时间统计
            return []

        # 最终 action 以模拟平均 reward 为主、访问次数为置信度次序。
        topk_start = time.time()
        sorted_children = sorted(
            root_node.children,
            key=lambda c: (c.get_average_reward(), c.visits),
            reverse=True,
        )
        topk_children = sorted_children[:K]
        mcts_timing['topk_selection'] = time.time() - topk_start

        # 记录最终结果
        log_start = time.time()
        self._log_simulation('final', {
            'topk_count': len(topk_children),
            'total_children': len(root_node.children),
            'topk_visits': [c.visits for c in topk_children],
            'topk_rewards': [c.get_average_reward() for c in topk_children]
        })
        mcts_timing['logging'] += time.time() - log_start

        mcts_timing['total'] = time.time() - search_start_time

        # 计算其他未统计的时间（总时间 - 所有已统计的时间）
        total_stat_time_final = (mcts_timing['selection'] + mcts_timing['expansion'] +
                                mcts_timing['simulation'] + mcts_timing['backpropagation'] +
                                mcts_timing['topk_selection'] + mcts_timing['logging'])
        mcts_timing['other'] = max(0, mcts_timing['total'] - total_stat_time_final)

        # 循环开销 = 其他操作的一部分，这里将其单独统计
        # 实际上循环开销已经包含在other中，如果需要单独显示可以计算
        # 但为了简化，我们将other作为所有未统计操作的汇总

        self.mcts_timing = mcts_timing  # 保存时间统计供外部访问

        selected_actions = []
        for child in topk_children:
            action = deepcopy(child.action)
            path_actions = self._best_path_actions(child)
            action.setdefault("metadata", {})["mcts"] = {
                "average_reward": child.get_average_reward(),
                "visits": child.visits,
                "planned_actions": path_actions,
                "plan_depth": len(path_actions),
            }
            selected_actions.append(action)
            if len(path_actions) > 1:
                logger.info(
                    "🧭 [MCTS] 计划路径 %d 步: %s",
                    len(path_actions),
                    " → ".join(
                        str(
                            a.get("operation_type")
                            or a.get("description")
                            or a.get("prompt")
                            or "?"
                        )[:40]
                        for a in path_actions
                    ),
                )

        if mcts_timing.get('early_stopped'):
            logger.info(f"✅ MCTS搜索完成 (提前停止): 找到 {len(selected_actions)} 个top-K action, "
                       f"实际模拟 {mcts_timing['actual_simulations']}/{self.max_simulations} 次")
        else:
            logger.info(f"✅ MCTS搜索完成: 找到 {len(selected_actions)} 个top-K action")
        return selected_actions

    def _should_early_stop(self, root_node: MCTSNode, K: int) -> tuple:
        """
        判断是否应提前停止。

        同时满足：
        1) 至少 K 个子节点，且 Top-K 各自 visits >= min_child_visits
        2) Top-K 平均奖励极差 < early_stop_threshold（绝对）
        3) 极差 / max(|均值|, eps) < early_stop_relative_gap（相对）
        """
        if not root_node.children or len(root_node.children) < K:
            return False, ""

        sorted_children = sorted(
            root_node.children,
            key=lambda c: (c.get_average_reward(), c.visits),
            reverse=True,
        )
        topk_children = sorted_children[:K]
        if len(topk_children) < 2:
            return False, ""

        min_visits = min(int(c.visits) for c in topk_children)
        if min_visits < self.early_stop_min_child_visits:
            return False, ""

        rewards = [float(c.get_average_reward()) for c in topk_children]
        reward_range = max(rewards) - min(rewards)
        mean_abs = abs(sum(rewards) / len(rewards))
        relative_gap = reward_range / max(mean_abs, 1e-6)

        if reward_range >= self.early_stop_threshold:
            return False, ""
        if relative_gap >= self.early_stop_relative_gap:
            return False, ""

        return (
            True,
            (
                f"Top-{K}收敛 (range={reward_range:.4f}<{self.early_stop_threshold}, "
                f"rel={relative_gap:.4f}<{self.early_stop_relative_gap}, "
                f"min_visits={min_visits}>={self.early_stop_min_child_visits})"
            ),
        )

    def get_timing_stats(self) -> Dict[str, float]:
        """获取MCTS内部时间统计"""
        return getattr(self, 'mcts_timing', {})

    def _select(self, root_node: MCTSNode) -> MCTSNode:
        """
        选择阶段：使用UCB1算法选择最佳路径

        Args:
            root_node: 根节点

        Returns:
            选中的节点
        """
        node = root_node

        # 从根节点向下选择，直到找到未完全展开的节点或终端节点
        while node.children and not node.untried_actions:
            if node.is_terminal(self.max_depth):
                break

            # 选择UCB1分数最高的子节点
            best_child = None
            best_score = -float('inf')

            for child in node.children:
                if node.visits == 0:
                    score = float('inf')
                else:
                    score = child.get_ucb1_score(node.visits, self.exploration_weight)

                if score > best_score:
                    best_score = score
                    best_child = child

            if best_child:
                node = best_child
            else:
                break

        return node

    def _backpropagate(self, node: MCTSNode, reward: float) -> int:
        """
        回传阶段：将奖励回传到路径上的所有节点

        Args:
            node: 当前节点
            reward: 奖励值

        Returns:
            路径长度
        """
        path_length = 0
        current = node

        while current is not None:
            current.update_statistics(reward)
            path_length += 1
            current = current.parent

        return path_length

    def _save_report(self):
        """保留占位：需要时可写入 search_log 到文件。"""
        return
