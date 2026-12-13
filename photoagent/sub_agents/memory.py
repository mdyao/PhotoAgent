"""
Memory Module for Image Editing Agent

Persistent long-term memory systems that accumulate experience across runs.
The more images processed, the smarter the system becomes.

1. EpisodicMemory  - Cross-image experience memory (records full editing episodes)
2. EditorMemory   - Editor-operation success rate matrix (learns which
  editor works best for which operation)
3. ArchetypeMemory - Distilled knowledge from clustered episodes
  (best/worst recipes per image archetype)

Thread-safety: all public read/write methods are protected by RLock.
"""

import json
import logging
import math
import os
import threading
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ==================== Helpers ====================

def _quality_tier(overall_score: float) -> str:
    """Bucket an overall quality score into low / medium / high."""
    if overall_score < 0.4:
        return "low_quality"
    elif overall_score < 0.65:
        return "medium_quality"
    return "high_quality"


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _quality_profile_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """Cosine-like similarity between two quality profile dicts (shared finite numeric keys)."""
    keys = [
        k for k in (set(a.keys()) & set(b.keys()))
        if _is_finite_number(a.get(k)) and _is_finite_number(b.get(k))
    ]
    if not keys:
        return 0.0
    dot = sum(float(a[k]) * float(b[k]) for k in keys)
    mag_a = math.sqrt(sum(float(a[k]) ** 2 for k in keys)) or 1e-9
    mag_b = math.sqrt(sum(float(b[k]) ** 2 for k in keys)) or 1e-9
    return dot / (mag_a * mag_b)


def _qp_embedding_vector(qp: Optional[Dict[str, Any]]) -> np.ndarray:
    """Fixed-size embedding from quality_profile for FAISS / cosine rerank."""
    keys = (
        "initial_overall", "initial_aesthetic", "initial_clip",
        "initial_imagereward", "initial_ugc",
    )
    vals = []
    src = qp if isinstance(qp, dict) else {}
    for k in keys:
        raw = src.get(k, 0.0)
        vals.append(float(raw) if _is_finite_number(raw) else 0.0)
    v = np.array(vals, dtype=np.float32)
    n = float(np.linalg.norm(v)) or 1.0
    return v / n


_PROMPT_EMBED_DIM = 64
_text_embed_cache = {}


def _prompt_hash_embedding(text: str, dim: int = _PROMPT_EMBED_DIM):
    import hashlib
    raw = hashlib.sha256((text or "").encode("utf-8")).digest()
    reps = (raw * ((dim // len(raw)) + 1))[:dim]
    arr = (
        __import__("numpy").frombuffer(reps, dtype=__import__("numpy").uint8).astype("float32")
        / 255.0
        - 0.5
    )
    n = float(__import__("numpy").linalg.norm(arr)) or 1.0
    return arr / n


def _prompt_embedding_vector(text, vector_cfg=None):
    import numpy as np
    cfg = vector_cfg or {}
    dim = int(cfg.get("prompt_embed_dim", _PROMPT_EMBED_DIM))
    if not cfg.get("use_prompt_embed", True) or not (text or "").strip():
        return np.zeros(dim, dtype=np.float32)
    try:
        import open_clip
        import torch
        global _text_embed_cache
        if not _text_embed_cache:
            name = cfg.get("open_clip_model", "ViT-B-32")
            pre = cfg.get("open_clip_pretrained", "laion2b_s34b_b79k")
            model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pre)
            tok = open_clip.get_tokenizer(name)
            model.eval()
            _text_embed_cache = {"model": model, "tok": tok}
        model = _text_embed_cache["model"]
        tok = _text_embed_cache["tok"]
        with torch.no_grad():
            tx = tok([text[:500]], truncate=True)
            feat = model.encode_text(tx)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        v = feat.cpu().numpy().reshape(-1).astype(np.float32)
        if v.shape[0] > dim:
            v = v[:dim]
        elif v.shape[0] < dim:
            v = np.pad(v, (0, dim - v.shape[0]))
        n = float(np.linalg.norm(v)) or 1.0
        return v / n
    except Exception as e:
        logger.debug("[EpisodicMemory] open_clip prompt embed failed: %s", e)
        return _prompt_hash_embedding(text, dim)


def _episode_embedding_vector(ep, vector_cfg=None):
    import numpy as np
    qp = _qp_embedding_vector(ep.get("quality_profile"))
    pe = _prompt_embedding_vector(str(ep.get("user_prompt") or ""), vector_cfg)
    v = np.concatenate([qp, pe]).astype(np.float32)
    n = float(np.linalg.norm(v)) or 1.0
    return v / n


# ==================== Episodic Memory ====================

class EpisodicMemory:
    """
    跨图片经验记忆（持久化长期记忆）

    每处理一张图片就记录一个 episode，包含完整的编辑轨迹。
    新图片进来时，根据图片类别、质量画像和场景描述检索相似 episode 的成功经验，注入 prompt。
    处理越多图片，积累的经验越丰富，系统越聪明。

    Thread-safe: all public methods acquire self._lock before mutating or reading shared state.
    """

    def __init__(self, path: str, max_episodes: int = 500,
                 vector_cfg: Optional[Dict[str, Any]] = None):
        self.path = path
        self.max_episodes = max_episodes
        self.episodes: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        from photoagent.sub_agents.execution_common import parse_strict_bool

        self.vector_cfg = vector_cfg or {}
        self._use_vector = parse_strict_bool(self.vector_cfg.get("enable"), default=False)
        self._faiss_index = None
        self._faiss_dirty = True
        self._load()

    # ---------- persistence ----------

    def _load(self):
        """Load from disk. Called only from __init__ (no lock needed yet)."""
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.episodes = data
                logger.info(
                    f"[EpisodicMemory] loaded {len(self.episodes)} episodes from {self.path}"
                )
            except Exception as e:
                logger.warning(f"[EpisodicMemory] failed to load {self.path}: {e}")
                self.episodes = []
        else:
            self.episodes = []

    def save(self):
        if not self.path:
            return
        with self._lock:
            episodes_snapshot = list(self.episodes)
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.path, 'w', encoding='utf-8') as f:
                json.dump(episodes_snapshot, f, ensure_ascii=False, indent=2)
            logger.info(
                f"[EpisodicMemory] saved {len(episodes_snapshot)} episodes to {self.path}"
            )
        except Exception as e:
            logger.warning(f"[EpisodicMemory] failed to save: {e}")

    # ---------- record ----------

    def record_episode(self, episode: Dict[str, Any]):
        if 'timestamp' not in episode:
            episode['timestamp'] = datetime.now().isoformat()
        with self._lock:
            self.episodes.append(episode)
            if len(self.episodes) > self.max_episodes:
                self.episodes = self.episodes[-self.max_episodes:]
            self._faiss_dirty = True

    def snapshot_episodes(self) -> List[Dict[str, Any]]:
        """Thread-safe shallow copy of episodes for rebuild/read paths."""
        with self._lock:
            return list(self.episodes)

    def __len__(self) -> int:
        with self._lock:
            return len(self.episodes)

    # ---------- retrieval ----------

    def retrieve_similar(self, image_category: str, initial_score: float,
                         user_prompt: Optional[str] = None,
                         quality_profile: Optional[Dict[str, float]] = None,
                         scene_description: Optional[str] = None,
                         top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve episodes similar to the current image context.

        Scoring uses (in order of weight):
          1. quality_profile cosine similarity (if both sides have it)
          2. category match
          3. scene_description word overlap
          4. overall score proximity (fallback when no quality_profile)
          5. improvement bonus (prefer successful episodes)
          6. user_prompt overlap
          7. recency
        """
        with self._lock:
            episodes_snapshot = list(self.episodes)
            if self._use_vector and self._faiss_dirty:
                self._rebuild_faiss_unlocked()

        if not episodes_snapshot:
            return []

        user_prompt_lower = (user_prompt or '').lower().split()
        scene_words = set((scene_description or '').lower().split())

        scored: List[Tuple[float, Dict[str, Any]]] = []
        category_count = sum(
            1 for ep in episodes_snapshot if ep.get("image_category") == image_category
        )
        global_confidence = min(1.0, len(episodes_snapshot) / 10.0)
        category_confidence = min(1.0, category_count / 5.0)
        confidence = max(0.15, (global_confidence + category_confidence) / 2.0)
        n = len(episodes_snapshot)
        for idx, ep in enumerate(episodes_snapshot):
            sim = 0.0

            ep_qp = ep.get('quality_profile')
            if quality_profile and isinstance(ep_qp, dict):
                qp_sim = _quality_profile_similarity(quality_profile, ep_qp)
                sim += qp_sim * 3.0
            else:
                score_diff = abs(ep.get('initial_score', 0) - initial_score)
                sim += max(0, 1.0 - score_diff * 5)

            if ep.get('image_category') == image_category:
                sim += 2.0

            ep_scene = set((ep.get('scene_description') or '').lower().split())
            if scene_words and ep_scene:
                overlap = len(scene_words & ep_scene)
                sim += min(2.0, overlap * 0.4)

            imp = ep.get('total_improvement', 0)
            if imp > 0:
                sim += min(1.0, imp * 10)

            ep_prompt = (ep.get('user_prompt') or '').lower().split()
            if user_prompt_lower and ep_prompt:
                overlap = len(set(user_prompt_lower) & set(ep_prompt))
                sim += overlap * 0.5

            recency = (idx + 1) / n
            sim += recency * 0.3

            scored.append((sim * confidence, ep))

        scored.sort(key=lambda x: x[0], reverse=True)

        blend = float(self.vector_cfg.get("faiss_blend", 0.35))
        blend = max(0.0, min(1.0, blend))
        if (
            self._use_vector
            and quality_profile
            and blend > 0.0
            and self._faiss_index is not None
        ):
            try:
                import faiss

                q = _episode_embedding_vector(
                    {"quality_profile": quality_profile, "user_prompt": user_prompt or ""},
                    self.vector_cfg,
                ).reshape(1, -1).astype("float32")
                faiss.normalize_L2(q)
                k = min(len(episodes_snapshot), max(top_k * 4, top_k))
                _d, idx_row = self._faiss_index.search(q, k)
                faiss_hit = {
                    int(idx_row[0][i]): float(_d[0][i])
                    for i in range(k)
                    if int(idx_row[0][i]) >= 0
                }
                ep_to_i = {id(ep): j for j, ep in enumerate(episodes_snapshot)}
                rescored: List[Tuple[float, Dict[str, Any]]] = []
                for s, ep in scored:
                    j = ep_to_i.get(id(ep))
                    fq = faiss_hit.get(j, 0.0) if j is not None else 0.0
                    rescored.append((s * (1.0 - blend) + fq * blend, ep))
                rescored.sort(key=lambda x: x[0], reverse=True)
                scored = rescored
            except Exception as e:
                logger.debug("[EpisodicMemory] FAISS rerank skipped: %s", e)

        return [ep for _, ep in scored[:top_k]]

    def _rebuild_faiss_unlocked(self):
        """Rebuild IndexFlatIP over quality_profile embeddings (requires faiss)."""
        self._faiss_index = None
        if not self._use_vector or not self.episodes:
            self._faiss_dirty = False
            return
        try:
            import faiss
        except ImportError:
            logger.warning(
                "[EpisodicMemory] vector.enable 已开但未安装 faiss，"
                "请 pip install faiss-cpu；跳过向量索引"
            )
            self._faiss_dirty = False
            return
        mat = np.stack(
            [_episode_embedding_vector(ep, self.vector_cfg) for ep in self.episodes]
        ).astype("float32")
        faiss.normalize_L2(mat)
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)
        self._faiss_index = index
        self._faiss_dirty = False

    # ---------- guidance text ----------

    def build_guidance_text(self, similar_episodes: List[Dict[str, Any]]) -> str:
        if not similar_episodes:
            return ""

        parts = []
        for i, ep in enumerate(similar_episodes, 1):
            cat = ep.get('image_category', 'unknown')
            imp = ep.get('total_improvement', 0)
            prompt = ep.get('user_prompt', '')
            scene = ep.get('scene_description', '')
            qp = ep.get('quality_profile') or {}
            weakest = qp.get('weakest_dimension', '')

            trajectory = ep.get('edit_trajectory', [])
            success_insts = ep.get('successful_instructions', [])
            failed_insts = ep.get('failed_instructions', [])
            if not trajectory and not success_insts and not failed_insts:
                continue

            header = f"Experience {i} (category={cat}, improvement={imp:+.4f}"
            if scene:
                header += f", scene=\"{scene[:60]}\""
            if weakest:
                header += f", weakest={weakest}"
            if prompt:
                header += f", user_prompt=\"{prompt[:40]}\""
            header += "):"
            lines = [header]

            if trajectory:
                lines.append("  Edit trajectory (ordered):")
                for step in trajectory:
                    inst = step.get('instruction', '')[:80]
                    accepted = step.get('accepted', True)
                    deltas = step.get('score_deltas', {})
                    overall_d = deltas.get('overall', 0)
                    editor = step.get('editor_tool', '')
                    status = "OK" if accepted else "REJECTED"
                    lines.append(
                        f"    {'+ ' if accepted else '- '}[{status}] \"{inst}\" "
                        f"(Δoverall={overall_d:+.4f}, editor={editor})"
                    )
            else:
                if success_insts:
                    lines.append("  Effective instructions:")
                    for si in success_insts[:4]:
                        inst = si.get('instruction', '')[:80]
                        sc = si.get('score_change', 0)
                        editor = si.get('editor_tool', '')
                        lines.append(f"    + \"{inst}\" (Δ{sc:+.4f}, editor={editor})")

                if failed_insts:
                    lines.append("  Ineffective instructions (avoid similar):")
                    for fi in failed_insts[:3]:
                        inst = fi.get('instruction', '')[:80]
                        sc = fi.get('score_change', 0)
                        lines.append(f"    - \"{inst}\" (Δ{sc:+.4f})")

            parts.append("\n".join(lines))

        if not parts:
            return ""

        with self._lock:
            n_episodes = len(self.episodes)
        header = (
            "## Cross-Image Experience Memory (Long-term)\n\n"
            f"The system has accumulated {n_episodes} editing experiences. "
            "Based on similar images edited previously:\n\n"
        )
        return header + "\n\n".join(parts) + "\n\nAdapt these strategies to the current image.\n"

    # ---------- global statistics ----------

    def get_global_stats(self) -> Dict[str, Any]:
        """Compute aggregate statistics over all episodes."""
        with self._lock:
            episodes_snapshot = list(self.episodes)
        if not episodes_snapshot:
            return {}
        total = len(episodes_snapshot)
        improvements = [ep.get('total_improvement', 0) for ep in episodes_snapshot]
        positive = sum(1 for i in improvements if i > 0)

        cat_counts: Dict[str, int] = {}
        op_success: Dict[str, int] = {}
        op_fail: Dict[str, int] = {}
        for ep in episodes_snapshot:
            cat = ep.get('image_category', 'unknown')
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            for si in ep.get('successful_instructions', []):
                ot = si.get('operation_type', 'other')
                op_success[ot] = op_success.get(ot, 0) + 1
            for fi in ep.get('failed_instructions', []):
                ot = fi.get('operation_type', 'other')
                op_fail[ot] = op_fail.get(ot, 0) + 1

        return {
            'total_episodes': total,
            'positive_improvement_rate': positive / total if total else 0,
            'avg_improvement': sum(improvements) / total if total else 0,
            'category_distribution': cat_counts,
            'operation_success_counts': op_success,
            'operation_fail_counts': op_fail,
        }


# ==================== Editor Memory ====================

_CANONICAL_OPERATION_TYPES = frozenset({
    'brightness', 'contrast', 'color', 'sharpness', 'composition',
    'noise_reduction', 'enhancement', 'other',
})

_OPERATION_ALIASES: Dict[str, str] = {
    'bright': 'brightness',
    'sharpen': 'sharpness',
    'denoise': 'noise_reduction',
    'improve': 'enhancement',
}


class EditorMemory:
    """
    编辑器选择记忆（持久化长期记忆）

    记录 (operation_type, editor_tool) 的成功率矩阵。
    支持 Beta 平滑、可配置 boost、按图像类别分桶、按行衰减（非平稳环境）。
    Thread-safe: all public methods acquire self._lock.
    """

    _DISPLAY_TO_INTERNAL: Dict[str, str] = {
        'SimpleImageEditor': 'cv2',
        'Step1X-Edit': 'step1x_api',
        'ICEdit': 'icedit',
        'Lumina-DiMOO': 'lumina',
        'Flux.1-Kontext': 'flux_local',
        'FLUX.2 [klein] 4B': 'flux2_local',
        'RotationCorrection': 'rotation',
        'GPT-4o': 'gpt4o',
        'GPT-Image-1': 'gpt_image1',
        'GPT-Image-2': 'gpt_image2',
        'Gemini-Flash-Image': 'gemini',
        'Gemini-Nano': 'gemini_nano',
        'Gemini-Pro': 'gemini_pro',
        'Layered': 'layered',
        'Crop': 'crop',
    }

    def __init__(self, path: str, cfg: Optional[Dict[str, Any]] = None):
        self.path = path
        cfg = cfg or {}
        self._beta_alpha = float(cfg.get('beta_alpha', 1.0))
        self._beta_beta = float(cfg.get('beta_beta', 1.0))
        self._epsilon = float(cfg.get('epsilon', 0.15))
        self._confidence_total_ref = float(cfg.get('confidence_total_ref', 10.0))
        self._explore_least_seen_bonus = float(cfg.get('explore_least_seen_bonus', 0.05))
        self._decay_per_record = float(cfg.get('decay_per_record', 1.0))
        self._min_n_for_summary = int(cfg.get('min_n_for_summary', 1))
        self._bucket_by_image_type = bool(cfg.get('bucket_by_image_type', False))
        mode = str(cfg.get('boost_mode', 'epsilon')).lower().strip()
        self._boost_mode = 'ucb' if mode == 'ucb' else 'epsilon'
        self._ucb_c = float(cfg.get('ucb_c', 0.5))

        self.matrix: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._lock = threading.RLock()
        self._load()
        self._migrate_legacy_keys()

    # ---------- persistence ----------

    def _load(self):
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path, 'r', encoding='utf-8') as f:
                    self.matrix = json.load(f)
                total_entries = sum(len(v) for v in self.matrix.values())
                logger.info(
                    f"[EditorMemory] loaded matrix with {len(self.matrix)} op types, "
                    f"{total_entries} entries from {self.path}"
                )
            except Exception as e:
                logger.warning(f"[EditorMemory] failed to load {self.path}: {e}")
                self.matrix = {}
        else:
            self.matrix = {}

    def _normalize_editor_key(self, editor_tool: str) -> str:
        if editor_tool in self._DISPLAY_TO_INTERNAL:
            return self._DISPLAY_TO_INTERNAL[editor_tool]
        lower = editor_tool.lower().replace('-', '_').replace('.', '_').replace(' ', '_')
        for internal in ('cv2', 'step1x_api', 'icedit', 'lumina', 'flux_local', 'flux2_local',
                         'rotation', 'gpt4o', 'gpt_image1', 'gpt_image2', 'gemini_nano',
                         'gemini_pro', 'gemini', 'layered', 'crop'):
            if internal in lower:
                return internal
        return editor_tool

    def _migrate_legacy_keys(self):
        migrated = False
        with self._lock:
            for op_type in list(self.matrix.keys()):
                editors = self.matrix[op_type]
                new_editors: Dict[str, Dict[str, float]] = {}
                for editor_key, stats in list(editors.items()):
                    normalized = self._normalize_editor_key(editor_key)
                    if normalized != editor_key:
                        migrated = True
                    if normalized in new_editors:
                        existing = new_editors[normalized]
                        existing['success'] += stats.get('success', 0)
                        existing['fail'] += stats.get('fail', 0)
                        existing['total_gain'] += stats.get('total_gain', 0.0)
                    else:
                        new_editors[normalized] = dict(stats)
                self.matrix[op_type] = new_editors
        if migrated:
            logger.info("[EditorMemory] migrated legacy display-name keys to internal names")

    def _normalize_operation_type(self, operation_type: str) -> str:
        if not operation_type:
            return 'other'
        t = str(operation_type).strip().lower()
        if t in _CANONICAL_OPERATION_TYPES:
            return t
        return _OPERATION_ALIASES.get(t, 'other')

    def _sanitize_category(self, image_category: Optional[str]) -> str:
        if not image_category:
            return 'general'
        c = str(image_category).strip().lower().replace(' ', '_')
        return c if c else 'general'

    def _make_bucket_key(self, operation_type: str, image_category: Optional[str]) -> str:
        op = self._normalize_operation_type(operation_type)
        if not self._bucket_by_image_type:
            return op
        cat = self._sanitize_category(image_category)
        return f"{op}::{cat}"

    def _resolve_row_keys(self, operation_type: str, image_category: Optional[str]) -> List[str]:
        op = self._normalize_operation_type(operation_type)
        keys: List[str] = []
        if self._bucket_by_image_type:
            cat = self._sanitize_category(image_category)
            keys.append(f"{op}::{cat}")
        keys.append(op)
        return keys

    def _row_for_query(
        self, operation_type: str, image_category: Optional[str] = None
    ) -> Dict[str, Dict[str, float]]:
        with self._lock:
            for key in self._resolve_row_keys(operation_type, image_category):
                raw = self.matrix.get(key)
                if not raw:
                    continue
                row = {ed: dict(st) for ed, st in raw.items()}
                if any(
                    float(st.get('success', 0)) + float(st.get('fail', 0)) > 0
                    for st in row.values()
                ):
                    return row
            return {}

    def _row_decay_inplace(self, row: Dict[str, Dict[str, float]]) -> None:
        d = self._decay_per_record
        if d >= 1.0 - 1e-12:
            return
        for st in row.values():
            st['success'] = float(st.get('success', 0)) * d
            st['fail'] = float(st.get('fail', 0)) * d
            st['total_gain'] = float(st.get('total_gain', 0.0)) * d

    def _smoothed_rate(self, stats: Dict[str, float]) -> float:
        s = float(stats.get('success', 0))
        f = float(stats.get('fail', 0))
        denom = s + f + self._beta_alpha + self._beta_beta
        return (s + self._beta_alpha) / denom if denom > 0 else 0.5

    def save(self):
        if not self.path:
            return
        with self._lock:
            matrix_snapshot = {k: dict(v) for k, v in self.matrix.items()}
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.path, 'w', encoding='utf-8') as f:
                json.dump(matrix_snapshot, f, ensure_ascii=False, indent=2)
            logger.info(f"[EditorMemory] saved matrix to {self.path}")
        except Exception as e:
            logger.warning(f"[EditorMemory] failed to save: {e}")

    # ---------- record ----------

    def record(self, operation_type: str, editor_tool: str,
               success: bool, score_change: float,
               image_category: Optional[str] = None):
        editor_tool = self._normalize_editor_key(editor_tool)
        op_norm = self._normalize_operation_type(operation_type)
        if not op_norm or not editor_tool or editor_tool == 'unknown':
            return
        bucket_key = self._make_bucket_key(
            op_norm,
            image_category if self._bucket_by_image_type else None,
        )
        with self._lock:
            if bucket_key not in self.matrix:
                self.matrix[bucket_key] = {}
            row = self.matrix[bucket_key]
            self._row_decay_inplace(row)
            if editor_tool not in row:
                row[editor_tool] = {"success": 0, "fail": 0, "total_gain": 0.0}
            entry = row[editor_tool]
            if success:
                entry["success"] = float(entry["success"]) + 1
            else:
                entry["fail"] = float(entry["fail"]) + 1
            entry["total_gain"] = float(entry.get("total_gain", 0.0)) + score_change

    # ---------- query ----------

    def get_editor_preference(self, operation_type: str,
                              image_category: Optional[str] = None) -> List[tuple]:
        editors = self._row_for_query(operation_type, image_category)
        results = []
        for editor, stats in editors.items():
            total = float(stats["success"]) + float(stats["fail"])
            if total <= 0:
                continue
            rate_smoothed = self._smoothed_rate(stats)
            avg_gain = float(stats["total_gain"]) / total
            results.append((editor, rate_smoothed, avg_gain, total))

        results.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return results

    def _boost_scores_ucb(self, prefs: List[tuple]) -> Dict[str, float]:
        """prefs: (editor, rate_smoothed, avg_gain, total)"""
        n_sum = sum(max(1e-6, float(p[3])) for p in prefs)
        raw: Dict[str, float] = {}
        for editor, rate_s, _avg_gain, total in prefs:
            t = max(1e-6, float(total))
            bonus = self._ucb_c * math.sqrt(math.log(max(2.0, n_sum)) / t)
            raw[editor] = rate_s + bonus
        lo, hi = min(raw.values()), max(raw.values())
        span = hi - lo + 1e-6
        return {ed: (raw[ed] - lo) / span for ed in raw}

    def get_boost_scores(self, operation_type: str,
                         image_category: Optional[str] = None) -> Dict[str, float]:
        prefs = self.get_editor_preference(operation_type, image_category)
        if not prefs:
            return {}
        if self._boost_mode == 'ucb':
            boosts = self._boost_scores_ucb(prefs)
            least_seen = min(prefs, key=lambda x: x[3])[0]
            boosts[least_seen] = min(
                1.0, boosts.get(least_seen, 0.0) + self._explore_least_seen_bonus
            )
            return boosts
        boosts: Dict[str, float] = {}
        n_editors = max(1, len(prefs))
        eps = self._epsilon
        ref = max(self._confidence_total_ref, 1e-6)
        for editor, rate_s, _avg_gain, total in prefs:
            confidence = min(1.0, float(total) / ref)
            exploit = max(0.0, rate_s * confidence)
            explore = eps / n_editors
            boosts[editor] = min(1.0, (1 - eps) * exploit + explore)

        least_seen = min(prefs, key=lambda x: x[3])[0]
        boosts[least_seen] = min(
            1.0, boosts.get(least_seen, 0.0) + self._explore_least_seen_bonus
        )
        return boosts

    # ---------- guidance text ----------

    def build_summary_text(self) -> str:
        with self._lock:
            matrix_snapshot = {k: dict(v) for k, v in self.matrix.items()}
        if not matrix_snapshot:
            return ""
        total_records = sum(
            float(stats["success"]) + float(stats["fail"])
            for editors in matrix_snapshot.values()
            for stats in editors.values()
        )
        lines = [
            f"## Editor Selection Memory (Long-term, {int(total_records)} records, "
            f"beta=Beta({self._beta_alpha:g},{self._beta_beta:g}))\n",
            "Best editor per bucket (smoothed success rate; higher is better):\n",
        ]
        min_n = max(1, self._min_n_for_summary)
        for bucket_key in sorted(matrix_snapshot.keys()):
            editors = matrix_snapshot[bucket_key]
            total_row = sum(
                float(s.get('success', 0)) + float(s.get('fail', 0))
                for s in editors.values()
            )
            if total_row < min_n:
                continue
            row_prefs: List[tuple] = []
            for editor, stats in editors.items():
                tot = float(stats["success"]) + float(stats["fail"])
                if tot <= 0:
                    continue
                row_prefs.append((
                    editor,
                    self._smoothed_rate(stats),
                    float(stats["total_gain"]) / tot,
                    tot,
                ))
            if not row_prefs:
                continue
            row_prefs.sort(key=lambda x: (x[1], x[2]), reverse=True)
            best_editor, best_rate, best_gain, best_count = row_prefs[0]
            lines.append(
                f"- {bucket_key}: best={best_editor} "
                f"(smoothed_rate={best_rate:.0%}, avg_gain={best_gain:+.4f}, n={best_count:.0f})"
            )
        if len(lines) <= 2:
            return ""
        return "\n".join(lines) + "\n"

    def get_global_stats(self) -> Dict[str, Any]:
        with self._lock:
            matrix_snapshot = {k: dict(v) for k, v in self.matrix.items()}
        if not matrix_snapshot:
            return {}
        total_success = 0.0
        total_fail = 0.0
        total_gain = 0.0
        for editors in matrix_snapshot.values():
            for stats in editors.values():
                total_success += float(stats["success"])
                total_fail += float(stats["fail"])
                total_gain += float(stats["total_gain"])
        total = total_success + total_fail
        return {
            'total_records': total,
            'overall_success_rate': total_success / total if total else 0,
            'avg_gain': total_gain / total if total else 0,
            'operation_types': len(matrix_snapshot),
        }


# ==================== Archetype Memory ====================

class ArchetypeMemory:
    """
    Distilled knowledge from clustered episodes.

    Periodically clusters processed images by quality_profile + scene_description keywords
    into "archetypes". For each archetype it stores the best and worst editing recipes.

    改进: 使用增量更新而非全量重建，避免大量 episodes 时的性能尖刺。
    每 rebuild_interval 个新 episode 时，只对新增的 episodes 所属的 group 进行局部更新。

    Thread-safe: all public methods acquire self._lock.
    """

    # Bump when label/keyword/grouping semantics change so stale on-disk recipes rebuild.
    _SCHEMA_VERSION = 2

    _SCENE_STOPWORDS = frozenset({
        "the", "with", "and", "for", "from", "that", "this", "these", "those",
        "into", "onto", "over", "under", "about", "above", "below", "after",
        "before", "between", "through", "during", "without", "within", "along",
        "across", "around", "among", "against", "their", "there", "here", "where",
        "when", "which", "while", "what", "who", "whom", "whose", "been", "being",
        "have", "has", "had", "were", "was", "are", "is", "was", "will", "would",
        "could", "should", "can", "may", "might", "must", "shall", "does", "did",
        "doing", "done", "not", "nor", "but", "also", "just", "only", "very",
        "more", "most", "some", "any", "all", "each", "every", "other", "another",
        "such", "than", "then", "too", "so", "as", "of", "in", "on", "at", "to",
        "by", "or", "an", "a", "it", "its", "they", "them", "he", "she", "his",
        "her", "our", "your", "my", "we", "you", "i", "me", "image", "photo",
        "picture", "scene", "view", "shot", "camera", "showing", "shows", "show",
        "featuring", "appears", "seem", "seems", "look", "looks", "looking",
        "的", "了", "在", "是", "和", "与", "及", "或", "一个", "一张", "照片",
        "图片", "场景",
    })

    _COARSE_SCENE_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("night", ("night", "dark", "evening", "dusk", "neon", "lowlight", "moon")),
        (
            "portrait",
            ("person", "people", "face", "portrait", "man", "woman", "child", "pet", "dog", "cat"),
        ),
        ("street", ("street", "urban", "city", "road", "building", "architecture", "car")),
        ("indoor", ("indoor", "room", "kitchen", "interior", "table", "food")),
        (
            "landscape",
            ("landscape", "mountain", "forest", "lake", "river", "ocean", "field", "nature", "sky"),
        ),
    )

    def __init__(self, path: str, rebuild_interval: int = 30):
        self.path = path
        self.rebuild_interval = rebuild_interval
        self.archetypes: List[Dict[str, Any]] = []
        self._episodes_since_rebuild = 0
        self._schema_version = self._SCHEMA_VERSION
        self._lock = threading.RLock()
        self._load()

    # ---------- persistence ----------

    def _load(self):
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.archetypes = data.get('archetypes', [])
                    self._episodes_since_rebuild = data.get('episodes_since_rebuild', 0)
                    self._schema_version = int(data.get('schema_version', 1) or 1)
                elif isinstance(data, list):
                    self.archetypes = data
                    self._schema_version = 1
                logger.info(
                    f"[ArchetypeMemory] loaded {len(self.archetypes)} archetypes from {self.path}"
                )
            except Exception as e:
                logger.warning(f"[ArchetypeMemory] failed to load {self.path}: {e}")
                self.archetypes = []
                self._schema_version = 1
        else:
            self.archetypes = []
            self._schema_version = self._SCHEMA_VERSION

    def save(self):
        if not self.path:
            return
        with self._lock:
            payload = {
                'schema_version': self._schema_version,
                'archetypes': list(self.archetypes),
                'episodes_since_rebuild': self._episodes_since_rebuild,
            }
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.path, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            logger.info(
                f"[ArchetypeMemory] saved {len(payload['archetypes'])} archetypes to {self.path}"
            )
        except Exception as e:
            logger.warning(f"[ArchetypeMemory] failed to save: {e}")

    def labels_look_stale(self) -> bool:
        """True when persisted labels/keywords still contain English stopwords."""
        with self._lock:
            arches = list(self.archetypes)
        for arch in arches:
            for w in arch.get("scene_keywords") or []:
                if str(w).strip().lower() in self._SCENE_STOPWORDS:
                    return True
            label = str(arch.get("label") or "")
            if "(" in label and ")" in label:
                inner = label[label.find("(") + 1 : label.rfind(")")]
                for part in inner.replace(",", " ").split():
                    token = part.strip().lower()
                    if token in self._SCENE_STOPWORDS:
                        return True
        return False

    def needs_full_rebuild(self) -> bool:
        if self._schema_version < self._SCHEMA_VERSION:
            return True
        return self.labels_look_stale()

    def ensure_fresh(self, episodic_memory: "EpisodicMemory") -> bool:
        """
        Full rebuild when empty (cold start), schema outdated, or stopword-stained labels.

        Returns True if a rebuild ran.
        """
        episodes_snapshot = episodic_memory.snapshot_episodes()
        if len(episodes_snapshot) < 5:
            return False
        with self._lock:
            empty = not self.archetypes
            dirty = self.needs_full_rebuild()
        if not empty and not dirty:
            return False
        if empty:
            reason = "cold_start"
        elif self._schema_version < self._SCHEMA_VERSION:
            reason = "schema_upgrade"
        else:
            reason = "stale_stopword_labels"
        logger.warning(
            "[ArchetypeMemory] ensure_fresh → full rebuild (%s, episodes=%d)",
            reason,
            len(episodes_snapshot),
        )
        self.rebuild(episodes_snapshot, max_archetypes=10)
        with self._lock:
            self._schema_version = self._SCHEMA_VERSION
            self._episodes_since_rebuild = 0
        self.save()
        return True

    # ---------- rebuild from episodes ----------

    def maybe_rebuild(self, episodic_memory: 'EpisodicMemory') -> bool:
        """
        增量更新: 每 rebuild_interval 个新 episode 触发一次局部更新。
        只重建本轮新增 episodes 涉及的 group_key，其余 archetypes 保持不变。
        首次或 episodes 较少时退化为全量重建。
        """
        if self.ensure_fresh(episodic_memory):
            return True
        with self._lock:
            self._episodes_since_rebuild += 1
            should_rebuild = self._episodes_since_rebuild >= self.rebuild_interval
            since = self._episodes_since_rebuild
            if should_rebuild:
                self._episodes_since_rebuild = 0
        if not should_rebuild:
            # Persist incremental counter so separate CLI runs still reach rebuild_interval.
            self.save()
            return False

        # 直接用 episodic_memory 的快照
        episodes_snapshot = episodic_memory.snapshot_episodes()

        if len(episodes_snapshot) < 5:
            return False

        # 确定本轮新增的 episodes（最近 since 个）
        new_episodes = (
            episodes_snapshot[-since:] if since <= len(episodes_snapshot) else episodes_snapshot
        )
        affected_keys = set()
        for ep in new_episodes:
            affected_keys.add(self._group_key_for_episode(ep))

        # 对受影响的 group_key 进行局部重建
        self._rebuild_groups(episodes_snapshot, affected_keys, max_archetypes=10)
        self.save()
        return True

    @classmethod
    def _tokenize_scene(cls, text: str) -> List[str]:
        raw = (text or "").lower().replace(",", " ").replace(".", " ")
        out = []
        for word in raw.split():
            w = word.strip("\"'`()[]{}:;!?")
            if len(w) <= 2:
                continue
            if w in cls._SCENE_STOPWORDS:
                continue
            out.append(w)
        return out

    @classmethod
    def _coarse_scene_bucket(cls, scene_description: Optional[str]) -> str:
        blob = " ".join(cls._tokenize_scene(scene_description or ""))
        if not blob:
            return "general"
        for name, kws in cls._COARSE_SCENE_RULES:
            if any(k in blob for k in kws):
                return name
        return "general"

    @classmethod
    def _group_key_for_episode(cls, ep: Dict[str, Any]) -> str:
        qp = ep.get("quality_profile") or {}
        overall = qp.get("initial_overall", ep.get("initial_score", 0.5))
        tier = _quality_tier(float(overall or 0.5))
        cat = str(ep.get("image_category") or "general").strip().lower() or "general"
        if cat in ("general", "unknown", ""):
            cat = cls._coarse_scene_bucket(ep.get("scene_description"))
        return f"{tier}_{cat}"

    def _rebuild_groups(self, episodes: List[Dict[str, Any]],
                        affected_keys: Optional[set] = None,
                        max_archetypes: int = 10):
        """
        重建指定 group_keys 的 archetypes（若 affected_keys 为 None 则全量重建）。
        保留未受影响的现有 archetypes，仅替换受影响的部分。
        """
        if len(episodes) < 5:
            return

        # 对所有 episodes 分组（general 过载时按粗场景桶二次分裂）
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ep in episodes:
            groups[self._group_key_for_episode(ep)].append(ep)

        with self._lock:
            # 保留未受影响的现有 archetypes
            if affected_keys is not None:
                # 兼容旧 general 键：局部更新时也刷新同 tier 的 general*
                expand = set(affected_keys)
                for gk in list(affected_keys):
                    tier, _ = self._split_group_key(gk)
                    for candidate in groups:
                        ct, _ = self._split_group_key(candidate)
                        if ct == tier and (
                            candidate in affected_keys
                            or candidate.startswith(f"{tier}_general")
                            or gk.startswith(f"{tier}_general")
                        ):
                            expand.add(candidate)
                affected_keys = expand
                existing = [
                    a for a in self.archetypes
                    if a.get("group_key") not in affected_keys
                ]
            else:
                existing = []

            new_archetypes = list(existing)
            for group_key, members in groups.items():
                if affected_keys is not None and group_key not in affected_keys:
                    continue
                if len(members) < 2:
                    continue
                arch = self._build_archetype(group_key, members)
                if arch:
                    new_archetypes.append(arch)

            new_archetypes.sort(key=lambda x: x['count'], reverse=True)
            self.archetypes = new_archetypes[:max_archetypes]
            logger.info(
                f"[ArchetypeMemory] updated {len(affected_keys or groups)} groups, "
                f"total {len(self.archetypes)} archetypes from {len(episodes)} episodes"
            )

    def rebuild(self, episodes: List[Dict[str, Any]], max_archetypes: int = 10):
        """Full rebuild (kept for backward-compat; prefer maybe_rebuild for incremental updates)."""
        self._rebuild_groups(episodes, affected_keys=None, max_archetypes=max_archetypes)
        with self._lock:
            self._schema_version = self._SCHEMA_VERSION
            self._episodes_since_rebuild = 0

    @classmethod
    def _build_archetype(
        cls, group_key: str, members: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Build a single archetype dict from a list of episode members."""
        centroid: Dict[str, float] = defaultdict(float)
        centroid_count: Dict[str, int] = defaultdict(int)
        scene_word_counts: Dict[str, int] = defaultdict(int)
        improvements = []
        editor_counts: Dict[str, int] = defaultdict(int)

        for ep in members:
            qp = ep.get('quality_profile') or {}
            for dim_key, val in qp.items():
                if isinstance(val, (int, float)):
                    centroid[dim_key] += val
                    centroid_count[dim_key] += 1
            for word in cls._tokenize_scene(ep.get('scene_description') or ''):
                scene_word_counts[word] += 1
            improvements.append(ep.get('total_improvement', 0))
            for step in ep.get('edit_trajectory') or []:
                if not step.get('accepted', True):
                    continue
                ed = str(step.get('editor_tool') or '').strip()
                if ed and ed.lower() not in ('unknown', 'none', ''):
                    # strip compose chains like flux2+layered → first editor
                    editor_counts[ed.split('+')[0]] += 1

        for dim_key in centroid:
            cnt = centroid_count[dim_key]
            if cnt > 0:
                centroid[dim_key] /= cnt

        # content words with frequency >= 2 preferred; else top non-stop singles
        content_words = [
            w for w, c in sorted(scene_word_counts.items(), key=lambda kv: -kv[1])
            if c >= 2
        ]
        if not content_words:
            content_words = sorted(
                scene_word_counts, key=scene_word_counts.get, reverse=True
            )
        top_scene_words = content_words[:8]

        recipes: List[Tuple[List[str], float, List[str]]] = []
        for ep in members:
            traj = ep.get('edit_trajectory', [])
            accepted = [step for step in traj if step.get('accepted', True)]
            seq = [step.get('instruction', '') for step in accepted]
            eds = [
                str(step.get('editor_tool') or '').split('+')[0]
                for step in accepted
                if step.get('editor_tool')
            ]
            if seq:
                recipes.append((seq, ep.get('total_improvement', 0), eds))
            else:
                insts = [s.get('instruction', '') for s in ep.get('successful_instructions', [])]
                eds2 = [
                    str(s.get('editor_tool') or '').split('+')[0]
                    for s in ep.get('successful_instructions', [])
                    if s.get('editor_tool')
                ]
                if insts:
                    recipes.append((insts, ep.get('total_improvement', 0), eds2))

        recipes.sort(key=lambda x: x[1], reverse=True)
        best_recipes = [
            {
                'sequence': r[0][:5],
                'avg_improvement': r[1],
                'editors': [e for e in r[2][:5] if e],
            }
            for r in recipes if r[1] > 0
        ][:3]
        worst_recipes = [
            {
                'sequence': r[0][:5],
                'avg_improvement': r[1],
                'editors': [e for e in r[2][:5] if e],
            }
            for r in recipes[-3:] if r[1] < 0
        ]

        tier, cat = cls._split_group_key(group_key)
        tier_short = tier.replace("_quality", "")
        label = f"{tier_short}_{cat}" if cat else tier_short
        if top_scene_words:
            label += f" ({', '.join(top_scene_words[:3])})"

        top_editors = sorted(editor_counts, key=editor_counts.get, reverse=True)[:5]
        return {
            'label': label,
            'group_key': group_key,
            'centroid_quality': dict(centroid),
            'scene_keywords': top_scene_words,
            'top_editors': top_editors,
            'count': len(members),
            'best_recipes': best_recipes,
            'worst_recipes': worst_recipes,
            'avg_improvement': sum(improvements) / len(improvements) if improvements else 0,
        }

    # ---------- retrieval ----------

    _TIER_PREFIXES = ("low_quality", "medium_quality", "high_quality")

    @classmethod
    def _split_group_key(cls, group_key: str) -> Tuple[str, str]:
        """Parse ``{tier}_{category}`` without treating category underscores as tier."""
        gk = (group_key or "").strip()
        for tier in cls._TIER_PREFIXES:
            prefix = tier + "_"
            if gk.startswith(prefix):
                return tier, gk[len(prefix):] or "general"
        if "_" in gk:
            a, b = gk.split("_", 1)
            return a, b or "general"
        return gk, "general"

    def find_matching_archetype(
        self,
        image_category: str,
        initial_score: float,
        quality_profile: Optional[Dict[str, float]] = None,
        scene_description: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            archetypes_snapshot = list(self.archetypes)

        if not archetypes_snapshot:
            return None

        tier = _quality_tier(initial_score)
        cat = (image_category or "general").strip().lower() or "general"
        if cat in ("general", "unknown"):
            cat = self._coarse_scene_bucket(scene_description)
        query_words = set(self._tokenize_scene(scene_description or ""))
        best_match = None
        best_score = -1.0
        best_cat_exact = False
        best_kw_overlap = 0

        for arch in archetypes_snapshot:
            score = 0.0
            gk_tier, gk_cat = self._split_group_key(arch.get("group_key", ""))
            gk_cat_l = (gk_cat or "general").strip().lower()
            cat_exact = cat == gk_cat_l

            if tier == gk_tier:
                score += 2.0
            if cat_exact:
                score += 3.0
            elif gk_cat_l == "general":
                # general 原型降权：避免吞掉所有图
                score += 0.15
            elif cat == "general":
                score += 0.25

            arch_kws = set(arch.get("scene_keywords") or [])
            kw_overlap = len(query_words & arch_kws) if query_words and arch_kws else 0
            if kw_overlap:
                score += min(2.0, kw_overlap * 0.75)

            if quality_profile and arch.get("centroid_quality"):
                qp_sim = _quality_profile_similarity(
                    quality_profile, arch["centroid_quality"]
                )
                score += qp_sim * 2.0

            score += min(1.0, arch.get("count", 0) / 20.0)

            if score > best_score:
                best_score = score
                best_match = arch
                best_cat_exact = cat_exact
                best_kw_overlap = kw_overlap

        if best_match is None:
            return None

        # 同 category：阈值 2.0；跨具体场景（如 landscape vs portrait）禁止仅靠质量分接近误命中
        # 纯 general 且无 keyword overlap：不放行（避免空转 boost）
        gk_tier, gk_cat = self._split_group_key(best_match.get("group_key", ""))
        gk_cat_l = (gk_cat or "general").strip().lower()
        if gk_cat_l == "general" and cat == "general" and best_kw_overlap <= 0:
            return None
        if best_cat_exact:
            return best_match if best_score >= 2.0 else None
        concrete_mismatch = (
            cat not in ("", "general", "unknown")
            and gk_cat_l not in ("", "general", "unknown")
            and cat != gk_cat_l
        )
        if concrete_mismatch:
            return best_match if (best_kw_overlap >= 2 and best_score >= 4.0) else None
        if best_kw_overlap >= 1 and best_score >= 3.0:
            return best_match
        return best_match if best_score >= 4.0 else None

    # ---------- guidance text ----------

    def build_guidance_text(self, archetype: Dict[str, Any]) -> str:
        if not archetype:
            return ""

        lines = [
            "## Image Archetype Memory (Distilled Long-term Knowledge)\n",
            f"This image matches archetype: \"{archetype['label']}\" "
            f"(based on {archetype.get('count', 0)} similar images processed previously, "
            f"avg improvement={archetype.get('avg_improvement', 0):+.4f}).\n",
            "Prefer these recipes over one-off episodic anecdotes when they conflict.\n",
        ]

        best = archetype.get('best_recipes', [])
        if best:
            lines.append("Best editing recipes for this type of image:")
            for i, recipe in enumerate(best, 1):
                seq = recipe.get('sequence', [])
                imp = recipe.get('avg_improvement', 0)
                eds = recipe.get('editors') or []
                steps_str = ' → '.join(f'"{s[:60]}"' for s in seq[:4])
                ed_str = f" editors={eds}" if eds else ""
                lines.append(f"  {i}. {steps_str} (improvement={imp:+.4f}{ed_str})")

        worst = archetype.get('worst_recipes', [])
        if worst:
            lines.append("\nAvoid these edit patterns (they hurt quality):")
            for i, recipe in enumerate(worst, 1):
                seq = recipe.get('sequence', [])
                imp = recipe.get('avg_improvement', 0)
                steps_str = ' → '.join(f'"{s[:60]}"' for s in seq[:3])
                lines.append(f"  {i}. {steps_str} (improvement={imp:+.4f})")

        lines.append("\nAdapt the above recipes to the current image.\n")
        return "\n".join(lines)

    def build_compact_guidance_text(
        self, archetype: Dict[str, Any], max_chars: int = 320
    ) -> str:
        """Short 2–4 line hint for fast / compact planning prompts."""
        if not archetype:
            return ""
        label = str(archetype.get("label") or "similar images")[:80]
        parts = [f"Archetype ({label}):"]
        best = archetype.get("best_recipes") or []
        if best:
            seq = (best[0].get("sequence") or [])[:2]
            if seq:
                joined = " -> ".join(str(s)[:50] for s in seq)
                parts.append(f"Prefer: {joined}")
        worst = archetype.get("worst_recipes") or []
        if worst:
            seq = (worst[0].get("sequence") or [])[:1]
            if seq:
                parts.append(f"Avoid: {str(seq[0])[:60]}")
        text = " ".join(parts)
        if len(text) > max_chars:
            return text[: max_chars - 3].rstrip() + "..."
        return text

    _RECIPE_EDITOR_RULES: Tuple[Tuple[Tuple[str, ...], Dict[str, float]], ...] = (
        (
            ("crop", "reframe", "framing", "composition", "layout"),
            {"geom_crop": 0.18},
        ),
        (
            ("remove", "clutter", "erase", "inpaint", "delete object"),
            {"nano_banana_2": 0.16, "layered": 0.12, "gpt_image2": 0.08},
        ),
        (
            ("light", "illumination", "glow", "exposure", "lighting", "ambient"),
            {"flux2": 0.12, "flux": 0.08},
        ),
    )

    def infer_editor_boosts(self, archetype: Dict[str, Any]) -> Dict[str, float]:
        """Soft editor boosts: prefer real editor_tool from recipes, else keywords."""
        if not archetype:
            return {}
        boosts: Dict[str, float] = {}

        # 1) empirical editors from best recipes / top_editors
        empiric: Dict[str, int] = defaultdict(int)
        for r in (archetype.get("best_recipes") or [])[:3]:
            for ed in r.get("editors") or []:
                ed = str(ed).split("+")[0].strip()
                if ed and ed.lower() not in ("unknown", "none"):
                    empiric[ed] += 2
        for ed in archetype.get("top_editors") or []:
            ed = str(ed).split("+")[0].strip()
            if ed and ed.lower() not in ("unknown", "none"):
                empiric[ed] += 1
        if empiric:
            ranked = sorted(empiric.items(), key=lambda kv: -kv[1])[:3]
            weights = (0.22, 0.14, 0.08)
            for (name, _), w in zip(ranked, weights):
                boosts[name] = max(boosts.get(name, 0.0), float(w))
            return boosts

        # 2) keyword fallback (weaker than before to avoid geom_crop monopoly)
        blob = " ".join(
            " ".join(str(s) for s in (r.get("sequence") or [])[:4])
            for r in (archetype.get("best_recipes") or [])[:2]
        ).lower()
        if not blob:
            return {}
        for keywords, editors in self._RECIPE_EDITOR_RULES:
            if any(k in blob for k in keywords):
                for name, val in editors.items():
                    boosts[name] = max(boosts.get(name, 0.0), float(val))
        return boosts
