"""
UserPreferenceMemory — Personal Aesthetic Taste Learning for PhotoAgent & Studio.

Learns what the *user* prefers (as distinct from what automated evaluators score):
  - Pairwise candidate selections (winner vs rejected siblings)
  - Starred / favorited results & exports
  - Undos / rejections / deletions
  - Explicit user-authored preference rules (per scene or global)

Design principles:
  - Inspectable & reversible: every learned dimension carries sample count and
    confidence; explicit notes have stable IDs and can be deleted individually;
    the store can be paused or reset cleanly.
  - Scene-aware: tracks preferences per scene category (portrait, landscape,
    night, food, architecture, general) with fallback to global profile.
  - Bounded influence: explicit instructions for the current photo ALWAYS win
    over historical preferences; tie-breaker bonuses apply only AFTER
    faithfulness checks pass.
  - Zero third-party dependencies (pure Python stdlib, thread-safe, 0600 perms).
"""

from __future__ import annotations

import json
import math
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_SIGNAL_WEIGHTS: Dict[str, float] = {
    "select_candidate": 1.5,
    "star": 1.2,
    "export": 0.8,
    "unstar": -0.8,
    "undo": -1.0,
    "reject": -1.0,
    "delete_result": -0.7,
}

_TONE_KEYS = ("exposure", "contrast", "temperature", "vibrance", "clarity", "highlights", "shadows")
_VALID_SCENES = (
    "general",
    "portrait",
    "landscape",
    "night",
    "architecture",
    "indoor_food",
    "food",
    "urban",
)
_SCENE_ALIASES = {
    "street": "architecture",
    "city": "architecture",
    "urban": "architecture",
    "food": "indoor_food",
    "cafe": "indoor_food",
    "indoor": "indoor_food",
    "nature": "landscape",
    "outdoor": "landscape",
    "low_light": "night",
    "human_obj": "portrait",
}
_MAX_EVENTS = 200
_DECAY = 0.94


def normalize_scene(scene: Optional[str]) -> str:
    s = str(scene or "general").strip().lower()
    if not s:
        return "general"
    s = _SCENE_ALIASES.get(s, s)
    return s if s in _VALID_SCENES else "general"


def _clean_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(val) else None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _empty_bucket() -> Dict[str, Any]:
    return {
        "samples": 0,
        "styles": {},          # style_id -> {"score": float, "count": int}
        "luts": {},            # lut_id -> {"score": float, "count": int}
        "gears": {},           # gear -> {"score": float, "count": int}
        "editors": {},         # editor -> {"score": float, "count": int}
        "tones": {},           # key -> {"weighted_sum": float, "weight_sum": float, "count": int}
        "avoid_tags": {},      # tag -> int
    }


class UserPreferenceMemory:
    """Thread-safe, JSON-persisted personal aesthetic preference memory."""

    SCHEMA_VERSION = 1

    def __init__(self, save_path: Optional[str] = None, enabled: bool = True):
        self._lock = threading.RLock()
        self.save_path = Path(save_path) if save_path else None
        self._data: Dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "enabled": bool(enabled),
            "global": _empty_bucket(),
            "scenes": {},
            "notes": [],
            "recent_events": [],
        }
        if self.save_path and self.save_path.exists():
            self._load()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return bool(self._data.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self._data["enabled"] = bool(enabled)
            self._save_unlocked()
            return self._data["enabled"]

    # ---------- persistence ----------

    def _load(self) -> None:
        if not self.save_path:
            return
        try:
            raw = json.loads(self.save_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data["schema_version"] = int(raw.get("schema_version") or self.SCHEMA_VERSION)
                self._data["enabled"] = bool(raw.get("enabled", True))
                self._data["global"] = (
                    raw["global"] if isinstance(raw.get("global"), dict) else _empty_bucket()
                )
                self._data["scenes"] = (
                    raw["scenes"] if isinstance(raw.get("scenes"), dict) else {}
                )
                self._data["notes"] = (
                    raw["notes"] if isinstance(raw.get("notes"), list) else []
                )
                self._data["recent_events"] = (
                    raw["recent_events"] if isinstance(raw.get("recent_events"), list) else []
                )
        except Exception:
            pass

    def _save_unlocked(self) -> None:
        if not self.save_path:
            return
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.save_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            tmp.replace(self.save_path)
        except Exception:
            pass

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()

    def reset(self, keep_notes: bool = False) -> None:
        with self._lock:
            notes = list(self._data.get("notes") or []) if keep_notes else []
            enabled = bool(self._data.get("enabled", True))
            self._data = {
                "schema_version": self.SCHEMA_VERSION,
                "enabled": enabled,
                "global": _empty_bucket(),
                "scenes": {},
                "notes": notes,
                "recent_events": [],
            }
            self._save_unlocked()

    # ---------- explicit rules (notes) ----------

    def add_note(self, text: str, scene: str = "general") -> Dict[str, Any]:
        clean = " ".join(str(text or "").strip().split())
        if not clean:
            raise ValueError("Preference note cannot be empty")
        if len(clean) > 280:
            clean = clean[:280]
        sc = normalize_scene(scene)
        with self._lock:
            notes = self._data.setdefault("notes", [])
            for existing in notes:
                if (
                    existing.get("scene") == sc
                    and str(existing.get("text") or "").lower() == clean.lower()
                ):
                    return dict(existing)
            item = {
                "id": uuid.uuid4().hex[:10],
                "scene": sc,
                "text": clean,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            notes.append(item)
            if len(notes) > 40:
                self._data["notes"] = notes[-40:]
            self._save_unlocked()
            return dict(item)

    def remove_note(self, note_id: str) -> bool:
        target = str(note_id or "").strip()
        if not target:
            return False
        with self._lock:
            notes = self._data.get("notes") or []
            before = len(notes)
            self._data["notes"] = [n for n in notes if n.get("id") != target]
            removed = len(self._data["notes"]) < before
            if removed:
                self._save_unlocked()
            return removed

    # ---------- implicit behavioral feedback ----------

    def _update_ranked(self, mapping: Dict[str, Any], key: str, delta: float) -> None:
        clean = str(key or "").strip()
        if not clean or clean.lower() in ("auto", "unknown", ""):
            return
        entry = mapping.setdefault(clean, {"score": 0.0, "count": 0})
        entry["score"] = round(float(entry.get("score", 0.0)) * _DECAY + delta, 4)
        entry["count"] = int(entry.get("count", 0)) + 1

    def _update_bucket(
        self,
        bucket: Dict[str, Any],
        weight: float,
        *,
        style: Optional[str] = None,
        lut: Optional[str] = None,
        gear: Optional[str] = None,
        editor: Optional[str] = None,
        adjustments: Optional[Mapping[str, Any]] = None,
        avoid_tags: Optional[Sequence[str]] = None,
    ) -> None:
        bucket["samples"] = int(bucket.get("samples", 0)) + 1
        if style:
            self._update_ranked(bucket.setdefault("styles", {}), style, weight)
        if lut and str(lut).strip().lower() not in ("auto", "clean", "none"):
            self._update_ranked(bucket.setdefault("luts", {}), lut, weight)
        if gear and str(gear).strip().lower() != "none":
            self._update_ranked(bucket.setdefault("gears", {}), gear, weight)
        if editor:
            ed_clean = str(editor).split("+")[0].strip()
            if ed_clean and ed_clean != "unknown":
                self._update_ranked(bucket.setdefault("editors", {}), ed_clean, weight)
        if isinstance(adjustments, Mapping) and weight > 0:
            tones = bucket.setdefault("tones", {})
            for tk in _TONE_KEYS:
                val = _clean_float(adjustments.get(tk))
                if val is None:
                    continue
                t_entry = tones.setdefault(
                    tk, {"weighted_sum": 0.0, "weight_sum": 0.0, "count": 0}
                )
                t_entry["weighted_sum"] = round(
                    float(t_entry.get("weighted_sum", 0.0)) * _DECAY + val * weight, 4
                )
                t_entry["weight_sum"] = round(
                    float(t_entry.get("weight_sum", 0.0)) * _DECAY + weight, 4
                )
                t_entry["count"] = int(t_entry.get("count", 0)) + 1
        if weight < 0 and avoid_tags:
            av = bucket.setdefault("avoid_tags", {})
            for tag in avoid_tags:
                t = str(tag or "").strip().lower()
                if t:
                    av[t] = int(av.get(t, 0)) + 1

    def record_feedback(
        self,
        signal: str,
        *,
        scene: str = "general",
        style: Optional[str] = None,
        lut: Optional[str] = None,
        gear: Optional[str] = None,
        editor: Optional[str] = None,
        prompt: str = "",
        adjustments: Optional[Mapping[str, Any]] = None,
        rejected_candidates: Optional[Sequence[Mapping[str, Any]]] = None,
        rejected_siblings: Optional[Sequence[Mapping[str, Any]]] = None,
        avoid_tags: Optional[Sequence[str]] = None,
        note: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Record a user preference signal and persist immediately."""
        sig = str(signal or "").strip().lower()
        weight = _SIGNAL_WEIGHTS.get(sig)
        if weight is None:
            raise ValueError(f"Unsupported preference signal: {signal!r}")
        sibs: List[Mapping[str, Any]] = []
        for src in (rejected_candidates, rejected_siblings):
            if src:
                sibs.extend(x for x in src if isinstance(x, Mapping))

        sc = normalize_scene(scene)
        with self._lock:
            if not self._data.get("enabled", True):
                return None

            global_b = self._data.setdefault("global", _empty_bucket())
            self._update_bucket(
                global_b,
                weight,
                style=style,
                lut=lut,
                gear=gear,
                editor=editor,
                adjustments=adjustments,
                avoid_tags=avoid_tags,
            )
            if sc != "general":
                scene_b = self._data.setdefault("scenes", {}).setdefault(sc, _empty_bucket())
                self._update_bucket(
                    scene_b,
                    weight,
                    style=style,
                    lut=lut,
                    gear=gear,
                    editor=editor,
                    adjustments=adjustments,
                    avoid_tags=avoid_tags,
                )

            # Pairwise negative signal for unchosen siblings on active pick or star
            if sig in ("select_candidate", "star") and sibs:
                neg_w = -0.6 / max(1, len(sibs))
                for rej in sibs:
                    self._update_bucket(
                        global_b,
                        neg_w,
                        style=rej.get("style"),
                        lut=rej.get("lut"),
                        gear=rej.get("gear"),
                        editor=rej.get("editor"),
                    )
                    if sc != "general":
                        scene_b = self._data["scenes"][sc]
                        self._update_bucket(
                            scene_b,
                            neg_w,
                            style=rej.get("style"),
                            lut=rej.get("lut"),
                            gear=rej.get("gear"),
                            editor=rej.get("editor"),
                        )

            ev = {
                "id": uuid.uuid4().hex[:10],
                "signal": sig,
                "weight": weight,
                "scene": sc,
                "style": style or "",
                "lut": lut or "",
                "gear": gear or "",
                "editor": str(editor or "").split("+")[0],
                "prompt": str(prompt or "")[:120],
                "note": str(note or "")[:120],
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            events = self._data.setdefault("recent_events", [])
            events.append(ev)
            if len(events) > _MAX_EVENTS:
                self._data["recent_events"] = events[-_MAX_EVENTS:]

            self._save_unlocked()
            return ev

    # ---------- query & decision support ----------

    @staticmethod
    def _top_ranked(
        mapping: Mapping[str, Any], *, min_score: float = 0.6, top_n: int = 2
    ) -> List[str]:
        items = []
        for k, v in (mapping or {}).items():
            if not isinstance(v, Mapping):
                continue
            sc = float(v.get("score", 0.0))
            if sc >= min_score:
                items.append((sc, int(v.get("count", 0)), str(k)))
        items.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [k for _, _, k in items[:top_n]]

    @staticmethod
    def _bottom_ranked(
        mapping: Mapping[str, Any], *, max_score: float = -0.6, top_n: int = 2
    ) -> List[str]:
        items = []
        for k, v in (mapping or {}).items():
            if not isinstance(v, Mapping):
                continue
            sc = float(v.get("score", 0.0))
            if sc <= max_score:
                items.append((sc, str(k)))
        items.sort(key=lambda x: x[0])
        return [k for _, k in items[:top_n]]

    @staticmethod
    def _tone_descriptions(tones: Mapping[str, Any]) -> List[str]:
        out: List[str] = []
        if not isinstance(tones, Mapping):
            return out

        def _avg(key: str) -> Optional[float]:
            entry = tones.get(key)
            if not isinstance(entry, Mapping) or int(entry.get("count", 0)) < 2:
                return None
            ws = float(entry.get("weight_sum", 0.0))
            if ws <= 1e-6:
                return None
            return float(entry.get("weighted_sum", 0.0)) / ws

        temp = _avg("temperature")
        if temp is not None:
            if temp >= 5.0:
                out.append(f"warmer tone (avg temperature {temp:+.0f})")
            elif temp <= -5.0:
                out.append(f"cooler/cleaner tone (avg temperature {temp:+.0f})")
        vib = _avg("vibrance")
        if vib is not None:
            if vib <= 6.0:
                out.append(f"natural/restrained saturation (avg vibrance {vib:+.0f})")
            elif vib >= 16.0:
                out.append(f"vivid color richness (avg vibrance {vib:+.0f})")
        exp = _avg("exposure")
        if exp is not None:
            if exp >= 0.15:
                out.append(f"brighter airy exposure (avg {exp:+.2f} EV)")
            elif exp <= -0.15:
                out.append(f"moody/controlled exposure (avg {exp:+.2f} EV)")
        con = _avg("contrast")
        if con is not None:
            if con >= 12.0:
                out.append(f"crisp punchy contrast (avg {con:+.0f})")
            elif con <= -5.0:
                out.append(f"softer low-contrast film feel (avg {con:+.0f})")
        return out

    def get_scene_profile(self, scene: str = "general") -> Dict[str, Any]:
        """Return effective preference summary for *scene* (scene-specific + global fallback)."""
        sc = normalize_scene(scene)
        with self._lock:
            if not self._data.get("enabled", True):
                return {
                    "enabled": False,
                    "scene": sc,
                    "samples": 0,
                    "confidence": 0.0,
                    "preferred_styles": [],
                    "avoided_styles": [],
                    "preferred_luts": [],
                    "preferred_gears": [],
                    "preferred_editors": [],
                    "tone_tendencies": [],
                    "avoid_tags": [],
                    "notes": [],
                }
            gb = self._data.get("global") or _empty_bucket()
            sb = (self._data.get("scenes") or {}).get(sc) if sc != "general" else None
            use_scene = isinstance(sb, dict) and int(sb.get("samples", 0)) >= 2
            primary = sb if use_scene else gb

            notes = [
                n for n in (self._data.get("notes") or [])
                if n.get("scene") in ("general", sc)
            ]
            samples = int(primary.get("samples", 0))
            confidence = round(min(1.0, samples / 5.0), 2)
            avoid_tags = [
                k for k, cnt in sorted(
                    (primary.get("avoid_tags") or {}).items(),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
                if int(cnt) >= 2
            ][:4]
            return {
                "enabled": True,
                "scene": sc,
                "source": "scene" if use_scene else "global",
                "samples": samples,
                "confidence": confidence,
                "preferred_styles": self._top_ranked(primary.get("styles", {})),
                "avoided_styles": self._bottom_ranked(primary.get("styles", {})),
                "preferred_luts": self._top_ranked(primary.get("luts", {})),
                "preferred_gears": self._top_ranked(primary.get("gears", {}), top_n=1),
                "preferred_editors": self._top_ranked(primary.get("editors", {}), top_n=3),
                "tone_tendencies": self._tone_descriptions(primary.get("tones", {})),
                "avoid_tags": avoid_tags,
                "notes": notes,
            }

    def format_for_planner(self, scene: str = "general") -> str:
        """Compact, bounded guidance block for VLM planning (empty when no preferences exist)."""
        prof = self.get_scene_profile(scene)
        if not prof.get("enabled"):
            return ""
        lines: List[str] = []
        notes = prof.get("notes") or []
        if notes:
            rules = "; ".join(str(n.get("text", "")) for n in notes[-6:])
            lines.append(f"- Explicit user taste rules: {rules}")
        if prof["samples"] >= 2:
            if prof["preferred_styles"]:
                lines.append(
                    f"- Frequently chosen styles ({prof['scene']}, n={prof['samples']}): "
                    + ", ".join(prof["preferred_styles"])
                )
            if prof["avoided_styles"]:
                avoided = ", ".join(prof["avoided_styles"])
                lines.append(f"- Styles user previously rejected/undid: {avoided}")
            if prof["tone_tendencies"]:
                lines.append("- Learned tonal tendencies: " + "; ".join(prof["tone_tendencies"]))
            if prof["preferred_luts"]:
                lines.append("- Preferred film LUTs: " + ", ".join(prof["preferred_luts"]))
            if prof["avoid_tags"]:
                lines.append("- Avoid based on prior rejections: " + ", ".join(prof["avoid_tags"]))
        if not lines:
            return ""
        header = (
            "## User Aesthetic Preferences (Personal Taste Memory)\n"
            "Apply as soft aesthetic tie-breakers; the user's explicit instruction for the "
            "current photo ALWAYS overrides these historical preferences:"
        )
        return header + "\n" + "\n".join(lines[:6])

    def candidate_bonus(
        self,
        *,
        scene: str = "general",
        style: Optional[str] = None,
        lut: Optional[str] = None,
        gear: Optional[str] = None,
        editor: Optional[str] = None,
        instruction: str = "",
        prompt: str = "",
        max_bonus: float = 0.03,
    ) -> float:
        """Bounded preference tie-breaker in [-max_bonus, +max_bonus] AFTER faithfulness passes."""
        prof = self.get_scene_profile(scene)
        if not prof.get("enabled"):
            return 0.0
        conf = float(prof.get("confidence", 0.0))
        if conf <= 0.0 and not prof.get("notes"):
            return 0.0

        raw = 0.0
        if style and style in prof["preferred_styles"]:
            raw += 0.5
        elif style and style in prof["avoided_styles"]:
            raw -= 0.5
        if lut and lut in prof["preferred_luts"]:
            raw += 0.3
        if gear and gear in prof["preferred_gears"]:
            raw += 0.2
        ed_clean = str(editor or "").split("+")[0].strip()
        if ed_clean and ed_clean in prof["preferred_editors"]:
            raw += 0.3
        inst_l = f"{instruction or ''} {prompt or ''}".lower()
        for tag in prof.get("avoid_tags") or ():
            if tag in inst_l:
                raw -= 0.4
        scaled = raw * max(conf, 0.35 if prof.get("notes") else 0.0) * max_bonus
        return round(max(-max_bonus, min(max_bonus, scaled)), 4)

    def snapshot(self) -> Dict[str, Any]:
        """Full inspectable JSON snapshot for Studio UI & CLI `photoagent memory status`."""
        with self._lock:
            scenes_out = {}
            for sc in sorted((self._data.get("scenes") or {}).keys()):
                scenes_out[sc] = self.get_scene_profile(sc)
            total = int((self._data.get("global") or {}).get("samples", 0))
            return {
                "enabled": bool(self._data.get("enabled", True)),
                "path": str(self.save_path) if self.save_path else "",
                "total_samples": total,
                "total_feedback": total,
                "global": self.get_scene_profile("general"),
                "scenes": scenes_out,
                "notes": list(self._data.get("notes") or []),
                "recent_events": list((self._data.get("recent_events") or [])[-20:]),
            }
