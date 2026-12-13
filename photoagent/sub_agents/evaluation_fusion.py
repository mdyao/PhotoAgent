"""Pure helpers for evaluator weight resolution and score fusion."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

MIN_IMPROVEMENT_SHORT_KEYS: Tuple[Tuple[str, str], ...] = (
    ("overall", "overall_score"),
    ("clip", "clip_score"),
    ("aesthetic", "aesthetic_score"),
    ("imagereward", "imagereward_score"),
    ("ugc", "ugc_score"),
    ("brisque", "brisque_score"),
    ("instruction", "instruction_follow_score"),
    ("resnet_identity", "resnet_cos_score"),
    ("dino_identity", "resnet_cos_score"),  # legacy alias
    ("arcface", "arcface_sim_score"),
    ("realism", "realism_score"),
    ("preference", "preference_score"),
    ("style_consistency", "style_consistency_score"),
)

MULTIMODAL_VALUE_EVALUATOR_KEYS = frozenset(
    {
        "use_clip",
        "use_aesthetic",
        "use_imagereward",
        "use_brisque",
        "clip_weight",
        "aesthetic_weight",
        "imagereward_weight",
        "brisque_weight",
        "aesthetic_backend",
        "aesthetic_vlm",
    }
)

WEIGHT_ATTRS: Tuple[str, ...] = (
    "weight_clip",
    "weight_aesthetic",
    "weight_imagereward",
    "weight_ugc",
    "weight_brisque",
    "weight_instruction",
    "weight_dino",
    "weight_arcface",
    "weight_realism",
    "weight_preference",
    "weight_style",
)


def uses_legacy_local_weight_format(weights_cfg: Mapping[str, Any]) -> bool:
    """Legacy format is only active when explicit local aggregate weight is present."""
    return "local" in weights_cfg


def resolve_multimodal_value_evaluator_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    legacy = cfg.get("local")
    if isinstance(legacy, Mapping) and legacy:
        return dict(legacy)
    return {k: cfg[k] for k in MULTIMODAL_VALUE_EVALUATOR_KEYS if k in cfg}


def resolve_min_improvement_config(
    config: Mapping[str, Any],
) -> Tuple[Dict[str, float], float]:
    thresholds: Dict[str, float] = {}
    overall_margin = 0.0
    raw_mi = config.get("min_improvement")
    if not isinstance(raw_mi, Mapping):
        return thresholds, overall_margin

    overall_margin_value = raw_mi.get("overall_margin")
    if overall_margin_value is not None:
        try:
            overall_margin = float(overall_margin_value)
        except (TypeError, ValueError):
            overall_margin = 0.0

    for short, detail_key in MIN_IMPROVEMENT_SHORT_KEYS:
        if short not in raw_mi:
            continue
        value = raw_mi[short]
        if value is None:
            continue
        thresholds[detail_key] = float(value)
    return thresholds, overall_margin


def resolve_combined_weights(
    weights_cfg: Mapping[str, Any],
    local_cfg: Mapping[str, Any],
) -> Dict[str, float]:
    if uses_legacy_local_weight_format(weights_cfg):
        local_weight = float(weights_cfg.get("local", 1.0))
        weights = {
            "weight_clip": local_weight * float(local_cfg.get("clip_weight", 0.1)),
            "weight_aesthetic": local_weight
            * float(local_cfg.get("aesthetic_weight", 0.3)),
            "weight_imagereward": local_weight
            * float(local_cfg.get("imagereward_weight", 0.2)),
            "weight_ugc": float(weights_cfg.get("ugc", 1.0)),
            "weight_brisque": local_weight
            * float(local_cfg.get("brisque_weight", 0.0)),
            "weight_instruction": float(weights_cfg.get("instruction", 0.0)),
            "weight_dino": float(
                weights_cfg.get("resnet_identity", weights_cfg.get("dino_identity", 0.0))
            ),
            "weight_arcface": float(weights_cfg.get("arcface", 0.0)),
            "weight_realism": float(weights_cfg.get("realism", 0.0)),
            "weight_preference": float(weights_cfg.get("preference", 0.0)),
            "weight_style": float(weights_cfg.get("style_consistency", 0.0)),
            "weight_local": local_weight,
        }
    else:
        weights = {
            "weight_clip": float(weights_cfg.get("clip", 0.1)),
            "weight_aesthetic": float(weights_cfg.get("aesthetic", 0.3)),
            "weight_imagereward": float(weights_cfg.get("imagereward", 0.2)),
            "weight_ugc": float(weights_cfg.get("ugc", 1.0)),
            "weight_brisque": float(weights_cfg.get("brisque", 0.0)),
            "weight_instruction": float(weights_cfg.get("instruction", 0.0)),
            "weight_dino": float(
                weights_cfg.get("resnet_identity", weights_cfg.get("dino_identity", 0.0))
            ),
            "weight_arcface": float(weights_cfg.get("arcface", 0.0)),
            "weight_realism": float(weights_cfg.get("realism", 0.0)),
            "weight_preference": float(weights_cfg.get("preference", 0.0)),
            "weight_style": float(weights_cfg.get("style_consistency", 0.0)),
        }
        weights["weight_local"] = (
            sum(weights[attr] for attr in WEIGHT_ATTRS) - weights["weight_ugc"]
        )
    return weights


def redistribute_ugc_weight(
    weights: Mapping[str, float],
    enabled_local_weights: Mapping[str, bool],
) -> Dict[str, float]:
    updated = {k: float(v) for k, v in weights.items()}
    freed = float(updated.get("weight_ugc", 0.0))
    if freed <= 1e-12:
        return updated

    eligible = []
    for attr in ("weight_clip", "weight_aesthetic", "weight_imagereward", "weight_brisque"):
        if not enabled_local_weights.get(attr, False):
            continue
        current = float(updated.get(attr, 0.0))
        if current > 1e-12:
            eligible.append((attr, current))

    total = sum(value for _, value in eligible)
    if total <= 1e-12:
        return updated

    for attr, current in eligible:
        updated[attr] = current + freed * (current / total)
    updated["weight_ugc"] = 0.0
    updated["weight_local"] = (
        updated.get("weight_clip", 0.0)
        + updated.get("weight_aesthetic", 0.0)
        + updated.get("weight_imagereward", 0.0)
        + updated.get("weight_brisque", 0.0)
        + updated.get("weight_instruction", 0.0)
        + updated.get("weight_dino", 0.0)
        + updated.get("weight_arcface", 0.0)
        + updated.get("weight_realism", 0.0)
        + updated.get("weight_preference", 0.0)
        + updated.get("weight_style", 0.0)
    )
    return updated


def blend_weighted_scores(
    score_by_weight_attr: Mapping[str, Any], weights: Mapping[str, float]
) -> float:
    numer = 0.0
    denom = 0.0
    for attr, score in score_by_weight_attr.items():
        if score is None:
            continue
        weight = float(weights.get(attr, 0.0))
        if weight <= 0.0:
            continue
        numer += weight * float(score)
        denom += weight
    return float(numer / denom) if denom > 0 else 0.0


def build_combined_score_result(
    *,
    combined: float,
    weights: Mapping[str, float],
    component_scores: Mapping[str, Any],
    failed_regions: list[dict[str, Any]],
    local_scores: Mapping[str, Any],
    ugc_scores: Mapping[str, Any],
    judge_vote_weight: float,
    quality_available: Optional[bool] = None,
    non_id_terms: Optional[Mapping[str, Tuple[float, float]]] = None,
    id_terms: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    def _opt_float(key: str, fallback_key: str = "") -> Any:
        val = component_scores.get(key)
        if val is None and fallback_key:
            val = component_scores.get(fallback_key)
        return float(val) if isinstance(val, (int, float)) else None

    result: Dict[str, Any] = {
        "overall_score": float(combined),
        "weight_clip": float(weights.get("weight_clip", 0.0)),
        "weight_aesthetic": float(weights.get("weight_aesthetic", 0.0)),
        "weight_imagereward": float(weights.get("weight_imagereward", 0.0)),
        "weight_brisque": float(weights.get("weight_brisque", 0.0)),
        "weight_ugc": float(weights.get("weight_ugc", 0.0)),
        "weight_instruction": float(weights.get("weight_instruction", 0.0)),
        "weight_resnet_identity": float(weights.get("weight_dino", 0.0)),
        "weight_arcface": float(weights.get("weight_arcface", 0.0)),
        "weight_realism": float(weights.get("weight_realism", 0.0)),
        "weight_preference": float(weights.get("weight_preference", 0.0)),
        "weight_style_consistency": float(weights.get("weight_style", 0.0)),
        "instruction_follow_score": _opt_float("instruction_follow_score"),
        "resnet_cos_score": _opt_float("resnet_cos_score", "dino_cos_score"),
        "arcface_sim_score": _opt_float("arcface_sim_score"),
        "realism_score": _opt_float("realism_score"),
        "preference_score": _opt_float("preference_score"),
        "style_consistency_score": _opt_float("style_consistency_score"),
        "failed_regions": list(failed_regions),
    }

    for key in (
        "clip_score",
        "aesthetic_score",
        "imagereward_score",
        "brisque_score",
        "clip_weight",
        "aesthetic_weight",
        "imagereward_weight",
    ):
        if key in local_scores:
            val = local_scores[key]
            result[key] = float(val) if isinstance(val, (int, float)) else None

    if "rating" in ugc_scores:
        raw_r = ugc_scores["rating"]
        result["ugc_rating"] = float(raw_r) if isinstance(raw_r, (int, float)) else None
    if "overall_score" in ugc_scores:
        raw_u = ugc_scores["overall_score"]
        result["ugc_score"] = float(raw_u) if isinstance(raw_u, (int, float)) else None
    if "evaluation_time" in ugc_scores:
        result["ugc_eval_time"] = float(ugc_scores["evaluation_time"])

    raw_instr = component_scores.get("instruction_follow_score")
    if judge_vote_weight > 1e-9 and isinstance(raw_instr, (int, float)):
        result["selection_score"] = (
            (1.0 - judge_vote_weight) * float(combined)
            + judge_vote_weight * float(raw_instr)
        )
    else:
        result["selection_score"] = float(combined)

    if quality_available is not None:
        result["quality_available"] = bool(quality_available)
    if non_id_terms is not None:
        result["_non_id_terms"] = {
            str(k): [float(w), float(v)] for k, (w, v) in non_id_terms.items()
        }
    if id_terms is not None:
        result["_id_terms"] = {
            str(k): [float(w), float(v)] for k, (w, v) in id_terms.items()
        }
    return result
