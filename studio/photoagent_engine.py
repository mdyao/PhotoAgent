#!/usr/bin/env python3
"""PhotoAgent orchestration for local CPU, configured inference services and cloud providers."""
import base64
import concurrent.futures
import contextvars
import functools
import math
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import switch_hub
from research.mcts_planner import MCTSConfig, PAPER_MCTS_LIMITS, PhotoAgentMCTSPlanner
from research.executors import ActionExecutor
from research.prompts_and_memory import VLMPerceiver

VLM_BASE_URL = os.environ.get("PHOTOAGENT_VLM_URL", "").rstrip("/")
VLM_MODEL = os.environ.get("PHOTOAGENT_VLM_MODEL", "qwen3-vl-32b")
PAPER_MCTS_URL = (os.environ.get("PHOTOAGENT_PAPER_URL") or os.environ.get("PAPER_MCTS_URL", "")).rstrip("/")
ROOT_DIR = Path(__file__).resolve().parent
GPU_TOKEN_PATH = os.environ.get("PHOTOAGENT_GPU_TOKEN_PATH", "")

_PREF_LOCK = threading.Lock()
_PREF_STORE: Any = None
_PREF_PATH: Optional[str] = None


def _import_user_pref_cls():
    try:
        from photoagent.sub_agents.user_preference_memory import UserPreferenceMemory
        return UserPreferenceMemory
    except ImportError:
        repo_parent = str(ROOT_DIR.parent)
        if repo_parent not in sys.path:
            sys.path.insert(0, repo_parent)
        from photoagent.sub_agents.user_preference_memory import UserPreferenceMemory
        return UserPreferenceMemory


def get_user_pref_memory():
    """Return the Studio UserPreferenceMemory singleton bound to switch_hub.STATE_DIR."""
    global _PREF_STORE, _PREF_PATH
    target_path = str(Path(switch_hub.STATE_DIR) / "user_preferences.json")
    with _PREF_LOCK:
        if _PREF_STORE is None or _PREF_PATH != target_path:
            cls = _import_user_pref_cls()
            _PREF_STORE = cls(target_path)
            _PREF_PATH = target_path
        return _PREF_STORE


def _load_gpu_token() -> str:
    env_tok = os.environ.get("PHOTOAGENT_GPU_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if GPU_TOKEN_PATH:
        return (ROOT_DIR / GPU_TOKEN_PATH).read_text(encoding="utf-8").strip()
    return ""


LOCAL_EDITORS: Dict[str, Dict[str, Any]] = {
    "qwen21": {
        "id": "qwen21",
        "label": "Qwen-Image-2.1-Turbo",
        "short": "Qwen 2.1",
        "url": os.environ.get("PHOTOAGENT_EDITOR_QWEN21_URL", ""),
        "default_steps": 8,
        "desc": "8步极速修图，光影色彩与小红书精修均衡",
    },
    "klein4b": {
        "id": "klein4b",
        "label": "FLUX.2-klein-4B",
        "short": "Klein 4B",
        "url": os.environ.get("PHOTOAGENT_EDITOR_KLEIN_URL", ""),
        "default_steps": 4,
        "desc": "4步蒸馏超快编辑，质感锐利适合快速对比",
    },
    "qwen2511": {
        "id": "qwen2511",
        "label": "Qwen-Image-Edit-2511",
        "short": "Qwen 2511",
        "url": os.environ.get("PHOTOAGENT_EDITOR_QWEN2511_URL", ""),
        "default_steps": 24,
        "desc": "高保真日常修图，对人物身份与场景最忠实",
    },
    "klein9b": {
        "id": "klein9b",
        "label": "FLUX.2-klein-9B",
        "short": "Klein 9B",
        "url": os.environ.get("PHOTOAGENT_EDITOR_KLEIN9B_URL", ""),
        "default_steps": 4,
        "desc": "4步高画质升级版，人物质感、光影与细节远胜 4B",
    },
    "firered11": {
        "id": "firered11",
        "label": "FireRed-Image-Edit-1.1",
        "short": "FireRed 1.1",
        "url": os.environ.get("PHOTOAGENT_EDITOR_FIRERED11_URL", ""),
        "default_steps": 28,
        "desc": "小红书开源 20B 精修模型，人像一致性、肤色妆容与老照修复最强",
    },
    "hidream_o1": {
        "id": "hidream_o1",
        "label": "HiDream-O1-Image",
        "short": "HiDream O1",
        "url": os.environ.get("PHOTOAGENT_EDITOR_HIDREAM_URL", ""),
        "default_steps": 30,
        "desc": "8B 像素级统一 Transformer（无 VAE 损失），高保真人像与细腻纹理",
    },
    "moss_edit": {
        "id": "moss_edit",
        "label": "MOSS-Image-Edit",
        "short": "MOSS Edit",
        "url": os.environ.get("PHOTOAGENT_EDITOR_MOSS_URL", ""),
        "default_steps": 28,
        "desc": "OpenMOSS 5B DiT + KV-Cache 编辑 LoRA，中英文指令与色彩/服装/光影切换强",
    },
    "flux3_klein": {
        "id": "flux3_klein",
        "label": "FLUX.3-Image-Klein",
        "short": "FLUX.3 Klein",
        "url": os.environ.get("PHOTOAGENT_EDITOR_FLUX3_URL", ""),
        "default_steps": 16,
        "desc": "BFL 2026 最新 5.6B + Qwen3-VL 编码器，多轮不漂移、支持多参考图与精细局部修改",
    },
    "qwen21_pro": {
        "id": "qwen21_pro",
        "label": "Qwen-Image-2.1 Pro",
        "short": "Qwen 2.1 Pro",
        "url": os.environ.get("PHOTOAGENT_EDITOR_QWEN21PRO_URL", ""),
        "default_steps": 24,
        "desc": "非蒸馏满血版 Qwen-Image-2.1 (CFG=4.0)，细节质感、光影层次与复杂指令精度远超 Turbo",
    },
    "flux_kontext": {
        "id": "flux_kontext",
        "label": "FLUX.1-Kontext-dev",
        "short": "FLUX Kontext",
        "url": os.environ.get("PHOTOAGENT_EDITOR_KONTEXT_URL", ""),
        "default_steps": 20,
        "desc": "BFL 经典开源上下文编辑模型（论文原版同款底座），适合高一致性光影与横向盲测对比",
    },
    "pil_light": {
        "id": "pil_light",
        "label": "无损调色 / 3D LUT (CPU)",
        "short": "无损调色",
        "url": "",
        "default_steps": 1,
        "desc": "AI 驱动零重绘专业调色 + 19 套开源胶片 3D LUT，100% 保持原像素结构与人脸",
        "cpu_only": True,
    },
}

SCENE_AUTO_ROUTES: Dict[str, Dict[str, Any]] = {
    "portrait": {
        "label": "人像特写",
        "editors": ["flux3_klein", "qwen2511", "firered11", "qwen21_pro"],
        "reason": "人像优先：FLUX.3（最高结构保真）+ Qwen 2511（人物与宠物形态稳健）+ FireRed 1.1（小红书肤色质感）",
    },
    "night": {
        "label": "夜景弱光",
        "editors": ["flux3_klein", "qwen21_pro", "klein9b", "qwen21"],
        "reason": "夜景优先：FLUX.3 + Qwen 2.1 Pro + Klein 9B（暗部纯净无噪点、高光霓虹层次好）",
    },
    "landscape": {
        "label": "自然风光",
        "editors": ["flux3_klein", "klein9b", "qwen21_pro", "flux_kontext"],
        "reason": "风光优先：FLUX.3 + Klein 9B + Qwen 2.1 Pro（天空通透、层次与材质锐利）",
    },
    "architecture": {
        "label": "建筑街拍",
        "editors": ["flux3_klein", "qwen2511", "flux_kontext", "qwen21_pro"],
        "reason": "建筑/街拍优先：FLUX.3 + Qwen 2511 + FLUX Kontext（几何线条稳定、去路人干净）",
    },
    "indoor_food": {
        "label": "室内静物/美食",
        "editors": ["qwen2511", "firered11", "qwen21_pro", "qwen21"],
        "reason": "室内/美食优先：Qwen 2511 + FireRed 1.1 + Qwen 2.1 Pro（去桌面杂物干净、暖调质感佳）",
    },
    "multi_ref": {
        "label": "多参考图融合",
        "editors": ["flux3_klein", "qwen2511", "firered11", "moss_edit"],
        "reason": "多参考图优先：FLUX.3 + Qwen 2511 + FireRed 1.1（原生支持多参考图一致性融合）",
    },
    "general": {
        "label": "综合场景",
        "editors": ["flux3_klein", "qwen21_pro", "qwen2511", "klein9b"],
        "reason": "综合高质组合：FLUX.3 + Qwen 2.1 Pro + Qwen 2511（高保真与美学均衡）",
    },
}


def select_editors_for_scene(
    scene_category: str,
    ready_editors: List[str],
    *,
    gear: str = "standard",
    has_refs: bool = False,
    max_count: int = 3,
    cloud_editors: Optional[Dict[str, dict]] = None,
) -> Tuple[List[str], str]:
    """Scene-aware specialist model router across local services + multi-selected Cloud APIs."""
    cat = "multi_ref" if has_refs else (scene_category if scene_category in SCENE_AUTO_ROUTES else "general")
    spec = SCENE_AUTO_ROUTES[cat]
    cloud_map = cloud_editors or {}
    cloud_ready = [e for e in ready_editors if e in cloud_map]

    # Round-robin across distinct enabled cloud providers so multi-selected cards compete fairly!
    by_prov: Dict[str, List[str]] = {}
    for cid in cloud_ready:
        p_id = str(cloud_map[cid].get("provider_id") or "cloud")
        by_prov.setdefault(p_id, []).append(cid)
    interleaved_cloud: List[str] = []
    round_i = 0
    while True:
        added = False
        for p_list in by_prov.values():
            if round_i < len(p_list):
                interleaved_cloud.append(p_list[round_i])
                added = True
        if not added:
            break
        round_i += 1

    local_picked = [e for e in spec["editors"] if e in ready_editors and e not in cloud_map]
    if interleaved_cloud and local_picked:
        # Hybrid multi-select: blend enabled cloud API models with top local scene specialists
        cloud_quota = min(len(interleaved_cloud), max(1, (max_count + 1) // 2))
        local_quota = max(0, max_count - cloud_quota)
        picked = interleaved_cloud[:cloud_quota] + [e for e in local_picked if e not in interleaved_cloud][:local_quota]
        if len(picked) < max_count:
            for extra in (interleaved_cloud + local_picked):
                if extra not in picked:
                    picked.append(extra)
                if len(picked) >= max_count:
                    break
        cloud_names = " + ".join(cloud_map[c]["short"] for c in picked if c in cloud_map)
        reason = f"多源混合并发（{cloud_names} + 本地场景专精）"
    elif interleaved_cloud:
        picked = interleaved_cloud[:max_count]
        cloud_names = " + ".join(cloud_map[c]["short"] for c in picked)
        reason = f"云端多源并发选模：{cloud_names}"
    else:
        picked = local_picked[:max_count]
        if not picked:
            picked = [e for e in ready_editors if e != "pil_light"][:max_count] or ready_editors[:1]
        reason = spec["reason"]

    if gear == "light" and "pil_light" in ready_editors and "pil_light" not in picked and max_count > 1:
        picked = ["pil_light"] + picked[: max(1, max_count - 1)]
        reason = f"轻精修自动加入「无损调色」对照 + {reason}"
    return picked, reason


def adapt_prompt_for_editor(editor_id: str, base_prompt: str, plan: dict, gear: str) -> str:
    """Tailor edit prompt syntax to each model family's real strengths."""
    p = (base_prompt or "").strip()
    if not p:
        return p
    people_cnt = _parse_strict_int(plan.get("people_count"), 0, 10000, 0)
    if editor_id in ("flux3_klein", "klein9b", "klein4b", "flux_kontext"):
        # FLUX family responds best to crisp, direct, visual English instructions
        guard = (
            "Preserve the exact main subject identity, facial features, pose, and camera framing."
            if people_cnt > 0
            else "Preserve the exact main subject geometry, layout, and scene identity."
        )
        if guard.lower()[:28] not in p.lower():
            return f"{p} {guard}"
        return p
    if editor_id in ("firered11", "qwen2511", "qwen21", "qwen21_pro", "moss_edit"):
        # Qwen / FireRed / MOSS respond well to explicit photorealistic texture + strict identity lock
        extra = (
            "Keep exact facial identity, expression, hands, clothing, and natural skin texture without plastic smoothing; do not add extra people or watermarks."
            if people_cnt > 0
            else "Keep realistic photographic textures, clean natural edges, and true-to-life details without artificial artifacts or added people."
        )
        return f"{p} {extra}"
    if editor_id == "hidream_o1":
        # Pixel-space unified transformer excels at optical fidelity & fine grain
        return f"{p} Maintain pixel-sharp natural textures, clean optical micro-contrast, and exact subject identity."
    return p

GEARS: Dict[str, Dict[str, str]] = {
    "light": {
        "id": "light",
        "label": "轻精修 Light",
        "desc": "仅优化曝光、白平衡、通透感与局部色彩；不裁剪、不增删人物或物体",
        "instruction": (
            "Light natural retouch ONLY: improve exposure, white balance, dynamic range, "
            "clarity, and clean natural color grading. Do NOT crop, do NOT add or remove "
            "any people, animals, or objects, and keep every subject's pose, face, and scene intact."
        ),
    },
    "standard": {
        "id": "standard",
        "label": "小红书精修 Standard",
        "desc": "去杂物与干扰路人、优化光影色调与肤质通透度，严格锁定主角身份与姿态",
        "instruction": (
            "Xiaohongshu-ready aesthetic retouch: clean up distracting background clutter or "
            "distant photobombers, enhance lighting, sky depth, and color harmony, brighten "
            "skin naturally while keeping the main subject's exact identity, face, pose, clothing, "
            "and core setting faithful."
        ),
    },
    "vivid": {
        "id": "vivid",
        "label": "杂志大片 Vivid",
        "desc": "强化光影层次、氛围色调与质感对比，保留主角身份与主场景",
        "instruction": (
            "Editorial magazine-grade retouch: elevate lighting drama, atmospheric depth, "
            "rich tonal contrast, luminous highlights, and refined background polish while "
            "strictly preserving the main subject's face, identity, and recognizable scene."
        ),
    },
    "bold": {
        "id": "bold",
        "label": "创意大片 Bold",
        "desc": "大胆升级光线氛围、天空与电影色调，仍锁定主角身份",
        "instruction": (
            "Bold artistic transformation: create striking cinematic lighting, dramatic sky or "
            "environmental atmosphere, and stylized editorial color grading while strictly "
            "preserving the main subject's facial identity and recognizable core subject."
        ),
    },
}

STYLES: Dict[str, Dict[str, str]] = {
    "auto": {"id": "auto", "label": "自动风格 Auto", "prompt": ""},
    "none": {"id": "none", "label": "自然中性 · 无滤镜",
             "prompt": "Keep natural colors and white balance. Do not apply a stylized look or film filter."},
    "fresh_japanese": {
        "id": "fresh_japanese",
        "label": "清新日系 Fresh Japanese",
        "prompt": (
            "Color style: fresh Japanese look — bright airy exposure, lifted soft shadows, "
            "low contrast, clean slightly cool whites, gentle cyan-green foliage tint, soft pastel palette."
        ),
    },
    "warm_film": {
        "id": "warm_film",
        "label": "暖调胶片 Warm Film",
        "prompt": (
            "Color style: warm analog film look — warm golden tones, rich amber highlights, "
            "gently faded blacks, subtle organic film grain, cozy nostalgic skin tones."
        ),
    },
    "clear_blue": {
        "id": "clear_blue",
        "label": "通透蓝天 Clear Blue",
        "prompt": (
            "Color style: crisp and clear — remove haze, deep clean blue sky with soft clouds, "
            "vivid natural colors, bright sunlight, sharp clarity."
        ),
    },
    "moody_night": {
        "id": "moody_night",
        "label": "氛围夜景 Moody Night",
        "prompt": (
            "Color style: atmospheric night — rich deep blue shadows, glowing warm street and "
            "shop lights, gentle halation around lights, clean noise-free darks, cinematic city-night mood."
        ),
    },
    "soft_portrait": {
        "id": "soft_portrait",
        "label": "柔光人像 Soft Portrait",
        "prompt": (
            "Color style: soft flattering portrait — bright clean natural skin, gentle facial glow, "
            "creamy depth of field, warm-neutral tones, lively eye catchlights, editorial portrait quality."
        ),
    },
    "cinematic": {
        "id": "cinematic",
        "label": "电影感 Cinematic",
        "prompt": (
            "Color style: cinematic film still — sculpted teal-and-orange tonal balance, deep rich "
            "shadows, glowing directional highlights, dramatic depth and atmosphere."
        ),
    },
    "xhs_clean_skin": {
        "id": "xhs_clean_skin",
        "label": "小红书冷白通透 XHS Clean",
        "prompt": (
            "Color style: Xiaohongshu clean luminous portrait — bright transparent cool-neutral "
            "whites, clear translucent healthy skin tone without yellow cast, lifted airy shadows, "
            "crisp delicate detail, fresh modern magazine polish."
        ),
    },
    "french_vintage": {
        "id": "french_vintage",
        "label": "法式复古油画 French Vintage",
        "prompt": (
            "Color style: French vintage painterly look — rich warm olive greens, creamy antique "
            "highlights, velvety deep shadows, romantic soft directional light, refined editorial elegance."
        ),
    },
    "minimal_arch": {
        "id": "minimal_arch",
        "label": "高级灰极简建筑 Minimal Arch",
        "prompt": (
            "Color style: luxury architectural minimalism — clean neutral grays and crisp whites, "
            "controlled muted saturation, sharp geometric lines, balanced shadows, gallery-grade clarity."
        ),
    },
    "gourmet_warm": {
        "id": "gourmet_warm",
        "label": "暗调质感美食 Gourmet Warm",
        "prompt": (
            "Color style: editorial food photography — appetizing warm directional side light, "
            "rich glossy highlights, deep cozy table shadows, true vibrant food colors, crisp texture."
        ),
    },
    "golden_sunset": {
        "id": "golden_sunset",
        "label": "黄金落日氛围 Golden Sunset",
        "prompt": (
            "Color style: warm golden hour sunset — luminous honey-amber rim light, soft peach "
            "sky gradient, warm glowing highlights, gentle dimensional shadows, natural warmth."
        ),
    },
    "bw_editorial": {
        "id": "bw_editorial",
        "label": "高对比黑白纪实 B&W Editorial",
        "prompt": (
            "Color style: fine-art monochrome black and white — rich silver-gelatin tonal range, "
            "deep velvety blacks, luminous clean whites, expressive texture and Leica documentary contrast."
        ),
    },
}

LUT_PRESETS: Dict[str, Dict[str, str]] = {
    "auto": {"id": "auto", "group": "基础", "label": "自动匹配色调风格", "desc": "根据所选色调自动挑最搭的胶片 LUT"},
    "clean": {"id": "clean", "group": "基础", "label": "纯净自动调色（无滤镜）", "desc": "仅做白平衡、阴影提亮与清晰度优化"},
    "fuji_classic_chrome": {"id": "fuji_classic_chrome", "group": "富士胶片", "label": "富士 Classic Chrome 经典正片", "desc": "低饱和高级纪实街拍"},
    "fuji_classic_neg": {"id": "fuji_classic_neg", "group": "富士胶片", "label": "富士 Classic Neg 经典负片", "desc": "浓郁日系胶片、高对比层次"},
    "fuji_pro_400h": {"id": "fuji_pro_400h", "group": "富士胶片", "label": "富士 Pro 400H 清新日系", "desc": "通透青绿调、空气感人像"},
    "fuji_provia_100f": {"id": "fuji_provia_100f", "group": "富士胶片", "label": "富士 Provia 100F 标准正片", "desc": "色彩还原准确、自然通透"},
    "fuji_velvia_50": {"id": "fuji_velvia_50", "group": "富士胶片", "label": "富士 Velvia 50 浓郁风光", "desc": "蓝天绿树鲜明饱满"},
    "fuji_superia_400": {"id": "fuji_superia_400", "group": "富士胶片", "label": "富士 Superia X-TRA 400", "desc": "经典日常随拍、微绿胶片感"},
    "kodak_portra_400": {"id": "kodak_portra_400", "group": "柯达胶片", "label": "柯达 Portra 400 奶油人像", "desc": "柔和肤色、人像神卷"},
    "kodak_portra_160": {"id": "kodak_portra_160", "group": "柯达胶片", "label": "柯达 Portra 160 细腻淡雅", "desc": "低反差柔和肤质"},
    "kodak_gold_200": {"id": "kodak_gold_200", "group": "柯达胶片", "label": "柯达 Gold 200 暖阳胶片", "desc": "复古暖金、阳光氛围"},
    "kodak_ektar_100": {"id": "kodak_ektar_100", "group": "柯达胶片", "label": "柯达 Ektar 100 锐利高彩", "desc": "鲜明通透、旅行建筑"},
    "cinestill_800t": {"id": "cinestill_800t", "group": "电影与氛围", "label": "CineStill 800T 电影夜景", "desc": "冷青暗部 + 暖霓虹夜景"},
    "cinestill_400d": {"id": "cinestill_400d", "group": "电影与氛围", "label": "CineStill 400D 电影日光", "desc": "柔和暖光电影质感"},
    "slay_portrait": {"id": "slay_portrait", "group": "电影与氛围", "label": "Slay Portrait 柔光人像", "desc": "通透柔润、轻奢人像肤色"},
    "slay_amber": {"id": "slay_amber", "group": "电影与氛围", "label": "Slay Amber 落日琥珀", "desc": "黄金时刻暖调高光"},
    "slay_fade": {"id": "slay_fade", "group": "电影与氛围", "label": "Slay Fade 雾面复古", "desc": "暗部褪色、INS 复古雾感"},
    "slay_film": {"id": "slay_film", "group": "电影与氛围", "label": "Slay Film 青橙电影", "desc": "深邃对比 + 青色暗部电影感"},
    "derby_sunshine": {"id": "derby_sunshine", "group": "电影与氛围", "label": "Derby Sunshine 明媚暖阳", "desc": "轻快明亮夏日晴天"},
    "fuji_acros": {"id": "fuji_acros", "group": "黑白纪实", "label": "富士 Acros 100 II 高级黑白", "desc": "细腻影调单色人文"},
    "ilford_hp5": {"id": "ilford_hp5", "group": "黑白纪实", "label": "伊尔福 HP5 400 纪实黑白", "desc": "经典高宽容度纪实黑白"},
}

_VLM_URI_CACHE_LOCK = threading.Lock()
_VLM_URI_CACHE: Dict[Tuple[str, float], str] = {}


class JobCancelledError(RuntimeError):
    """Raised when a user cancels an in-flight PhotoAgent job."""


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("任务已被用户取消")


def _http_json(url: str, payload: Optional[dict] = None, timeout: float = 120.0, auth: bool = True) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    trusted = any(base and url.startswith(base.rstrip("/") + "/") for base in (
        VLM_BASE_URL, PAPER_MCTS_URL, *(ed["url"] for ed in LOCAL_EDITORS.values())
    ))
    tok = ""
    if auth and trusted:
        tok = _load_gpu_token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with switch_hub.open_outbound(req, timeout=timeout, allow_private=trusted) as resp:
            limit = switch_hub.MAX_JSON_BYTES
            if url.endswith("/edit") or "/paper_jobs/" in url:
                limit += (switch_hub.MAX_IMAGE_BYTES * 4 // 3) * (4 if "/paper_jobs/" in url else 1)
            raw = switch_hub.read_bounded(resp, limit)
            obj = json.loads(raw) if raw.strip() else {}
            return switch_hub.sanitize_response(obj, [tok]) if tok else obj
    except urllib.error.HTTPError as exc:
        exc.close()
        raise RuntimeError(f"本地推理服务 HTTP {exc.code}") from None
    except Exception:
        raise RuntimeError("本地推理服务请求失败或响应超限") from None


def image_file_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def resize_via_helper(image_bytes: bytes, max_side: int = 1280, fmt: str = "jpeg", quality: int = 85) -> Optional[Tuple[bytes, str, int, int]]:
    """Keep thumbnails on the CPU, even when no inference endpoints exist."""
    uri = switch_hub.cpu_resize_bytes_to_jpeg_uri(image_bytes, max_side=max_side, quality=quality)
    return base64.b64decode(uri.split(",", 1)[1]), "image/jpeg", 0, 0


def image_file_to_vlm_data_uri(path: Path, max_side: int = 1280) -> str:
    """Downscale large photos to <=1280px JPEG locally on CPU (~15ms) before sending to VLM."""
    st = path.stat()
    key = (str(path), st.st_mtime)
    with _VLM_URI_CACHE_LOCK:
        cached = _VLM_URI_CACHE.get(key)
        if cached:
            return cached

    raw = path.read_bytes()
    uri = switch_hub.cpu_resize_bytes_to_jpeg_uri(raw, max_side=max_side, quality=85)
    with _VLM_URI_CACHE_LOCK:
        if len(_VLM_URI_CACHE) > 256:
            _VLM_URI_CACHE.clear()
        _VLM_URI_CACHE[key] = uri
    return uri


def _extract_json_block(text: str) -> Optional[dict]:
    text = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def public_editor(ed, available=False):
    return {
        **{k: ed[k] for k in ("id", "label", "short", "desc", "default_steps")},
        "available": bool(available or ed.get("cpu_only")),
        "cpu_only": bool(ed.get("cpu_only")),
    }


def probe_local_services() -> dict:
    def probe(url, models=False):
        if not url:
            return False
        try:
            response = _http_json(url + ("/models" if models else "/health"),
                                  timeout=4.0, auth=models)
            return bool(response.get("data")) if models else response.get("ok") is True
        except Exception:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        vlm = pool.submit(probe, VLM_BASE_URL, True)
        paper = pool.submit(probe, PAPER_MCTS_URL)
        editors = [public_editor(ed, ok) for ed, ok in zip(
            LOCAL_EDITORS.values(), pool.map(probe, (ed["url"] for ed in LOCAL_EDITORS.values()))
        )]
    return {
        "ts": time.time(),
        "vlm": {"id": VLM_MODEL, "label": VLM_MODEL, "online": vlm.result()},
        "paper_mcts_engine": "remote" if PAPER_MCTS_URL else "builtin_inprocess",
        "paper": {"id": "paper_mcts", "label": "PhotoAgent MCTS" if PAPER_MCTS_URL else "MCTS · CPU proxies",
                  "online": not PAPER_MCTS_URL or paper.result()},
        "editors": editors,
        "ready_editors": [ed["id"] for ed in editors if ed["available"]],
        "all_online": vlm.result() and any(ed["available"] and not ed["cpu_only"] for ed in editors),
    }


def _parse_strict_bool(val, default=None):
    if type(val) is bool:
        return val
    if isinstance(val, str):
        return {"true": True, "false": False}.get(val.lower(), default)
    return default


def _parse_strict_float(val, lo, hi, default=None):
    if type(val) not in (str, float, int) or (isinstance(val, str) and "_" in val):
        return default
    try:
        number = float(val)
    except (ValueError, OverflowError):
        return default
    return number if math.isfinite(number) and lo <= number <= hi else default


def _parse_strict_int(val, lo, hi, default=None):
    if isinstance(val, str) and re.fullmatch(r"[+-]?[0-9]{1,18}", val):
        val = int(val)
    return val if type(val) is int and lo <= val <= hi else default


class ProviderUsage:
    def __init__(self):
        self.lock = threading.Lock()
        self.providers = set()
        self.used_cloud_api = False
        self.remote_cost_unknown = False

    def record(self, provider, cloud):
        with self.lock:
            self.providers.add(provider)
            self.remote_cost_unknown |= cloud is None
            self.used_cloud_api |= cloud is True

    def summary(self):
        with self.lock:
            unknown = self.remote_cost_unknown and not self.used_cloud_api
            return {"providers_used": sorted(self.providers),
                    "used_cloud_api": None if unknown else self.used_cloud_api,
                    "zero_api_cost": None if unknown else not self.used_cloud_api}


USAGE = contextvars.ContextVar("photoagent_usage", default=None)


def _record_provider(provider, cloud=False):
    usage = USAGE.get()
    if usage is not None:
        usage.record(provider, cloud)


def _track_run(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        usage = USAGE.get() or ProviderUsage()
        token = USAGE.set(usage)
        try:
            result = fn(*args, **kwargs)
            summary = usage.summary()
            if result.get("used_cloud_api") is True:
                summary.update(used_cloud_api=True, zero_api_cost=False)
            result.update(summary)
            return result
        finally:
            USAGE.reset(token)
    return run


def _local_enabled():
    return (switch_hub.get_switch_context() or {}).get("local_enabled", True) is True


def _call_local_vlm_direct(messages: List[dict], temperature: float = 0.3, max_tokens: int = 1200,
                           top_p: Optional[float] = None) -> str:
    if not VLM_BASE_URL or not _local_enabled():
        raise RuntimeError("本地视觉服务未启用")
    _record_provider("local_vlm")
    payload = {
        "model": VLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    res = _http_json(f"{VLM_BASE_URL}/chat/completions", payload=payload, timeout=120.0, auth=True)
    choices = res.get("choices") or []
    if not choices:
        raise RuntimeError("Local VLM returned empty choices")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return re.sub(r"<think>.*?</think>", "", str(content), flags=re.DOTALL).strip()


def call_vlm(messages: List[dict], temperature: float = 0.3, max_tokens: int = 1200,
             role: str = "planner", top_p: Optional[float] = None) -> str:
    """Invoke active VLM with multi-provider Switch priority & automatic failover."""
    ctx = switch_hub.get_switch_context()
    chain = switch_hub.build_vlm_failover_chain(ctx, role=role, local_vlm_caller=_call_local_vlm_direct)
    if not chain:
        raise RuntimeError("未启用任何包含视觉模型 (VLM) 的供应商，请在顶栏「模型源 Switch」中勾选至少一个 VLM 源")
    errors: List[str] = []
    for label, fn in chain:
        try:
            if fn is not _call_local_vlm_direct:
                _record_provider(getattr(fn, "provider_id", label), True)
            if top_p is not None:
                return fn(messages, temperature, max_tokens, top_p=top_p)
            return fn(messages, temperature, max_tokens)
        except Exception:
            errors.append(f"{label}: 调用失败")
    raise RuntimeError("所有已勾选的 VLM 均调用失败 — " + " | ".join(errors)[:360])


def score_ugc_reward(image_path: Path) -> Optional[float]:
    if not PAPER_MCTS_URL or not _local_enabled():
        return None
    _record_provider("local_reward")
    b64 = image_file_to_base64(image_path)
    for attempt in range(2):
        try:
            res = _http_json(
                f"{PAPER_MCTS_URL}/score_ugc",
                payload={"image": b64},
                timeout=8.0,
                auth=True,
            )
            if res.get("ok") and res.get("ugc_rating") is not None:
                score = _parse_strict_float(res["ugc_rating"], -10, 20)
                return round(score, 3) if score is not None else None
        except Exception:
            if attempt == 0:
                time.sleep(0.2)
    return None


def call_pro_color_adjust(image_path: Path, params: dict) -> Tuple[bytes, dict]:
    """Lossless Lightroom Pro color adjustment + 19 Film 3D LUTs on local CPU (<0.25s, zero GPU)."""
    return switch_hub.cpu_pro_color_adjust(image_path, params)


def call_smart_crop(image_path: Path, params: dict) -> Tuple[bytes, dict]:
    """Lossless smart crop + auto horizon level on local CPU (<0.2s, zero GPU)."""
    return switch_hub.cpu_smart_crop(image_path, params)


def call_upscale(image_path: Path, scale: float = 2.0, sharpen: float = 0.40) -> Tuple[bytes, dict]:
    """Lossless 2x detail upscale on local CPU (<0.3s, zero GPU)."""
    return switch_hub.cpu_upscale(image_path, scale=scale, sharpen=sharpen)


def recommend_lossless_adjustments(image_path: Path, style: str = "auto") -> dict:
    """Use local Qwen3-VL-32B to recommend Lightroom Pro sliders + best 3D LUT for this photo."""
    lut_list = ", ".join(k for k in LUT_PRESETS if k not in ("auto",))
    style_hint = STYLES.get(style, {}).get("prompt", "") or "Choose the most flattering natural photography tone."
    prompt = f"""Analyze this photograph's exposure, dynamic range, white balance, and color harmony.
Target mood: {style} ({style_hint})
Recommend conservative, tasteful non-destructive Lightroom slider adjustments in STRICT JSON ONLY:
{{
  "exposure": number between -1.2 and +1.2,
  "contrast": integer between -35 and +35,
  "highlights": integer between -70 and +40,
  "shadows": integer between -40 and +75,
  "temperature": integer between -35 and +35,
  "tint": integer between -20 and +20,
  "vibrance": integer between -20 and +40,
  "clarity": integer between -15 and +35,
  "sharpen": integer between 0 and 45,
  "vignette": integer between 0 and 30,
  "lut": one of [{lut_list}],
  "lut_strength": number between 0.0 and 0.85,
  "reason_zh": "1句简明中文说明调色思路"
}}"""
    raw = call_vlm([
        {"role": "system", "content": "You are a master Lightroom colorist. Output STRICT JSON only."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(image_path)}},
                {"type": "text", "text": prompt},
            ],
        },
    ], temperature=0.2, max_tokens=420)
    p = _extract_json_block(raw) or {}
    def _clamp(k, lo, hi, default=0.0):
        return _parse_strict_float(p.get(k), lo, hi, default)
    lut = str(p.get("lut") or "clean").strip()
    if style == "none" or lut not in LUT_PRESETS or lut == "auto":
        lut = "clean"
    return {
        "exposure": round(_clamp("exposure", -1.5, 1.5, 0.1), 2),
        "contrast": int(round(_clamp("contrast", -45, 45, 10))),
        "highlights": int(round(_clamp("highlights", -80, 50, -15))),
        "shadows": int(round(_clamp("shadows", -50, 80, 20))),
        "temperature": int(round(_clamp("temperature", -40, 40, 0))),
        "tint": int(round(_clamp("tint", -25, 25, 0))),
        "vibrance": int(round(_clamp("vibrance", -30, 45, 12))),
        "clarity": int(round(_clamp("clarity", -20, 40, 10))),
        "sharpen": int(round(_clamp("sharpen", 0, 50, 15))),
        "vignette": int(round(_clamp("vignette", 0, 35, 0))),
        "lut": lut,
        "lut_strength": round(_clamp("lut_strength", 0.0, 0.90, 0.55 if lut != "clean" else 0.0), 2),
        "reason_zh": str(p.get("reason_zh") or "已根据画面曝光与色彩特征生成无损调色建议。"),
    }


def decode_service_image(encoded):
    if not isinstance(encoded, str) or len(encoded) > (switch_hub.MAX_IMAGE_BYTES + 2) // 3 * 4:
        raise ValueError("推理图片无效或超限")
    data = base64.b64decode(encoded, validate=True)
    if len(data) > switch_hub.MAX_IMAGE_BYTES:
        raise ValueError("推理图片超限")
    switch_hub.validate_image_bytes(data)
    return data


def call_local_editor(
    editor_id: str,
    image_path: Path,
    prompt: str,
    *,
    ref_image_paths: Optional[List[Path]] = None,
    style: str = "auto",
    lut: str = "auto",
    lut_strength: float = 0.80,
    lossless_adjustments: Optional[dict] = None,
    mask_base64: str = "",
    mask_feather: int = 18,
    mask_invert: bool = False,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    restore_size: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[bytes, dict]:
    if switch_hub.is_api_editor_id(editor_id):
        ctx = switch_hub.get_switch_context() or {}
        ed_spec = active_cloud_editors(ctx).get(editor_id)
        if not ed_spec:
            raise RuntimeError(f"云端改图模型未启用或缺少密钥: {editor_id}")
        return switch_hub.call_cloud_image_editor(
            ed_spec,
            image_path,
            prompt=prompt,
            ref_image_paths=ref_image_paths,
            mask_base64=mask_base64,
            mask_feather=mask_feather,
            mask_invert=mask_invert,
            restore_size=restore_size,
            cancel_event=cancel_event,
        )

    ed = LOCAL_EDITORS.get(editor_id)
    if not ed or not _local_enabled() or ed.get("enabled", True) is not True or not (ed.get("cpu_only") or ed.get("url")):
        raise EditorUnavailable([editor_id])
    if ed.get("cpu_only"):
        if isinstance(lossless_adjustments, dict) and lossless_adjustments:
            adj = dict(lossless_adjustments)
            if lut and lut != "auto":
                adj["lut"] = lut
                adj["lut_strength"] = float(lut_strength)
            img_bytes, meta = call_pro_color_adjust(image_path, adj)
            meta["editor"] = "pil_light"
            meta["editor_label"] = ed["label"]
            meta["seed"] = 0
            meta["steps"] = 1
            meta["infer_width"] = meta.get("width")
            meta["infer_height"] = meta.get("height")
            meta["restored_to_orig"] = False
            meta["lut_strength"] = adj.get("lut_strength", lut_strength)
            return img_bytes, meta
        return switch_hub.cpu_retouch_light(
            image_path,
            style=style,
            lut=lut or "auto",
            strength=float(lut_strength),
        )
    else:
        all_paths = [image_path] + [p for p in (ref_image_paths or []) if p != image_path][:3]
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "steps": steps or ed["default_steps"],
            "restore_size": restore_size,
            "output_format": "png",
        }
        if len(all_paths) > 1:
            payload["images"] = [image_file_to_base64(p) for p in all_paths]
        else:
            payload["image"] = image_file_to_base64(image_path)
        if mask_base64:
            payload["mask_base64"] = mask_base64
            payload["mask_feather"] = int(mask_feather)
            payload["mask_invert"] = bool(mask_invert)
        if seed is not None:
            payload["seed"] = int(seed)
        res = _http_json(f"{ed['url']}/edit", payload=payload, timeout=300.0, auth=True)

    if not res.get("ok") or not res.get("image_base64"):
        raise RuntimeError(f"{editor_id} returned no image")
    img_bytes = decode_service_image(res["image_base64"])
    meta = {
        "editor": editor_id,
        "editor_label": ed["label"],
        "elapsed_sec": res.get("elapsed_sec"),
        "seed": res.get("seed"),
        "steps": res.get("steps") or ed["default_steps"],
        "infer_width": res.get("infer_width") or res.get("width"),
        "infer_height": res.get("infer_height") or res.get("height"),
        "restored_to_orig": bool(res.get("restored_to_orig", False)),
        "masked": bool(res.get("masked", False)),
        "width": res.get("width"),
        "height": res.get("height"),
        "lut": res.get("lut"),
        "lut_strength": res.get("strength"),
    }
    return img_bytes, meta


def diagnose_and_plan(
    image_path: Path,
    user_instruction: str,
    gear: str,
    style: str,
    num_variants: int = 2,
    round_idx: int = 1,
    prev_critique: str = "",
) -> dict:
    gear_spec = GEARS.get(gear, GEARS["standard"])
    style_spec = STYLES.get(style, STYLES["auto"])
    style_list_str = ", ".join(k for k in STYLES if k != "auto")
    lut_list_str = ", ".join(k for k in LUT_PRESETS if k != "auto")

    pref_guidance = ""
    try:
        pref_guidance = get_user_pref_memory().format_for_planner(scene="general")
    except Exception:
        pref_guidance = ""

    sys_prompt = (
        "You are PhotoAgent, an award-winning commercial photographer, colorist, and visual aesthetic planner. "
        "Diagnose lighting, color cast, distracting clutter, and composition with precision, then write crisp, "
        "concrete editing instructions that achieve visible publish-ready improvement while strictly locking subject identity. "
        "Output STRICT JSON only (no markdown outside JSON)."
    )
    user_text = f"""Analyze this photo for Round {round_idx} of retouching.
User instruction: {user_instruction or '(Auto aesthetic retouch — make it look like an award-winning Xiaohongshu / editorial photograph)'}
Gear: {gear} — {gear_spec['instruction']}
Requested style: {style} ({style_spec['prompt'] or 'Choose the single best style from: ' + style_list_str})
{('Previous round critique to improve upon: ' + prev_critique) if prev_critique else ''}
{pref_guidance if pref_guidance else ''}

Return STRICT JSON with keys:
- "scene_category": one of ["portrait", "night", "landscape", "architecture", "indoor_food", "general"]
- "scene_type": short Chinese scene description (e.g. "夜景街拍", "室外人像", "室内咖啡美食")
- "people_count": integer count of visible main people in the original image (0 if none)
- "subject_lock": short Chinese description of the main subject(s) that MUST remain unchanged
- "issues": list of 2-4 concise Chinese aesthetic issues found in the photo
- "chosen_style": one of [{style_list_str}]
- "recommended_lut": one of [{lut_list_str}]
- "lossless_adjustments": object with keys {{exposure (-1.0..1.0), contrast (-30..30), highlights (-60..30), shadows (-30..65), temperature (-30..30), tint (-15..15), vibrance (-15..35), clarity (-10..30), sharpen (0..40), vignette (0..25), lut_strength (0.0..0.80)}} tailored to fix this photo non-destructively
- "plan_summary": 1-2 sentence Chinese summary of your retouching plan
- "edit_prompts": list of {max(1, num_variants)} concise, concrete English image-editing instructions for generative photo-editing models. Each instruction must:
  1. Name SPECIFIC visual fixes grounded in what is actually visible (e.g. recover muddy shadows, neutralize yellow indoor cast, clean specific distracting background clutter/passersby if gear allows, sculpt light & sky depth, refine natural skin luminosity).
  2. Explicitly preserve the main subject's exact face, identity, clothing, pose, and people count.
  3. Never invent extra people, birds, animals, watermarks, fake fog/rain, or relocate the scene.
  Make variants genuinely complementary in tonal/lighting emphasis (e.g. Variant 1: clean balanced natural editorial; Variant 2: richer dramatic light & atmospheric depth; Variant 3: crisp filmic color polish) while obeying the gear and style.
"""
    raw = call_vlm([
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(image_path)}},
                {"type": "text", "text": user_text},
            ],
        },
    ], temperature=0.35, max_tokens=1350)

    parsed = _extract_json_block(raw) or {}
    scene_category = str(parsed.get("scene_category") or "general").strip().lower()
    if scene_category not in SCENE_AUTO_ROUTES:
        scene_category = "general"
    chosen_style = style if style in STYLES and style != "auto" else parsed.get("chosen_style")
    if not isinstance(chosen_style, str) or chosen_style not in STYLES or chosen_style == "auto":
        chosen_style = "none"
    rec_lut = str(parsed.get("recommended_lut") or "clean").strip()
    if chosen_style == "none" or rec_lut not in LUT_PRESETS or rec_lut == "auto":
        rec_lut = "clean"
    style_hint = STYLES.get(chosen_style, {}).get("prompt", "")
    prompts = parsed.get("edit_prompts")
    if not isinstance(prompts, list) or not prompts:
        fallback = f"{user_instruction}. {gear_spec['instruction']} {style_hint}".strip()
        prompts = [fallback]
    prompts = [str(p).strip() for p in prompts if str(p).strip()]
    if not prompts:
        prompts = [f"{gear_spec['instruction']} {style_hint}".strip()]
    if style in STYLES and style != "auto":
        prompts = [p if style_hint in p else f"{p} {style_hint}" for p in prompts]
    while len(prompts) < num_variants:
        prompts.append(prompts[-1])

    raw_adj = parsed.get("lossless_adjustments") if isinstance(parsed.get("lossless_adjustments"), dict) else {}
    lossless_adj = None
    if raw_adj:
        def _c(k, lo, hi, default=0.0):
            return _parse_strict_float(raw_adj.get(k), lo, hi, default)
        lossless_adj = {
            "exposure": round(_c("exposure", -1.2, 1.2, 0.05), 2),
            "contrast": int(round(_c("contrast", -40, 40, 8))),
            "highlights": int(round(_c("highlights", -70, 40, -12))),
            "shadows": int(round(_c("shadows", -40, 70, 18))),
            "temperature": int(round(_c("temperature", -35, 35, 0))),
            "tint": int(round(_c("tint", -20, 20, 0))),
            "vibrance": int(round(_c("vibrance", -25, 40, 10))),
            "clarity": int(round(_c("clarity", -15, 35, 8))),
            "sharpen": int(round(_c("sharpen", 0, 45, 14))),
            "vignette": int(round(_c("vignette", 0, 30, 0))),
            "lut": rec_lut,
            "lut_strength": round(_c("lut_strength", 0.0, 0.85, 0.55 if rec_lut != "clean" else 0.0), 2),
        }

    return {
        "scene_category": scene_category,
        "scene_type": str(parsed.get("scene_type") or "日常摄影"),
        "people_count": _parse_strict_int(parsed.get("people_count"), 0, 10000),
        "subject_lock": str(parsed.get("subject_lock") or "保留原图主体与人物身份"),
        "issues": [str(x) for x in parsed.get("issues", [])][:6] if isinstance(parsed.get("issues"), list) else [],
        "chosen_style": chosen_style,
        "chosen_style_label": STYLES.get(chosen_style, {}).get("label", chosen_style),
        "recommended_lut": rec_lut,
        "lossless_adjustments": lossless_adj,
        "plan_summary": str(parsed.get("plan_summary") or "优化画面曝光、通透度与色彩层次，同时锁定主角与核心场景。"),
        "edit_prompts": prompts[:num_variants],
    }


def judge_candidate_vs_original(
    orig_path: Path,
    cand_path: Path,
    user_instruction: str,
    gear: str,
    expected_people: Optional[int] = None,
    orig_ugc_score: Optional[float] = None,
) -> dict:
    """Strict FAIL-CLOSED pairwise VLM judge + faithfulness veto + parallel UGC-Reward-7B score."""
    gear_removal_rule = (
        "Gear is LIGHT: removing ANY people, background crowds, or objects is forbidden — veto if anything was removed."
        if gear == "light"
        else (
            f"Gear is {gear.upper()}: cleanly removing distracting background passersby, distant crowds, edge photobombers, "
            "or clutter is INTENTIONAL and POSITIVE — do NOT veto for cleaning up background passersby/clutter! "
            "ONLY veto if a MAIN foreground subject was removed/altered, or if NEW people/animals/objects were hallucinated."
        )
    )
    people_hint = (
        f"Expected main foreground people count from original: {expected_people}"
        if expected_people is not None
        else "Determine main foreground people count directly from Image 1 (ORIGINAL)."
    )
    prompt = f"""Compare Image 1 (ORIGINAL) and Image 2 (EDITED CANDIDATE).
Gear: {gear}
User instruction: {user_instruction or 'Auto Xiaohongshu aesthetic retouch'}
{people_hint}
{gear_removal_rule}

Be STRICT about true faithfulness failures:
- Veto if NEW people, crowds, birds, or animals were hallucinated/added, or if a MAIN foreground subject's facial identity/pose was altered (unless bold gear explicitly requested pose change).
- Check anatomical integrity of ALL main people AND animals/pets: veto if extra limbs, tails, paws, hands, or distorted faces/bodies appear.
- Veto if text/signs are garbled, heavy plastic AI artifacts appear, or the setting was relocated to a different place.

Return STRICT JSON ONLY:
{{
  "better_than_original": true or false,
  "aesthetic_score": number 0.0 to 10.0,
  "improvement_delta": number -5.0 to +5.0,
  "people_count_orig": integer,
  "people_count_edit": integer,
  "faithfulness_ok": true or false,
  "veto_reason": "" or short Chinese reason if faithfulness_ok is false,
  "critique_zh": "1-2句简明中文点评：优点与不足",
  "next_refinement_hint": "short English suggestion for a follow-up refinement round"
}}"""
    ugc_cand: Optional[float] = None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_ugc = switch_hub.submit_with_ctx(pool, score_ugc_reward, cand_path)
            f_vlm = switch_hub.submit_with_ctx(
                pool,
                call_vlm,
                [
                    {"role": "system", "content": "You are a strict photography competition judge. Output STRICT JSON only."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Image 1 (ORIGINAL):"},
                            {"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(orig_path)}},
                            {"type": "text", "text": "Image 2 (EDITED CANDIDATE):"},
                            {"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(cand_path)}},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ],
                0.1,
                520,
                "judge",
            )
            raw = f_vlm.result()
            ugc_cand = f_ugc.result()
        parsed = _extract_json_block(raw)
    except Exception:
        return {
            "better_than_original": False,
            "aesthetic_score": 0.0,
            "improvement_delta": 0.0,
            "ugc_score": ugc_cand,
            "ugc_delta": round(ugc_cand - orig_ugc_score, 3) if (ugc_cand is not None and orig_ugc_score is not None) else None,
            "faithfulness_ok": False,
            "veto_reason": "VLM 评判调用失败（严格模式拒绝放行）",
            "critique_zh": "评判调用失败，未自动采纳该候选。",
            "next_refinement_hint": "",
        }

    parsed = parsed or {}
    faith_ok = _parse_strict_bool(parsed.get("faithfulness_ok"))
    better_ok = _parse_strict_bool(parsed.get("better_than_original"))
    score = _parse_strict_float(parsed.get("aesthetic_score"), 0, 10)
    delta = _parse_strict_float(parsed.get("improvement_delta", 0), -5, 5)
    if None in (faith_ok, better_ok, score, delta):
        return {
            "better_than_original": False,
            "aesthetic_score": 0.0,
            "improvement_delta": 0.0,
            "ugc_score": ugc_cand,
            "ugc_delta": round(ugc_cand - orig_ugc_score, 3) if (ugc_cand is not None and orig_ugc_score is not None) else None,
            "faithfulness_ok": False,
            "veto_reason": "VLM 评判 JSON 缺失必要布尔/评分字段（严格模式拒绝放行）",
            "critique_zh": "评判返回格式异常，按严格保真规则未采纳。",
            "next_refinement_hint": "",
        }

    score, delta = round(score, 2), round(delta, 2)
    p_orig = _parse_strict_int(parsed.get("people_count_orig"), 0, 10000)
    p_edit = _parse_strict_int(parsed.get("people_count_edit"), 0, 10000)
    veto_reason = str(parsed.get("veto_reason") or "").strip()
    if (("people_count_orig" in parsed and p_orig is None)
            or ("people_count_edit" in parsed and p_edit is None)):
        veto_reason = "评判人数格式无效"
    if veto_reason:
        faith_ok = False
    if p_edit is not None:
        if gear == "light":
            ref_cnt = p_orig if p_orig is not None else expected_people
            if ref_cnt is not None and p_edit != ref_cnt:
                faith_ok = False
                if not veto_reason:
                    veto_reason = f"轻精修禁止增减人物（原图 {ref_cnt} 人 → 候选 {p_edit} 人）"
        else:
            if p_orig is not None and p_edit > p_orig:
                faith_ok = False
                if not veto_reason:
                    veto_reason = f"检测到新增幻觉人物（原图 {p_orig} 人 → 候选 {p_edit} 人）"
            elif ((p_orig is not None and p_orig > 0) or (expected_people is not None and expected_people > 0)) and p_edit == 0:
                faith_ok = False
                if not veto_reason:
                    veto_reason = "原图主体人物被误删（候选图人数变为 0）"
    if not faith_ok and not veto_reason:
        veto_reason = "保真检查未通过"

    ugc_delta = round(ugc_cand - orig_ugc_score, 3) if (ugc_cand is not None and orig_ugc_score is not None) else None
    return {
        "better_than_original": better_ok,
        "aesthetic_score": score,
        "improvement_delta": delta,
        "ugc_score": ugc_cand,
        "ugc_orig": orig_ugc_score,
        "ugc_delta": ugc_delta,
        "people_count_orig": p_orig,
        "people_count_edit": p_edit,
        "faithfulness_ok": faith_ok,
        "veto_reason": veto_reason,
        "critique_zh": str(parsed.get("critique_zh") or "已完成保真与美学评估。"),
        "next_refinement_hint": str(parsed.get("next_refinement_hint") or ""),
    }


def compare_candidates_pairwise(
    orig_path: Path,
    cand_a: dict,
    cand_b: dict,
    user_instruction: str,
    gear: str,
) -> Tuple[dict, str]:
    """Head-to-head A-vs-B VLM tournament comparison against the original."""
    prompt = f"""Compare two edited candidates (Image 2 = Candidate A, Image 3 = Candidate B) against Image 1 (ORIGINAL).
Gear: {gear}
User instruction: {user_instruction or 'Best Xiaohongshu / editorial aesthetic retouch'}

Pick strictly ONE winner ("A" or "B") based on:
1. Subject & identity faithfulness to Image 1 (no weird artifacts, no altered faces, no hallucinated objects).
2. Aesthetic quality (lighting, color harmony, clarity, natural look, publish-ready polish).

Return STRICT JSON ONLY:
{{"winner": "A" or "B", "reason_zh": "1句简明中文说明为什么它比另一张更好"}}"""
    try:
        raw = call_vlm([
            {"role": "system", "content": "You are a strict photography judge doing head-to-head comparison. Output STRICT JSON only."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image 1 (ORIGINAL):"},
                    {"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(orig_path)}},
                    {"type": "text", "text": "Image 2 (Candidate A):"},
                    {"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(Path(cand_a["asset"]["abs_path"]))}},
                    {"type": "text", "text": "Image 3 (Candidate B):"},
                    {"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(Path(cand_b["asset"]["abs_path"]))}},
                    {"type": "text", "text": prompt},
                ],
            },
        ], temperature=0.1, max_tokens=260, role="judge")
        parsed = _extract_json_block(raw) or {}
        choice = str(parsed.get("winner") or "").strip().upper()
        reason = str(parsed.get("reason_zh") or "").strip()
        if choice == "A":
            return cand_a, reason
        if choice == "B":
            return cand_b, reason
    except Exception:
        pass
    # Deterministic fallback by numeric score if tournament call failed
    best = max(
        (cand_a, cand_b),
        key=lambda c: (c["judge"]["aesthetic_score"], c["judge"]["improvement_delta"]),
    )
    return best, "按综合评分选出"


def pick_best_by_tournament(
    orig_path: Path,
    faithful_cands: List[dict],
    user_instruction: str,
    gear: str,
    *,
    scene_category: str = "general",
    style: str = "",
) -> Tuple[Optional[dict], str]:
    faithful_cands = [c for c in faithful_cands if passes_vetting(c.get("judge"))]
    if not faithful_cands:
        return None, ""
    if len(faithful_cands) == 1:
        return faithful_cands[0], ""
    try:
        pref_mem = get_user_pref_memory()
    except Exception:
        pref_mem = None

    def _pref_tiebreak(cand: dict) -> float:
        if pref_mem is None or not getattr(pref_mem, "enabled", False):
            return 0.0
        try:
            # candidate_bonus is strictly bounded in [-0.03, +0.03]; scaled to 0..10 (~±0.09 max)
            # so it only breaks near-ties among faithful candidates.
            return 3.0 * float(
                pref_mem.candidate_bonus(
                    scene=cand.get("scene_category") or scene_category or "general",
                    style=cand.get("style") or style or None,
                    lut=cand.get("lut") or None,
                    gear=gear or None,
                    editor=cand.get("editor_id") or cand.get("editor") or None,
                    prompt=cand.get("prompt") or "",
                )
            )
        except Exception:
            return 0.0

    ordered = sorted(
        faithful_cands,
        key=lambda c: (
            c["judge"]["aesthetic_score"]
            + 0.6 * float(c["judge"].get("ugc_delta") or 0.0)
            + _pref_tiebreak(c),
            c["judge"]["improvement_delta"],
        ),
        reverse=True,
    )
    champion = ordered[0]
    last_reason = ""
    for challenger in ordered[1:]:
        champion, reason = compare_candidates_pairwise(orig_path, champion, challenger, user_instruction, gear)
        if reason:
            last_reason = reason
    return champion, last_reason


def chat_with_assistant(
    history: List[dict],
    user_message: str,
    attached_image_path: Optional[Path] = None,
    canvas_summary: str = "",
) -> dict:
    """Local Qwen3-VL-32B chat assistant that inspects selected canvas photos."""
    system_prompt = (
        "你是 PhotoAgent 无限画布工作台的 AI 修图助手。\n"
        "规则：\n"
        "1. 结合当前选中的画布照片给出专业、直接、口语化的摄影与修图建议。\n"
        "2. 只有当用户明确提出执行修图/调色/去路人/换氛围/精修时，才设置 should_retouch=true。\n"
        "3. 如果当前没有选中任何照片，则 should_retouch 必须为 false，并提示用户先在聊天框中附上选中的照片。\n"
        "请严格返回 JSON：\n"
        '{"reply": "给用户的自然中文回复", '
        '"should_retouch": true或false, '
        '"instruction": "若需修图，整理好的具体修图指令", '
        '"gear": "light|standard|vivid|bold", '
        '"style": "auto|none|fresh_japanese|warm_film|clear_blue|moody_night|soft_portrait|cinematic|xhs_clean_skin|french_vintage|minimal_arch|gourmet_warm|golden_sunset|bw_editorial", '
        '"quality": "fast|balanced|best"}'
    )
    messages: List[dict] = [{"role": "system", "content": system_prompt}]
    for item in history[-8:]:
        role = item.get("role")
        text = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and text:
            messages.append({"role": role, "content": text})

    user_parts: List[dict] = []
    if attached_image_path and attached_image_path.exists():
        user_parts.append({"type": "image_url", "image_url": {"url": image_file_to_vlm_data_uri(attached_image_path)}})
    ctx = f"\n[当前画布上下文]\n{canvas_summary}" if canvas_summary else ""
    user_parts.append({"type": "text", "text": f"{user_message}{ctx}"})
    messages.append({"role": "user", "content": user_parts})

    raw = call_vlm(messages, temperature=0.4, max_tokens=900)
    parsed = _extract_json_block(raw)
    if not parsed or "reply" not in parsed:
        return {
            "reply": raw or "已收到，请问你想对这张照片做什么调整？",
            "should_retouch": False,
            "instruction": "",
            "gear": "standard",
            "style": "auto",
            "quality": "fast",
        }
    return {
        "reply": str(parsed.get("reply") or "").strip(),
        "should_retouch": _parse_strict_bool(parsed.get("should_retouch"), False) and (attached_image_path is not None),
        "instruction": str(parsed.get("instruction") or user_message).strip(),
        "gear": parsed.get("gear") if isinstance(parsed.get("gear"), str) and parsed.get("gear") in GEARS else "standard",
        "style": parsed.get("style") if isinstance(parsed.get("style"), str) and parsed.get("style") in STYLES else "auto",
        "quality": parsed.get("quality") if parsed.get("quality") in ("fast", "balanced", "best") else "fast",
    }


class EditorUnavailable(ValueError):
    def __init__(self, ids):
        self.ids = ids
        super().__init__("编辑器未启用或不可用：" + ", ".join(ids))


def active_cloud_editors(ctx):
    return {k: v for k, v in ((ctx or {}).get("cloud_editors") or {}).items()
            if v.get("enabled", True) is True and v.get("available", True) is True
            and (v.get("profile") or {}).get("enabled", True) is True}


def resolve_editors(editors, auto_route, ctx, health, *, masked=False):
    if isinstance(editors, str):
        editors = [editors]
    if editors is None:
        editors = []
    if not isinstance(editors, list) or not all(isinstance(e, str) and e for e in editors):
        raise ValueError("编辑器列表无效")
    automatic = editors == ["auto"] or (not editors and auto_route is True)
    if not automatic and not editors:
        raise ValueError("请选择编辑器或启用 auto 自动选模")
    if len(editors) > 6:
        raise ValueError("每次最多选择 6 个编辑器")
    ready = []
    if (ctx or {}).get("local_enabled", True) is True:
        ready.extend(e for e in health.get("ready_editors", [])
                     if e in LOCAL_EDITORS and e != "pil_light" and LOCAL_EDITORS[e].get("enabled", True) is True)
    ready.extend(active_cloud_editors(ctx))
    if not masked and (ctx or {}).get("local_enabled", True) is True:
        ready.append("pil_light")
    missing = [e for e in editors if e not in ready] if not automatic else []
    if not ready or missing:
        raise EditorUnavailable(missing or editors or ["auto"])
    return (ready if automatic else list(dict.fromkeys(editors))), automatic


def passes_vetting(judge):
    return (isinstance(judge, dict) and judge.get("faithfulness_ok") is True
            and judge.get("better_than_original") is True and not judge.get("veto_reason")
            and _parse_strict_float(judge.get("aesthetic_score"), 0, 10) is not None)


@_track_run
def run_photoagent_pipeline(
    source_image_path: Path,
    save_image_fn: Callable[[bytes, str], dict],
    on_event: Callable[[dict], None],
    *,
    ref_image_paths: Optional[List[Path]] = None,
    user_instruction: str = "",
    gear: str = "standard",
    style: str = "auto",
    lut: str = "auto",
    lut_strength: float = 0.80,
    quality: str = "balanced",
    editors: Optional[List[str]] = None,
    auto_route: bool = False,
    source_node_id: str = "",
    override_prompt: str = "",
    override_seed: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    cached_health: Optional[dict] = None,
) -> dict:
    """Execute PhotoAgent exploration pipeline across multi-selected Local services + Cloud API providers."""
    t_start = time.monotonic()
    _check_cancel(cancel_event)

    ctx = switch_hub.get_switch_context()
    local_enabled = _local_enabled()
    cloud_editors_map = active_cloud_editors(ctx)
    has_cloud_vlm = any(
        (p.get("vlm_planner_model") or p.get("vlm_judge_model")) and p.get("protocol") not in ("fal_ai", "pika_api")
        and p.get("enabled", True) is True
        for p in (ctx or {}).get("profiles", [])
    )
    health = (cached_health or probe_local_services()) if local_enabled else {}
    ready_eds, auto_route = resolve_editors(editors, auto_route, ctx, health)
    if not health.get("vlm", {}).get("online") and not has_cloud_vlm and not override_prompt.strip():
        if ready_eds == ["pil_light"]:
            # CPU-only edits are usable without a planner. No judge means no winner.
            override_prompt = "本地调色"
        else:
            raise RuntimeError("未启用可用的视觉模型，请配置 VLM 或提供手动指令")

    def _ed_meta(eid: str) -> dict:
        if eid in cloud_editors_map:
            return cloud_editors_map[eid]
        return LOCAL_EDITORS.get(eid) or {"id": eid, "label": eid, "short": eid}

    chosen_editors = ready_eds
    if auto_route:
        chosen_editors, _ = select_editors_for_scene(
            "general", ready_eds, gear=gear, cloud_editors=cloud_editors_map
        )

    if override_prompt.strip():
        rounds = 1
        round_editors_list = [chosen_editors[:1]]
    elif quality == "single":
        rounds = 1
        round_editors_list = [chosen_editors[:1]]
    elif quality == "fast":
        rounds = 1
        round_editors_list = [chosen_editors[:6]]
    elif quality == "best":
        rounds = 2
        gen_eds = [e for e in chosen_editors if e != "pil_light"] or chosen_editors
        round_editors_list = [chosen_editors[:6], gen_eds[:2]]
    else:  # balanced
        rounds = 2
        gen_eds = [e for e in chosen_editors if e != "pil_light"] or chosen_editors
        round_editors_list = [chosen_editors[:6], gen_eds[:1]]

    orig_ugc_score = score_ugc_reward(source_image_path) if local_enabled else None

    current_parent_path = source_image_path
    current_parent_node_id = source_node_id
    all_candidates: List[dict] = []
    faithful_winners: List[dict] = []
    prev_critique = ""
    expected_people: Optional[int] = None

    for r_idx in range(1, rounds + 1):
        _check_cancel(cancel_event)
        round_eds = round_editors_list[r_idx - 1]

        if override_prompt.strip() and r_idx == 1:
            plan = {
                "scene_category": "general",
                "scene_type": "手动指令复跑",
                "people_count": 0,
                "subject_lock": "保留原图主体与人物身份",
                "issues": [],
                "chosen_style": style if style in STYLES and style != "auto" else "none",
                "chosen_style_label": STYLES[style if style in STYLES and style != "auto" else "none"]["label"],
                "recommended_lut": "clean",
                "lossless_adjustments": None,
                "plan_summary": f"按指定 Prompt 与 Seed={override_seed if override_seed is not None else '随机'} 直接复跑。",
                "edit_prompts": [override_prompt.strip()],
            }
            on_event({"type": "plan", "round": r_idx, "plan": plan, "message": plan["plan_summary"]})
        else:
            on_event({
                "type": "stage",
                "round": r_idx,
                "stage": "perceive",
                "message": f"第 {r_idx}/{rounds} 轮：视觉大脑 (VLM) 正在诊断画面并规划修图指令…",
            })
            plan = diagnose_and_plan(
                current_parent_path,
                user_instruction=user_instruction,
                gear=gear,
                style=style,
                num_variants=max(3 if auto_route else 1, len(round_eds)),
                round_idx=r_idx,
                prev_critique=prev_critique,
            )
            if r_idx == 1:
                expected_people = plan["people_count"]
                # Scene-Aware Auto-Router across enabled Local + Cloud API models!
                if auto_route and not override_prompt.strip():
                    want_n = 1 if quality == "single" else (3 if quality in ("balanced", "best") else 2)
                    routed_eds, route_reason = select_editors_for_scene(
                        plan.get("scene_category", "general"),
                        ready_eds,
                        gear=gear,
                        has_refs=bool(ref_image_paths),
                        max_count=want_n,
                        cloud_editors=cloud_editors_map,
                    )
                    round_eds = routed_eds
                    gpu_routed = [e for e in routed_eds if e != "pil_light"] or routed_eds
                    if rounds >= 2:
                        round_editors_list[1] = gpu_routed[: (2 if quality == "best" else 1)]
                    plan["auto_route_reason"] = route_reason
                    on_event({
                        "type": "stage",
                        "round": r_idx,
                        "stage": "route",
                        "message": f"🤖 智能选模（{SCENE_AUTO_ROUTES.get(plan['scene_category'], {}).get('label', '综合')}）：{route_reason}",
                    })
            on_event({
                "type": "plan",
                "round": r_idx,
                "plan": plan,
                "message": f"诊断完成（{plan['scene_type']} · {plan['chosen_style_label']}）：{plan['plan_summary']}",
            })

        _check_cancel(cancel_event)
        on_event({
            "type": "stage",
            "round": r_idx,
            "stage": "edit",
            "message": f"第 {r_idx} 轮：正在并发调用 {len(round_eds)} 路模型（{', '.join(_ed_meta(e)['short'] for e in round_eds)}）…",
        })

        def _run_one_editor(idx: int, ed_id: str, raw_prompt_text: str):
            _check_cancel(cancel_event)
            prompt_text = (
                raw_prompt_text
                if (override_prompt.strip() and r_idx == 1)
                else adapt_prompt_for_editor(ed_id, raw_prompt_text, plan, gear)
            )
            if ed_id in cloud_editors_map:
                _record_provider(cloud_editors_map[ed_id].get("provider_id") or ed_id, True)
            else:
                _record_provider(ed_id)
            img_bytes, meta = call_local_editor(
                ed_id,
                current_parent_path,
                prompt_text,
                ref_image_paths=ref_image_paths if r_idx == 1 else None,
                style=plan["chosen_style"],
                lut=lut if (lut and lut != "auto") else (plan.get("recommended_lut") or "auto"),
                lut_strength=lut_strength,
                lossless_adjustments=plan.get("lossless_adjustments") if ed_id == "pil_light" else None,
                seed=override_seed if (r_idx == 1 and idx == 0) else None,
                restore_size=True,
                cancel_event=cancel_event,
            )
            _check_cancel(cancel_event)
            safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ed_id)[:36]
            asset = save_image_fn(img_bytes, f"r{r_idx}_{safe_slug}.png")
            _check_cancel(cancel_event)
            return idx, ed_id, prompt_text, asset, meta

        round_results: List[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(round_eds)) as pool:
            futs = [
                switch_hub.submit_with_ctx(pool, _run_one_editor, i, ed_id, plan["edit_prompts"][i % len(plan["edit_prompts"])])
                for i, ed_id in enumerate(round_eds)
            ]
            for fut in concurrent.futures.as_completed(futs):
                _check_cancel(cancel_event)
                try:
                    idx, ed_id, prompt_text, asset, meta = fut.result()
                    em_info = _ed_meta(ed_id)
                    cand = {
                        "round": r_idx,
                        "variant_index": idx,
                        "parent_node_id": current_parent_node_id,
                        "editor": ed_id,
                        "editor_label": em_info["label"],
                        "editor_short": em_info["short"],
                        "prompt": prompt_text,
                        "asset": asset,
                        "meta": meta,
                        "judge": None,
                        "pairwise_note": "",
                        "is_winner": False,
                    }
                    on_event({
                        "type": "candidate_created",
                        "round": r_idx,
                        "candidate": cand,
                        "message": f"{em_info['short']} 出图完成（{meta.get('elapsed_sec')}s，推理 {meta.get('infer_width')}×{meta.get('infer_height')}），等待保真评委评判…",
                    })
                    round_results.append(cand)
                except JobCancelledError:
                    raise
                except Exception as exc:
                    error = switch_hub.sanitize_response(str(exc), [p.get("api_key") for p in (ctx or {}).get("profiles", [])])
                    on_event({"type": "warning", "round": r_idx, "message": f"单个候选出图失败：{error[:240]}"})

        if not round_results:
            raise RuntimeError(f"第 {r_idx} 轮所有模型均出图失败")

        _check_cancel(cancel_event)
        on_event({
            "type": "stage",
            "round": r_idx,
            "stage": "judge",
            "message": f"第 {r_idx} 轮：视觉保真评委正在执行严格保真审查与美学打分…",
        })

        def _judge_one(cand: dict):
            _check_cancel(cancel_event)
            cand_path = Path(cand["asset"]["abs_path"])
            cand["judge"] = judge_candidate_vs_original(
                source_image_path, cand_path, user_instruction, gear, expected_people,
                orig_ugc_score=orig_ugc_score,
            )
            return cand

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(round_results)) as pool:
            futs_j = [switch_hub.submit_with_ctx(pool, _judge_one, c) for c in round_results]
            judged = [f.result() for f in futs_j]

        for cand in judged:
            _check_cancel(cancel_event)
            on_event({"type": "candidate_judged", "round": r_idx, "candidate": cand})

        all_candidates.extend(judged)

        # STRICT FAIL-CLOSED: candidate must pass faithfulness AND improve on original!
        faithful = [
            c for c in judged
            if passes_vetting(c.get("judge"))
        ]
        if not faithful:
            on_event({
                "type": "warning",
                "round": r_idx,
                "message": f"第 {r_idx} 轮所有候选未通过保真或未明显优于原图（已按严格规则保留原图，不标为胜出成片）。",
            })
            break

        if len(faithful) >= 2:
            on_event({
                "type": "stage",
                "round": r_idx,
                "stage": "tournament",
                "message": f"第 {r_idx} 轮：{len(faithful)} 张候选通过保真初筛，正在进行 A vs B 两两直接对比决胜…",
            })
        round_winner, pair_reason = pick_best_by_tournament(source_image_path, faithful, user_instruction, gear)
        _check_cancel(cancel_event)
        if round_winner:
            round_winner["is_round_winner"] = True
            round_winner["pairwise_note"] = pair_reason
            faithful_winners.append(round_winner)
            note = f"（两两对比：{pair_reason}）" if pair_reason else ""
            on_event({
                "type": "round_winner",
                "round": r_idx,
                "winner": round_winner,
                "message": (
                    f"第 {r_idx} 轮胜出：{round_winner['editor_short']} "
                    f"（{round_winner['judge']['aesthetic_score']:.1f}/10）{note}"
                ),
            })
            if r_idx < rounds:
                current_parent_path = Path(round_winner["asset"]["abs_path"])
                current_parent_node_id = round_winner.get("node_id") or current_parent_node_id
                prev_critique = (
                    f"{round_winner['judge']['critique_zh']} "
                    f"{round_winner['judge'].get('next_refinement_hint', '')}"
                ).strip()

    # Final head-to-head across rounds if multiple rounds yielded faithful winners
    _check_cancel(cancel_event)
    best_overall, final_pair_note = pick_best_by_tournament(source_image_path, faithful_winners, user_instruction, gear)
    _check_cancel(cancel_event)
    if best_overall:
        best_overall["is_winner"] = True
        if final_pair_note and not best_overall.get("pairwise_note"):
            best_overall["pairwise_note"] = final_pair_note

    total_sec = round(time.monotonic() - t_start, 2)
    return {
        "ok": True,
        "total_sec": total_sec,
        "rounds_completed": max((c["round"] for c in all_candidates), default=0),
        "candidates": all_candidates,
        "winner": best_overall,
        "all_vetoed": best_overall is None,
    }


def builtin_paper_planner(config, use_vlm=False, *, cancel_event=None):
    if not use_vlm:
        return PhotoAgentMCTSPlanner(config)
    editors = [key for key, ed in LOCAL_EDITORS.items()
               if _local_enabled() and ed.get("url") and ed.get("enabled", True) is True]
    if config.allow_cloud:
        editors.extend(active_cloud_editors(switch_hub.get_switch_context()))
    def caller(messages, **options):
        if not config.allow_cloud:
            return _call_local_vlm_direct(messages, **options)
        # Capture actual Switch failover attempts even for direct planner callers.
        usage = USAGE.get() or ProviderUsage()
        token = USAGE.set(usage)
        try:
            return call_vlm(messages, **options)
        finally:
            proposer.used_cloud_api |= usage.used_cloud_api
            USAGE.reset(token)

    pref_guidance = ""
    try:
        pref_guidance = get_user_pref_memory().format_for_planner(scene="general")
    except Exception:
        pref_guidance = ""
    proposer = VLMPerceiver(caller, editors, preference_guidance=pref_guidance)
    executor = ActionExecutor(editors, allow_cloud=config.allow_cloud, seed=config.seed, cancel_event=cancel_event)
    return PhotoAgentMCTSPlanner(config, proposer=proposer, executor=executor)


def _validated_remote_rounds(result, max_rounds):
    """Validate the retained score chain before decoding or publishing any round."""
    def scores(obj, before, after):
        for key in (before, after, "improvement"):
            obj[key] = _parse_strict_float(obj.get(key), -10 if key == "improvement" else 0, 10)
            if obj[key] is None:
                raise ValueError("远程 MCTS 评分无效")
        if not math.isclose(obj[after] - obj[before], obj["improvement"], abs_tol=1e-4):
            raise ValueError("远程 MCTS 增益与分差不符")

    if not isinstance(result, dict) or not isinstance(result.get("rounds"), list) or len(result["rounds"]) > max_rounds:
        raise ValueError("远程 MCTS 轮次无效")
    scores(result, "initial_score", "final_score")
    retained = result["initial_score"]
    rows = []
    previous = accepted_count = 0
    for raw in result["rounds"]:
        if not isinstance(raw, dict):
            raise ValueError("远程 MCTS 轮次无效")
        row = {k: raw.get(k) for k in ("round", "editor_tool", "instruction", "score_before",
                                       "score_after", "improvement", "accepted", "image_base64",
                                       "faithfulness_ok")}
        scores(row, "score_before", "score_after")
        number = _parse_strict_int(row["round"], previous + 1, max_rounds)
        if number is None or not math.isclose(row["score_before"], retained, abs_tol=1e-4):
            raise ValueError("远程 MCTS 轮次或起始分与上一轮不符")
        previous = row["round"] = number
        if type(row["accepted"]) is not bool or type(row["faithfulness_ok"]) is not bool:
            raise ValueError("远程 MCTS 评审标记无效")
        if row["accepted"]:
            if (not row["faithfulness_ok"] or row["improvement"] <= 0 or row["score_after"] <= retained
                    or row["score_after"] <= row["score_before"] or not row["image_base64"]):
                raise ValueError("远程 MCTS 接受了未通过保真或未提升的候选")
            retained = row["score_after"]
            accepted_count += 1
        rows.append(row)
    if (not math.isclose(retained, result["final_score"], abs_tol=1e-4)
            or result.get("edits_applied", accepted_count) != accepted_count
            or ("all_reverted" in result and result["all_reverted"] is not (accepted_count == 0))):
        raise ValueError("远程 MCTS 终分或接受轮数不一致")
    for row in rows:
        encoded = row.pop("image_base64")
        if row["accepted"]:
            row["image_bytes"] = decode_service_image(encoded)
    return rows


@_track_run
def run_paper_mcts(
    source_image_path: Path,
    save_image_fn: Optional[Callable[[bytes, str], dict]] = None,
    on_event: Optional[Callable[[dict], None]] = None,
    *,
    user_instruction: str = "",
    max_rounds: int = MCTSConfig.max_rounds,
    max_simulations: int = MCTSConfig.max_simulations,
    max_depth: int = MCTSConfig.max_depth,
    exploration_weight: float = MCTSConfig.exploration_weight,
    simulation_scale: float = MCTSConfig.simulation_scale,
    top_k: int = MCTSConfig.top_k,
    seed: int = MCTSConfig.seed,
    use_vlm: bool = False,
    allow_cloud: bool = False,
    source_node_id: str = "",
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """Route a Paper job and translate accepted full-resolution edits into Studio assets."""
    t_start = time.monotonic()
    _check_cancel(cancel_event)
    on_event = on_event or (lambda event: None)
    config = MCTSConfig(max_rounds, max_simulations, max_depth, exploration_weight,
                        simulation_scale, top_k, seed=seed, allow_cloud=allow_cloud)
    effective = {name: getattr(config, name) for name in PAPER_MCTS_LIMITS}
    effective["seed"] = config.seed
    if not PAPER_MCTS_URL or not _local_enabled():
        _record_provider("builtin_inprocess")
        parent = source_node_id

        def progress(event):
            nonlocal parent
            _check_cancel(cancel_event)
            if event["type"] == "paper_round" and save_image_fn:
                row = event["round_data"]
                raw = base64.b64decode(row["image_base64"], validate=True)
                row["asset"] = save_image_fn(raw, f"paper_r{row['round']}.png")
                row["parent_node_id"] = parent
                clean = {k: v for k, v in row.items() if k != "image_base64"}
                on_event(dict(event, round_data=clean))
                if clean.get("node_id"):
                    parent = row["node_id"] = clean["node_id"]
            else:
                on_event(event)

        try:
            result = builtin_paper_planner(config, use_vlm, cancel_event=cancel_event).run(
                source_image_path, user_instruction, progress, cancel_event)
        except concurrent.futures.CancelledError as exc:
            raise JobCancelledError("MCTS cancelled") from exc
        _check_cancel(cancel_event)
        result["effective_params"]["use_vlm"] = use_vlm
        if save_image_fn:
            result.pop("image_base64", None)
            for row in result["rounds"]:
                row.pop("image_base64", None)
        accepted = [row for row in result["rounds"] if row["accepted"]]
        result.update(ok=True, mode="paper", paper_mcts_engine="builtin_inprocess",
                      total_sec=round(time.monotonic()-t_start, 2), edits_applied=len(accepted),
                      winner=accepted[-1] if accepted else None, all_reverted=not accepted)
        return result

    on_event({
        "type": "stage",
        "stage": "paper_submit",
        "message": (
            f"正在提交到已配置的远程 MCTS 服务（"
            f"{max_rounds} 轮 × {max_simulations} 次模拟）…"
        ),
    })

    _record_provider("paper_mcts", cloud=None)
    submit = _http_json(
        f"{PAPER_MCTS_URL}/paper_edit",
        payload={
            "image": image_file_to_base64(source_image_path),
            "prompt": user_instruction,
            **effective,
        },
        timeout=60.0,
        auth=True,
    )
    pjob_id = submit.get("job_id")
    if not pjob_id:
        raise RuntimeError("论文服务未返回 job_id")

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", str(pjob_id)):
        raise ValueError("论文服务任务编号无效")
    seen_logs = 0
    paper_res = None
    while True:
        if cancel_event is not None and cancel_event.is_set():
            try:
                _http_json(f"{PAPER_MCTS_URL}/paper_cancel/{pjob_id}", payload={}, timeout=8.0, auth=True)
            except Exception:
                pass
            raise JobCancelledError("任务已被用户取消（已通知服务端停止 MCTS）")
        time.sleep(1.8)
        status_res = _http_json(f"{PAPER_MCTS_URL}/paper_jobs/{pjob_id}", timeout=30.0, auth=True)
        logs = status_res.get("logs") or []
        while seen_logs < len(logs):
            on_event({
                "type": "stage",
                "stage": "mcts_running",
                "message": f"MCTS 搜索中（{seen_logs + 1}）",
            })
            seen_logs += 1

        st = status_res.get("status")
        if st == "done":
            paper_res = status_res.get("result") or {}
            break
        if st == "cancelled":
            raise JobCancelledError("论文 MCTS 已取消")
        if st == "error":
            raise RuntimeError("论文 MCTS 运行失败")
        if time.monotonic() - t_start > 1800:
            try:
                _http_json(f"{PAPER_MCTS_URL}/paper_cancel/{pjob_id}", payload={}, timeout=8.0, auth=True)
            except Exception:
                pass
            raise TimeoutError("论文 MCTS 运行超过 30 分钟超时")

    _check_cancel(cancel_event)
    rounds_saved = []
    parent_nid = source_node_id
    last_accepted = None
    for r in _validated_remote_rounds(paper_res, max_rounds):
        _check_cancel(cancel_event)
        if r["accepted"]:
            img_bytes = r.pop("image_bytes")
            tool = r.get("editor_tool") or "paper"
            asset = save_image_fn(img_bytes, f"paper_r{r['round']}.png") if save_image_fn else {}
            _check_cancel(cancel_event)
            r_clean = r
            r_clean["asset"] = asset
            r_clean["parent_node_id"] = parent_nid
            on_event({
                "type": "paper_round",
                "round": r["round"],
                "round_data": r_clean,
                "message": (
                    f"论文 MCTS 第 {r['round']} 轮接受（{tool}）："
                    f"{r['score_before']:.3f} → {r['score_after']:.3f} ({r['improvement']:+.3f})"
                ),
            })
            parent_nid = r_clean.get("node_id") or parent_nid
            last_accepted = r_clean
            rounds_saved.append(r_clean)
        else:
            r_clean = r
            rounds_saved.append(r_clean)
            on_event({
                "type": "warning",
                "round": r.get("round", 0),
                "message": f"论文 MCTS 第 {r.get('round', '?')} 轮未接受，保留上一状态。",
            })

    total_sec = round(time.monotonic() - t_start, 2)
    return {
        "ok": True,
        "mode": "paper",
        "total_sec": total_sec,
        "effective_params": effective,
        "paper_mcts_engine": "remote",
        "initial_score": paper_res.get("initial_score"),
        "final_score": paper_res.get("final_score"),
        "improvement": paper_res.get("improvement"),
        "edits_applied": sum(r["accepted"] for r in rounds_saved),
        "session_exit_kind": paper_res.get("session_exit_kind", ""),
        "rounds": rounds_saved,
        "winner": last_accepted,
        "all_reverted": last_accepted is None,
    }


# Preserve the original Studio entry point for existing integrations.
run_paper_mcts_pipeline = run_paper_mcts
