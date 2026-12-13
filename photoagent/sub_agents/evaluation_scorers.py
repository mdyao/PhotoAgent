"""Private scorer implementations extracted from `evaluation.py`."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Mapping, Optional

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def _default_device() -> Any:
    if torch is None:
        return "cpu"
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cuda_ctx_id(device: Any) -> int:
    """insightface ctx_id from a torch device (cuda:N -> N, else -1)."""
    if torch is None or isinstance(device, str):
        s = str(device).strip().lower()
        if s.startswith("cuda"):
            parts = s.split(":", 1)
            return int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
        return -1
    if device.type != "cuda":
        return -1
    idx = device.index
    return int(idx) if idx is not None else 0


class _ResNetPairCosineScorer:
    """用 ImageNet ResNet18 全局池化特征估计编辑前后相似度，越大越保留结构。"""

    def __init__(self, device: Optional[torch.device] = None):
        self._net = None
        self._device = device or _default_device()

    def _lazy_load(self):
        if self._net is not None or torch is None:
            return
        try:
            from torchvision.models import ResNet18_Weights, resnet18

            w = ResNet18_Weights.IMAGENET1K_V1
            net = resnet18(weights=w)
            net.fc = torch.nn.Identity()
            self._net = net.eval().to(self._device)
        except Exception as e:
            logger.warning("ResNet pair scorer unavailable: %s", e)
            self._net = None

    def compute(self, before: Image.Image, after: Image.Image) -> Optional[float]:
        self._lazy_load()
        if torch is None or self._net is None:
            return None
        try:
            from torchvision import transforms

            tfm = transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
            with torch.inference_mode():
                xb = tfm(before.convert("RGB")).unsqueeze(0).to(self._device)
                xa = tfm(after.convert("RGB")).unsqueeze(0).to(self._device)
                fb = self._net(xb).flatten(1)
                fa = self._net(xa).flatten(1)
                cos = float(F.cosine_similarity(fb, fa).item())
            return float(max(0.0, min(1.0, (cos + 1.0) * 0.5)))
        except Exception as e:
            logger.debug("pair cosine failed: %s", e)
            return None


class _LocalInstructionFollowScorer:
    """
    无 API 时的指令达成度启发式 [0,1]。

    - object_remove：几乎无像素变化 -> 低分；有明显变化 -> 中高分
    - composition/crop：有可见变化 -> 中高分
    - 其它：按 mean pixel diff 映射
    """

    def compute(
        self, before: Image.Image, after: Image.Image, instruction: str
    ) -> float:
        text = (instruction or "").lower()
        if before is None or after is None:
            return 0.5
        try:
            b_img = before.convert("RGB")
            a_img = after.convert("RGB")
            size_changed = b_img.size != a_img.size
            if a_img.size != b_img.size:
                a_img = a_img.resize(b_img.size, Image.Resampling.BILINEAR)
            b = np.asarray(b_img, dtype=np.float32)
            a = np.asarray(a_img, dtype=np.float32)
            mean_diff = float(np.abs(a - b).mean())
        except Exception:
            return 0.5

        is_remove = any(
            k in text
            for k in (
                "remove",
                "delete",
                "declutter",
                "clutter",
                "cleanup",
                "去掉",
                "移除",
                "清理",
                "删除",
            )
        )
        is_comp = any(
            k in text
            for k in (
                "crop",
                "composition",
                "reframe",
                "framing",
                "rule of thirds",
                "构图",
                "裁剪",
                "取景",
            )
        )
        if is_comp:
            if size_changed or mean_diff >= 2.0:
                return 0.78
            return 0.28
        if is_remove:
            if mean_diff < 2.0:
                return 0.18
            if mean_diff < 5.0:
                return 0.42
            return float(min(0.88, 0.48 + mean_diff / 40.0))
        if mean_diff < 1.0:
            return 0.35
        return float(min(0.82, 0.40 + mean_diff / 50.0))


class _InstructionFollowAPIJudge:
    """VLM judge: scores BEFORE/AFTER + instruction in [0, 1] with any provider in
    ``photoagent.providers`` (``provider: auto`` uses whichever API key is set)."""

    def __init__(self, cfg: Mapping[str, Any]):
        from photoagent.providers import capture_credential_binding

        self.cfg = dict(cfg or {})
        self.model = self.cfg.get("model") or ""
        self._client = None
        self._disabled_reason = ""
        self.last_regions: list = []
        self._credential_binding = capture_credential_binding(self.cfg)

    def _get_client(self):
        if self._client is None and not self._disabled_reason:
            from photoagent.providers import CredentialBindingError, VLMClient

            try:
                self._client = VLMClient(
                    self.cfg, credential_binding=self._credential_binding
                )
                self.model = self._client.model
            except CredentialBindingError:
                raise
            except Exception as e:
                self._disabled_reason = str(e)
                logger.warning(
                    "Instruction-following judge disabled (returning None): %s", e
                )
        return self._client

    def compute(
        self, before: Image.Image, after: Image.Image, instruction: str
    ) -> Optional[float]:
        self.last_regions = []
        if not instruction.strip():
            return None
        client = self._get_client()
        if client is None:
            return None
        try:
            from photoagent.sub_agents.execution_common import parse_strict_bool

            want_regions = parse_strict_bool(
                self.cfg.get("request_json_regions"), default=True
            )
            if want_regions:
                prompt = (
                    "You judge image editing. Given BEFORE, AFTER, and INSTRUCTION.\n"
                    "Return ONLY valid JSON (no markdown) with this schema:\n"
                    '{"score": <float 0-1>, "regions": [{"x": <0-1>, "y": <0-1>, '
                    '"w": <0-1>, "h": <0-1>, "reason": "<short>"}]}\n'
                    "Regions are normalized boxes on the AFTER image where the edit failed "
                    "or looks wrong vs the instruction (empty array if none).\n\n"
                    f"INSTRUCTION:\n{instruction.strip()}"
                )
            else:
                prompt = (
                    "You are judging image editing quality. Given the BEFORE image, AFTER image, "
                    "and the EDIT INSTRUCTION, output a single number from 0 to 1 (use a decimal) "
                    "where 1 means the edit faithfully follows the instruction without destroying "
                    "unrelated content. Reply with ONLY the number, no other text.\n\n"
                    f"INSTRUCTION:\n{instruction.strip()}"
                )
            txt = client.chat(
                prompt, [before, after],
                max_tokens=512 if want_regions else 16,
                temperature=0.0,
                json_mode=want_regions,
            )
            if want_regions:
                import math as _math

                raw_txt = txt.strip()
                if not raw_txt.startswith("{") or not raw_txt.endswith("}"):
                    return None
                try:
                    obj = json.loads(raw_txt)
                except Exception:
                    return None
                if not isinstance(obj, dict) or "error" in obj:
                    return None
                raw_score = obj.get("score")
                if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                    return None
                v = float(raw_score)
                if not _math.isfinite(v) or not (0.0 <= v <= 1.0):
                    return None
                regs = obj.get("regions", [])
                if not isinstance(regs, list):
                    return None
                valid_regions = []
                for item in regs:
                    if not isinstance(item, dict):
                        return None
                    coords = [item.get(c) for c in ("x", "y", "w", "h")]
                    if any(
                        isinstance(c, bool)
                        or not isinstance(c, (int, float))
                        or not _math.isfinite(float(c))
                        for c in coords
                    ):
                        return None
                    x, y, w, h = (float(c) for c in coords)
                    if not (
                        0.0 <= x <= 1.0
                        and 0.0 <= y <= 1.0
                        and 0.0 < w <= 1.0
                        and 0.0 < h <= 1.0
                        and x + w <= 1.0
                        and y + h <= 1.0
                    ):
                        return None
                    reason = item.get("reason")
                    if not isinstance(reason, str):
                        return None
                    valid_regions.append(item)
                self.last_regions = valid_regions
                return float(v)
            import math as _math

            m = re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+)", txt.strip())
            if not m:
                return None
            v = float(m.group(0))
            if not _math.isfinite(v) or not (0.0 <= v <= 1.0):
                return None
            return float(v)
        except Exception as e:
            from photoagent.providers import CredentialBindingError

            if isinstance(e, CredentialBindingError):
                raise
            logger.warning("InstructionFollowAPIJudge failed: %s", e)
            return None


class _VLMAestheticScorer:
    """Absolute photo-quality score in [0, 1] from a hosted VLM (API stand-in for the
    LAION aesthetic predictor; used when ``evaluator.aesthetic_backend: vlm``).

    Results are cached per image content so the unchanged input is rated only once."""

    PROMPT = (
        "You are an expert photo editor rating the overall quality of a photograph: "
        "exposure, color, white balance, contrast, sharpness, composition, absence of "
        "artifacts, and how natural and appealing it looks.\n"
        "Use the full scale: 1 = very poor, 5 = average snapshot, 8 = professional, "
        "10 = outstanding. Images that look over-processed or AI-distorted score low.\n"
        'Return ONLY JSON: {"score": <number 1-10 with one decimal>}'
    )

    def __init__(self, cfg: Optional[Mapping[str, Any]] = None):
        from photoagent.providers import VLMClient

        self.cfg = dict(cfg or {})
        self.client = VLMClient(self.cfg)
        self._cache: Dict[str, float] = {}

    @staticmethod
    def _key(image: Image.Image) -> str:
        import hashlib

        small = image.convert("RGB").resize((64, 64))
        return hashlib.md5(small.tobytes()).hexdigest() + f"{image.size}"

    def compute(self, image: Image.Image) -> float:
        k = self._key(image)
        if k in self._cache:
            return self._cache[k]
        txt = self.client.chat(self.PROMPT, [image], max_tokens=64, temperature=0.0, json_mode=True)
        m = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', txt) or re.search(
            r"([0-9]+(?:\.[0-9]+)?)", txt
        )
        if not m:
            raise ValueError(f"VLM aesthetic scorer: unparseable reply {txt[:120]!r}")
        v = float(max(0.0, min(1.0, float(m.group(1)) / 10.0)))
        self._cache[k] = v
        return v


class _VLMPairwiseJudge:
    """Compare ORIGINAL vs EDITED directly (more reliable than two absolute ratings) and
    check faithfulness: no invented objects/people, people's identity, pose and expression
    unchanged, nobody cropped out, no artifacts. Used when ``evaluator.decision: pairwise``.

    ``compute`` returns ``{"preference": [-1, 1], "faithful": bool, "problems": str}``;
    preference > 0 means the edited photo is better.
    """

    PROMPT = (
        "You are a professional photographer reviewing an edit of a real personal photo.\n"
        "Image 1 is the ORIGINAL snapshot. Image 2 is the EDITED version.\n"
        "{goal}"
        "1) Which is the better photograph: strong professional composition "
        "(subject placement, clean background, nothing cut at the joints, level horizon), "
        "attractive light and color, flattering subject, looks like a real high-end photo? "
        "2) How much better: 0 = no real difference, 1 = slightly, 2 = clearly, 3 = much better.\n"
        "Respect the requested edit. Do not penalize intentional reframing or removal "
        "of distractions. Do not reward unsolicited changes in color or style.\n"
        "3) faithful = false ONLY if: the MAIN subject (the person or people the photo is "
        "about) changed identity or face (subtle slimming, longer legs and better posture "
        "are fine), was removed or badly cut off (e.g. "
        "head cropped){pose_rule}, or there are visible AI artifacts (distorted hands or faces, "
        "melted objects, garbled text) or the result looks fake / like an illustration.\n"
        "4) Count the MAIN subject people in each image (not passersby or background people).\n"
        'Return ONLY JSON: {{"better": "1" | "2" | "same", "margin": 0-3, '
        '"faithful": true | false, "main_people_1": <int>, "main_people_2": <int>, '
        '"problems": "<short, empty if none>"}}'
    )

    @staticmethod
    def _count_violation(obj: Dict[str, Any]) -> str:
        """Hard rule on top of the judge's opinion: the main subject people must all still
        be there and no new main person may be invented (passersby may be removed)."""
        def _int(key):
            try:
                return max(0, int(float(obj.get(key))))
            except (TypeError, ValueError, OverflowError):
                return None
        p1, p2 = _int("main_people_1"), _int("main_people_2")
        if p1 is not None and p2 is not None:
            if p2 < p1:
                return f"main subject removed ({p1} -> {p2} people)"
            if p2 > p1:
                return f"new person added as a subject ({p1} -> {p2})"
        return ""

    def __init__(self, cfg: Optional[Mapping[str, Any]] = None):
        from photoagent.providers import VLMClient

        self.cfg = dict(cfg or {})
        self.client = VLMClient(self.cfg)

    def compute(
        self, before: Image.Image, after: Image.Image, instruction: str = ""
    ) -> Dict[str, Any]:
        # Older callers use compose_gear_prompt(). Move the request ahead of its
        # boilerplate too. Only the boilerplate has a length budget.
        constraints, marker, request = instruction.partition("Additional user request:")
        if marker and not instruction.startswith(("User request:", "Action 1 (")):
            instruction = f"User request: {request.strip()}\nGuidance: {constraints.strip()[:300]}"
        goal = f"The requested edit was: {instruction.strip()}\n" if instruction.strip() else ""
        pose_rule = (
            "" if getattr(self, "allow_pose", False)
            else ", changed pose or gesture"
        )
        txt = self.client.chat(
            self.PROMPT.format(goal=goal, pose_rule=pose_rule), [before, after],
            max_tokens=300, temperature=0.0, json_mode=True,
        )
        raw_txt = txt.strip()
        if raw_txt.startswith("```"):
            lines = raw_txt.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                raw_txt = "\n".join(lines[1:-1]).strip()
        obj: Dict[str, Any] = {}
        if raw_txt.startswith("{") and raw_txt.endswith("}"):
            try:
                parsed = json.loads(raw_txt)
                if isinstance(parsed, dict) and "error" not in parsed:
                    obj = parsed
            except ValueError:
                obj = {}
        better = str(obj.get("better", "")).strip().lower()
        try:
            margin = float(obj.get("margin"))
        except (TypeError, ValueError, OverflowError):
            margin = -1.0
        sign = (
            1.0
            if better in ("2", "edited", "image 2")
            else -1.0
            if better in ("1", "original", "image 1")
            else 0.0
        )
        parse_ok = (
            (sign != 0 or better == "same") and 0 <= margin <= 3
            and not isinstance(obj.get("margin"), bool)
            and isinstance(obj.get("faithful"), bool)
        )
        faithful = obj.get("faithful") is True
        problems = str(obj.get("problems") or "")[:300]
        violation = self._count_violation(obj) if self.cfg.get("count_check", True) else ""
        if violation:
            faithful = False
            problems = f"{violation}; {problems}".strip("; ")
        return {
            "parse_ok": parse_ok,
            "preference": sign * margin / 3.0 if parse_ok else 0.0,
            "faithful": bool(faithful),
            "problems": problems,
            "raw": txt[:400],
        }


class FaceIdentityGuard:
    """Checks that every clearly visible face in the ORIGINAL is still there and still the
    same person in the EDITED image (ArcFace cosine). Optional: needs `insightface`
    (``pip install -e ".[faces]"``); without it the guard is a no-op."""

    def __init__(self, min_similarity: float = 0.55, min_face_frac: float = 0.05):
        self.min_similarity = float(min_similarity)
        self.min_face_frac = float(min_face_frac)
        self._app = None
        self._disabled = False
        self._cache: Dict[str, list] = {}

    def _get_app(self):
        if self._app is None and not self._disabled:
            try:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
                app.prepare(ctx_id=-1, det_size=(640, 640))
                self._app = app
            except Exception as e:  # not installed or model download failed
                self._disabled = True
                logger.warning("Face identity check disabled (%s). Install with "
                               "pip install -e '.[faces]'", e)
        return self._app

    def _faces(self, image: Image.Image, min_frac: Optional[float] = None) -> list:
        import hashlib

        min_frac = self.min_face_frac if min_frac is None else float(min_frac)
        key = (hashlib.md5(image.convert("RGB").resize((64, 64)).tobytes()).hexdigest()
               + str(image.size) + f"{min_frac:.3f}")
        if key in self._cache:
            return self._cache[key]
        im = image.convert("RGB")
        scale = min(1.0, 1280 / max(im.size))
        if scale < 1:
            im = im.resize((int(im.width * scale), int(im.height * scale)))
        faces = []
        for f in self._get_app().get(np.asarray(im)[:, :, ::-1]):
            w = (f.bbox[2] - f.bbox[0]) / im.width
            if f.det_score >= 0.7 and w >= min_frac:
                faces.append({
                    "box": np.array(f.bbox, dtype=float) / np.array([im.width, im.height] * 2),
                    "emb": f.normed_embedding.astype(float),
                })
        self._cache[key] = faces
        return faces

    def check(self, before: Image.Image, after: Image.Image) -> str:
        """Return '' if identities are preserved, else a short problem description."""
        if self._get_app() is None:
            return ""
        src = self._faces(before)
        if not src:
            # No clear face before: a clearly visible new face means an invented person.
            if self._faces(before, min_frac=0.02):
                return ""  # small faces existed (e.g. passersby); nothing invented
            added = self._faces(after, min_frac=0.02)
            return "a new person was added (a face that is not in the original)" if added else ""
        # Only the main subject(s): faces at least half as wide as the largest face.
        # Small background faces (passersby) may legitimately be removed.
        widest = max(f["box"][2] - f["box"][0] for f in src)
        src = [f for f in src if (f["box"][2] - f["box"][0]) >= 0.5 * widest]
        dst = self._faces(after)
        for k, f in enumerate(src):
            best = None
            for g in dst:  # match by box IoU (normalized coordinates)
                a, b = f["box"], g["box"]
                ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = ix * iy
                union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                iou = inter / union if union > 0 else 0.0
                if iou > 0.3 and (best is None or iou > best[0]):
                    best = (iou, g)
            if best is None:
                return f"main subject face {k + 1} of {len(src)} is missing"
            sim = float(np.dot(f["emb"], best[1]["emb"]))
            if sim < self.min_similarity:
                return f"face {k + 1} looks like a different person (identity similarity {sim:.2f})"
        return ""


class _ArcFaceSimilarityScorer:
    """Opt-in InsightFace ArcFace similarity scorer; returns None when disabled or unavailable."""

    def __init__(self, cfg: Mapping[str, Any], device: Optional[torch.device] = None):
        self.cfg = dict(cfg or {})
        self._device = device or _default_device()
        self._app = None

    def _lazy(self):
        if self._app is not None:
            return
        from photoagent.sub_agents.execution_common import parse_strict_bool

        if not parse_strict_bool(self.cfg.get("enable"), default=False):
            self._app = False
            return
        try:
            from insightface.app import FaceAnalysis

            name = self.cfg.get("model_pack") or self.cfg.get("provider") or "buffalo_l"
            ctx_id = _cuda_ctx_id(self._device)
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if ctx_id >= 0
                else ["CPUExecutionProvider"]
            )
            self._app = FaceAnalysis(name=name, providers=providers)
            self._app.prepare(ctx_id=max(ctx_id, 0), det_size=(640, 640))
        except Exception as e:
            logger.debug("ArcFace scorer unavailable: %s", e)
            self._app = False

    def compute(self, before: Image.Image, after: Image.Image) -> Optional[float]:
        self._lazy()
        if not self._app:
            return None
        try:
            import cv2

            b = cv2.cvtColor(np.array(before.convert("RGB")), cv2.COLOR_RGB2BGR)
            a = cv2.cvtColor(np.array(after.convert("RGB")), cv2.COLOR_RGB2BGR)
            fb = self._app.get(b)
            fa = self._app.get(a)
            if not fb or not fa:
                return None
            eb = fb[0].normed_embedding
            ea = fa[0].normed_embedding
            sim = float(np.dot(eb, ea))
            return float(max(0.0, min(1.0, (sim + 1.0) * 0.5)))
        except Exception as e:
            logger.debug("ArcFace compute failed: %s", e)
            return None


class _RealismScorer:
    """
    轻量「真实感 / 反 AI 感」打分 [0,1]：高频 DCT 能量 + 局部 Laplacian 纹理方差。
    可选叠加 open_clip 文本对比（real photo vs synthetic）若已安装 open_clip。
    """

    def __init__(self, cfg: Mapping[str, Any]):
        self.cfg = dict(cfg or {})
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None

    def _dct_highfreq_ratio(self, gray: np.ndarray) -> float:
        h, w = gray.shape
        block = 32
        gh = (h // block) * block
        gw = (w // block) * block
        if gh < 8 or gw < 8:
            return 0.5
        g = gray[:gh, :gw]
        ratios = []
        for i in range(0, gh, block):
            for j in range(0, gw, block):
                patch = g[i : i + block, j : j + block]
                coeff = np.fft.fft2(patch)
                mag = np.abs(np.fft.fftshift(coeff)) + 1e-8
                cy, cx = block // 2, block // 2
                y, x = np.ogrid[:block, :block]
                dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
                hi = mag[dist > block * 0.35].sum()
                lo = mag.sum()
                ratios.append(float(hi / lo))
        return float(np.clip(np.mean(ratios), 0.0, 1.0))

    def _texture_score(self, gray: np.ndarray) -> float:
        k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
        from numpy.lib.stride_tricks import sliding_window_view

        p = np.pad(gray, 1, mode="reflect")
        patches = sliding_window_view(p, (3, 3))
        lap = (patches * k).sum(axis=(-2, -1))
        v = float(np.std(lap))
        return float(np.clip((v - 0.005) / 0.08, 0.0, 1.0))

    def _open_clip_realism(self, image: Image.Image) -> Optional[float]:
        if torch is None or not self.cfg.get("use_open_clip", True):
            return None
        try:
            import open_clip
        except ImportError:
            return None
        if self._clip_model is None:
            name = self.cfg.get("open_clip_model", "ViT-B-32")
            pre = self.cfg.get("open_clip_pretrained", "laion2b_s34b_b79k")
            self._clip_model, _, self._clip_preprocess = (
                open_clip.create_model_and_transforms(
                    name, pretrained=pre, device="cpu"
                )
            )
            self._clip_tokenizer = open_clip.get_tokenizer(name)
            self._clip_model.eval()
        dev = next(self._clip_model.parameters()).device
        tx = self._clip_preprocess(image.convert("RGB")).unsqueeze(0).to(dev)
        toks = self._clip_tokenizer(
            [
                "a real photograph taken with a camera",
                "a synthetic AI generated image",
            ]
        ).to(dev)
        with torch.no_grad():
            img_feat = self._clip_model.encode_image(tx)
            txt_feat = self._clip_model.encode_text(toks)
            img_feat = F.normalize(img_feat, dim=-1)
            txt_feat = F.normalize(txt_feat, dim=-1)
            logits = (100.0 * img_feat @ txt_feat.T).squeeze(0)
            p = torch.softmax(logits, dim=0)[0].item()
        return float(np.clip(p, 0.0, 1.0))

    def compute(self, image: Image.Image) -> float:
        arr = np.asarray(image.convert("L").resize((256, 256), Image.BILINEAR)).astype(
            np.float32
        ) / 255.0
        hf = self._dct_highfreq_ratio(arr)
        tex = self._texture_score(arr)
        base = 0.55 * hf + 0.45 * tex
        clip_r = self._open_clip_realism(image)
        if clip_r is None:
            return float(np.clip(base, 0.0, 1.0))
        return float(np.clip(0.5 * base + 0.5 * clip_r, 0.0, 1.0))


class _PickScorePreferenceScorer:
    """
    OpenCLIP image-text preference proxy in [0, 1] (uses open_clip ViT-B-32 cosine
    similarity against the edit instruction + natural-photo prompt; not trained PickScore weights).
    Returns None when open_clip/torch is unavailable.
    """

    def __init__(self, cfg: Mapping[str, Any]):
        self.cfg = dict(cfg or {})
        self._model = None
        self._pre = None
        self._tok = None

    def _lazy(self):
        if self._model is not None:
            return
        if torch is None:
            self._model = False
            return
        try:
            import open_clip
        except ImportError:
            self._model = False
            return
        name = self.cfg.get("model", "ViT-B-32")
        pre = self.cfg.get("pretrained", "laion2b_s34b_b79k")
        self._model, _, self._pre = open_clip.create_model_and_transforms(
            name, pretrained=pre, device="cpu"
        )
        self._tok = open_clip.get_tokenizer(name)
        self._model.eval()

    def compute(self, image: Image.Image, instruction: str) -> Optional[float]:
        self._lazy()
        if self._model is False:
            return None
        try:
            pos = (
                instruction.strip()
                + ". Aesthetic natural photograph, good lighting, realistic details."
            )
            dev = next(self._model.parameters()).device
            im = self._pre(image.convert("RGB")).unsqueeze(0).to(dev)
            tx = self._tok([pos]).to(dev)
            with torch.no_grad():
                ie = F.normalize(self._model.encode_image(im), dim=-1)
                te = F.normalize(self._model.encode_text(tx), dim=-1)
                s = float((ie * te).sum().item())
            return float(np.clip((s + 1.0) * 0.5, 0.0, 1.0))
        except Exception as e:
            logger.debug("OpenCLIP preference proxy failed: %s", e)
            return None


class _DINOStyleConsistencyScorer:
    """参考图 vs 输出图的 DINOv2 patch 特征余弦，越大越一致。"""

    def __init__(self, cfg: Mapping[str, Any], device: Optional[torch.device] = None):
        self.cfg = dict(cfg or {})
        self._net = None
        self._device = device or _default_device()

    def _lazy(self):
        if self._net is not None:
            return
        if torch is None:
            self._net = False
            return
        try:
            self._net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
            self._net = self._net.to(self._device).eval()
        except Exception as e:
            logger.debug("DINOv2 style scorer unavailable: %s", e)
            self._net = False

    def compute(self, ref: Image.Image, after: Image.Image) -> Optional[float]:
        self._lazy()
        if torch is None or self._net is False:
            return None
        try:
            from torchvision import transforms

            tfm = transforms.Compose(
                [
                    transforms.Resize(224),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
            with torch.inference_mode():
                xr = tfm(ref.convert("RGB")).unsqueeze(0).to(self._device)
                xa = tfm(after.convert("RGB")).unsqueeze(0).to(self._device)
                fr = self._net(xr)
                fa = self._net(xa)
                cos = float(F.cosine_similarity(fr, fa).item())
            return float(max(0.0, min(1.0, (cos + 1.0) * 0.5)))
        except Exception as e:
            logger.debug("DINO style consistency failed: %s", e)
            return None
