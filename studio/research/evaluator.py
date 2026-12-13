"""Appendix C channel weights with transparent, replaceable CPU proxies."""
import base64
from dataclasses import dataclass
import io
import json
import math
from numbers import Real
import urllib.request

import numpy as np
from PIL import Image, ImageFilter, ImageStat

import switch_hub as hub

PAPER_WEIGHTS = {"clip": 1.0, "aesthetic": 2.0, "image_reward": 2.0, "ugc_reward": 0.8}


@dataclass
class EvaluationResult:
    overall_score: float
    sub_scores: dict
    weights_used: dict
    active_backends: dict
    faithfulness_ok: bool
    veto_reason: str = ""


def _signature(image):
    if not isinstance(image, Image.Image) or min(image.size) < 3:
        raise ValueError("Invalid image")
    if image.mode == "F" and not np.isfinite(np.asarray(image)).all():
        raise ValueError("Nonfinite image")
    if "A" in image.getbands() and image.getchannel("A").getextrema()[1] == 0:
        raise ValueError("Empty alpha")
    gray = image.convert("L")
    hist = np.array(gray.histogram(), dtype=float) / (gray.width * gray.height)
    mean = hist @ np.arange(256)
    std = math.sqrt(hist @ ((np.arange(256) - mean)**2))
    clipped = hist[:4].sum() + hist[-4:].sum()
    rgb = np.asarray(image.convert("RGB").resize((96, 96)), dtype=np.float32)
    blown = (np.ptp(rgb, axis=2) > 240).mean()
    return mean, std, clipped, blown, rgb


def _faithful(before, after):
    m, s, c, b, rgb = before
    mean, std, clip, blown, edited = after
    # Distribution checks survive translation, rotation and moderate changes of framing.
    if std < 1 or std < .12*s or abs(mean - m) > 82:
        return False
    if clip > max(.55, c+.18) or blown > max(.45, b+.2):
        return False
    if np.abs(rgb.mean((0, 1)) - edited.mean((0, 1))).max() >= 105:
        return False
    # Reject severe spatial inversions while tolerating small shifts and crops.
    x = rgb.mean(axis=2)
    y = edited.mean(axis=2)
    covariance = np.mean((x - x.mean()) * (y - y.mean()))
    return bool(covariance >= -.35 * x.std() * y.std())


def check_faithfulness(original, edited):
    try:
        return _faithful(_signature(original), _signature(edited))
    except Exception:
        return False


def _proxies(image, before, after):
    mean, std, clip, _, rgb = after
    exposure = 1 - abs(mean-125)/140 - abs(std-55)/130 - 1.8*clip
    cast = np.ptp(rgb.mean(axis=(0, 1)))
    color = 1 - cast/190 - abs(np.ptp(rgb, axis=2).mean()-48)/210
    # Native-resolution Laplacian with signed response centered at 128.
    kernel = ImageFilter.Kernel((3, 3), (0,1,0,1,-4,1,0,1,0), scale=1, offset=128)
    lap = image.convert("L").filter(kernel)
    stats = ImageStat.Stat(lap.crop((1, 1, lap.width-1, lap.height-1)))
    energy = stats.stddev[0]
    sharp = min(1, .45 + energy/36) - max(0, energy-36)/100 - clip
    y = rgb.mean(axis=2)
    edges = np.hypot(*np.gradient(y))
    imbalance = abs(edges[:, :48].mean() - edges[:, 48:].mean()) + abs(edges[:48].mean()-edges[48:].mean())
    composition = 1 - imbalance/(4*edges.mean()+1) - abs(hub._estimate_horizon_tilt_deg(image))/15
    fidelity = 1 - np.abs(before[4]-rgb).mean()/155
    values = dict(clip=.7*fidelity+.3*composition,
                  aesthetic=.4*exposure+.3*color+.3*composition,
                  image_reward=.35*sharp+.35*exposure+.3*fidelity,
                  ugc_reward=.4*color+.3*sharp+.3*exposure)
    return {key: float(np.clip(value*10, 0, 10)) for key, value in values.items()}


class HTTPMetricScorer:
    """Explicit trusted endpoint. Request {image_base64, instruction}, response {score}."""
    def __init__(self, url, backend="external_model", *, cloud=False, timeout=30):
        self.url, self.backend, self.cloud, self.timeout = url, backend, cloud, timeout

    def __call__(self, image, instruction):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        payload = dict(image_base64=base64.b64encode(buf.getvalue()).decode(), instruction=instruction)
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with hub.open_outbound(req, timeout=self.timeout, allow_private=not self.cloud) as response:
            return json.loads(hub.read_bounded(response, 65536))["score"]


class EnsembleEvaluator:
    """Override channels with (image, instruction) -> score callables. None disables a channel."""
    def __init__(self, scorers=None, faithfulness_checker=None, **channels):
        self.scorers = {**(scorers or {}), **channels}
        if self.scorers.keys() - PAPER_WEIGHTS.keys():
            raise ValueError("Unknown metric")
        self.faithfulness_checker = faithfulness_checker
        self.used_cloud_api = False

    def evaluate(self, image, original=None, user_instruction=""):
        if original is None:
            original = image
        try:
            before = _signature(original)
            after = before if image is original else _signature(image)
            faithful = _faithful(before, after)
            if faithful and self.faithfulness_checker is not None:
                faithful = self.faithfulness_checker(original, image) is True
            proxies = _proxies(image, before, after) if len(self.scorers) < 4 else {}
        except Exception:
            return EvaluationResult(0., {}, {}, {}, False, "invalid image or guard error")
        scores, weights, backends = {}, {}, {}
        for name, weight in PAPER_WEIGHTS.items():
            if name in self.scorers:
                scorer = self.scorers[name]
                if scorer is None:
                    continue
                self.used_cloud_api |= bool(getattr(scorer, "cloud", False))
                backend = getattr(scorer, "backend", "external_model")
                try:
                    value = scorer(image, user_instruction)
                except Exception:
                    continue
            else:
                value, backend = proxies[name], "proxy_cpu"
            if isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= 10:
                scores[name], weights[name], backends[name] = float(value), weight, backend
        if not weights:
            return EvaluationResult(0., {}, {}, {}, False, "no valid metrics")
        score = sum(weights[k]*v for k, v in scores.items()) / sum(weights.values())
        return EvaluationResult(score, scores, weights, backends, faithful,
                                "" if faithful else "faithfulness veto")
