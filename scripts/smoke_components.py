#!/usr/bin/env python3
"""
PhotoAgent 组件真实执行冒烟：VLM / 仿真 editor / 正式 editor / 仿真 evaluator / 正式 evaluator。

设计原则（显存）：
  - **绝不**同时常驻全部 editor；默认 **挨个测、测完卸载**。
  - 每个本地模型结束后：``del`` 对象 → ``gc.collect()`` → ``torch.cuda.empty_cache()``。
  - 启动时打印可见 GPU 与空闲显存；每个 editor 前后再打一次，方便定位 OOM。
  - API editor（Gemini / GPT）不占本地显存，仍串行调用。
  - ``layered`` 会额外拉起 base editor（默认 flux2），测完一并卸载。

计时 / 超时（默认 180s，超过视为卡住）：
  - 每个 editor 在**独立子进程**里跑，父进程每 ``--heartbeat-sec`` 打一次心跳。
  - 超过 ``--timeout-sec`` 则 kill 子进程并记 ``TIMEOUT``（释放 GPU），继续下一个。
  - ``--timeout-sec 0`` 关闭超时（仅用于子进程内部，避免嵌套）。

用法::

    # 测当前 multimodal_config 里启用的全部组件
    python scripts/smoke_components.py --input examples/inputs/input1.png

    # 只测正式执行池，且跳过 bagel / API
    python scripts/smoke_components.py --only exec_editor --skip-api --skip bagel

    # 只测仿真池 + 仿真 evaluator
    python scripts/smoke_components.py --only simple_editor,simple_evaluator

    # 只测指定短名
    python scripts/smoke_components.py --only-editors cv2,flux2,gemini_pro

    # 3 分钟超时 + 15s 心跳（默认）
    python scripts/smoke_components.py --only exec_editor --skip-api --timeout-sec 180
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("smoke_components")

COMPONENT_CHOICES = (
    "vlm",
    "simple_editor",
    "exec_editor",
    "simple_evaluator",
    "evaluator",
)


@dataclass
class CaseResult:
    component: str
    name: str
    ok: bool
    seconds: float = 0.0
    detail: str = ""
    vram_before_mb: Optional[float] = None
    vram_after_mb: Optional[float] = None
    output: Optional[str] = None


@dataclass
class SmokeReport:
    results: List[CaseResult] = field(default_factory=list)

    def add(self, r: CaseResult) -> None:
        self.results.append(r)
        mark = "OK" if r.ok else "FAIL"
        vram = ""
        if r.vram_before_mb is not None or r.vram_after_mb is not None:
            vram = (
                f" | vram {r.vram_before_mb or 0:.0f}→{r.vram_after_mb or 0:.0f} MB"
            )
        logger.warning(
            "[%s] %s/%s  %.2fs%s  %s",
            mark,
            r.component,
            r.name,
            r.seconds,
            vram,
            (r.detail or "")[:160],
        )

    def summary(self) -> Dict[str, Any]:
        total = len(self.results)
        ok = sum(1 for r in self.results if r.ok)
        return {
            "total": total,
            "ok": ok,
            "failed": total - ok,
            "results": [asdict(r) for r in self.results],
        }


def _load_env() -> None:
    try:
        from photoagent.env_loader import load_project_env

        load_project_env(ROOT)
    except Exception as e:
        logger.debug("env load skipped: %s", e)


def _load_config(path: Path) -> Dict[str, Any]:
    from photoagent.config_loader import load_agent_config_file

    return load_agent_config_file(str(path))


def _find_default_image() -> Path:
    candidates = [
        ROOT / "examples" / "inputs" / "input1.png",
        ROOT / "examples" / "inputs" / "input2.png",
    ]
    for p in candidates:
        if p.is_file():
            return p
    # Synthesize a clean fixture instead of picking arbitrary outputs in the repo root.
    from PIL import Image

    out = ROOT / "scripts" / "_smoke_synth_input.png"
    Image.new("RGB", (512, 384), (40, 80, 120)).save(out)
    return out


def _gpu_used_mb() -> Optional[float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        total = 0.0
        for i in range(torch.cuda.device_count()):
            free, tot = torch.cuda.mem_get_info(i)
            total += (tot - free) / (1024.0 * 1024.0)
        return total
    except Exception:
        return None


def _log_gpu(tag: str) -> None:
    try:
        import torch

        if not torch.cuda.is_available():
            logger.info("[%s] CUDA unavailable", tag)
            return
        n = torch.cuda.device_count()
        parts = []
        for i in range(n):
            free, tot = torch.cuda.mem_get_info(i)
            used = (tot - free) / (1024**3)
            parts.append(
                f"cuda:{i} used={used:.2f}/{tot / (1024**3):.2f} GiB "
                f"name={torch.cuda.get_device_name(i)}"
            )
        logger.info("[%s] %s", tag, " | ".join(parts))
    except ImportError:
        logger.debug("[%s] optional PyTorch unavailable", tag)
    except Exception as e:
        logger.info("[%s] gpu probe failed: %s", tag, e)


def release_cuda(*objs: Any) -> None:
    """Drop references and free CUDA allocator cache (best-effort)."""
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()


def _is_api_profile(row: Dict[str, Any]) -> bool:
    mt = str(row.get("model_type") or "").lower()
    return mt in {
        "gemini",
        "nano_banana",
        "openai_image",
        "replicate",
        "flux_api",
        "custom_http",
        "fal",
        "dashscope_image",
        "ark_image",
        "pika_api",
        "libtv",
        "openai_compat",
    }


def _merge_runtime_into_profile(
    cfg: Dict[str, Any], profile: Dict[str, Any]
) -> Dict[str, Any]:
    """Attach editor.*_editor runtime block into a single-profile api_config."""
    out = deepcopy(profile)
    name = str(out.get("name") or "")
    editor = cfg.get("editor") or {}
    runtime_key = f"{name}_editor"
    runtime = editor.get(runtime_key)
    if isinstance(runtime, dict) and runtime:
        api = dict(out.get("api_config") or {})
        # runtime block usually wins for device / steps
        api = {**api, **deepcopy(runtime)}
        # nested layered_editor etc. already in runtime
        out["api_config"] = api
    if name == "layered":
        layered = editor.get("layered_editor")
        if isinstance(layered, dict):
            api = dict(out.get("api_config") or {})
            api["layered_editor"] = deepcopy(layered)
            out["api_config"] = api
    if name == "icedit":
        icedit = editor.get("icedit_editor")
        if isinstance(icedit, dict):
            api = dict(out.get("api_config") or {})
            api = {**api, **deepcopy(icedit)}
            out["api_config"] = api
    if name == "bagel":
        bagel = editor.get("bagel_editor")
        if isinstance(bagel, dict):
            api = dict(out.get("api_config") or {})
            api = {**api, **deepcopy(bagel)}
            out["api_config"] = api
    if name == "qwen_image_edit":
        qwen = editor.get("qwen_image_edit_editor")
        if isinstance(qwen, dict):
            api = dict(out.get("api_config") or {})
            api = {**api, **deepcopy(qwen)}
            out["api_config"] = api
    if name == "qwen_image_edit_2511":
        qwen = editor.get("qwen_image_edit_2511_editor")
        if isinstance(qwen, dict):
            api = dict(out.get("api_config") or {})
            api = {**api, **deepcopy(qwen)}
            out["api_config"] = api
    if name == "longcat":
        lc = editor.get("longcat_editor")
        if isinstance(lc, dict):
            api = dict(out.get("api_config") or {})
            api = {**api, **deepcopy(lc)}
            out["api_config"] = api
    if name == "step1x":
        step1x = editor.get("step1x_editor")
        if isinstance(step1x, dict):
            api = dict(out.get("api_config") or {})
            api = {**api, **deepcopy(step1x)}
            out["api_config"] = api
    return out


def _merge_root_into_editor_config(
    editor_cfg: Dict[str, Any], root_cfg: Dict[str, Any]
) -> Dict[str, Any]:
    out = deepcopy(editor_cfg)
    for key in ("routing", "search"):
        if key not in root_cfg or root_cfg[key] is None:
            continue
        sub = out.get(key)
        if not isinstance(sub, dict):
            sub = {}
        out[key] = {**sub, **deepcopy(root_cfg[key])}
    return out


def _single_editor_hybrid_config(
    cfg: Dict[str, Any],
    profile: Dict[str, Any],
    *,
    extra_profiles: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    editor_root = deepcopy(cfg.get("editor") or {})
    profiles = [_merge_runtime_into_profile(cfg, profile)]
    for extra in extra_profiles or ():
        profiles.append(_merge_runtime_into_profile(cfg, extra))

    target = deepcopy(editor_root)
    target["editors"] = profiles
    target["enabled_editors"] = [p["name"] for p in profiles]
    target["fallback_editor"] = profiles[0]["name"]
    target["use_dual_tool_selection"] = False
    return _merge_root_into_editor_config(target, cfg)


def _profiles_for_phase(cfg: Dict[str, Any], phase: str) -> List[Dict[str, Any]]:
    from photoagent.sub_agents.editor_pools import resolve_editor_profiles

    return resolve_editor_profiles(cfg, phase)  # type: ignore[arg-type]


def _pick_profiles(
    profiles: List[Dict[str, Any]],
    *,
    only_editors: Optional[Sequence[str]],
    skip: Sequence[str],
    skip_api: bool,
) -> List[Dict[str, Any]]:
    skip_set = {s.strip().lower() for s in skip if s.strip()}
    only_set = (
        {s.strip().lower() for s in only_editors if s.strip()}
        if only_editors
        else None
    )
    out: List[Dict[str, Any]] = []
    for row in profiles:
        name = str(row.get("name") or "").lower()
        if only_set is not None and name not in only_set:
            continue
        if name in skip_set:
            continue
        if skip_api and _is_api_profile(row):
            continue
        out.append(row)
    return out


def smoke_vlm(
    cfg: Dict[str, Any],
    image_path: Path,
    report: SmokeReport,
    *,
    prompt: str,
) -> None:
    from PIL import Image

    from photoagent.sub_agents.instruction import VLMInstructionGenerator
    from photoagent.sub_agents.instruction_config import resolve_perceiver_config

    _log_gpu("before_vlm")
    before = _gpu_used_mb()
    t0 = time.time()
    planner = None
    try:
        pcfg = resolve_perceiver_config(cfg)
        planner = VLMInstructionGenerator(pcfg)
        image = Image.open(image_path).convert("RGB")
        if hasattr(planner, "plan_atomic_steps"):
            steps = planner.plan_atomic_steps(
                image=image,
                user_prompt=prompt,
            )
            n = len(steps) if isinstance(steps, list) else 0
            detail = f"plan_atomic_steps → {n} steps"
            ok = n > 0
        else:
            detail = "no plan_atomic_steps"
            ok = False
        report.add(
            CaseResult(
                component="vlm",
                name=str(pcfg.get("model_id") or "perceiver"),
                ok=ok,
                seconds=time.time() - t0,
                detail=detail,
                vram_before_mb=before,
                vram_after_mb=_gpu_used_mb(),
            )
        )
    except Exception as e:
        report.add(
            CaseResult(
                component="vlm",
                name="perceiver",
                ok=False,
                seconds=time.time() - t0,
                detail=f"{type(e).__name__}: {e}",
                vram_before_mb=before,
                vram_after_mb=_gpu_used_mb(),
            )
        )
        logger.error("VLM failed:\n%s", traceback.format_exc())
    finally:
        # try drop model weights if present
        if planner is not None:
            for attr in ("model", "processor", "_model", "_processor"):
                if hasattr(planner, attr):
                    try:
                        setattr(planner, attr, None)
                    except Exception:
                        pass
        release_cuda(planner)
        _log_gpu("after_vlm")


def smoke_evaluator(
    cfg: Dict[str, Any],
    image_path: Path,
    report: SmokeReport,
    *,
    which: str,
    prompt: str,
) -> None:
    from PIL import Image

    from photoagent.sub_agents.evaluation import CombinedQualityEvaluator

    assert which in ("evaluator", "simple_evaluator")
    eval_root = deepcopy(cfg.get("evaluator") or {})
    if which == "simple_evaluator":
        simple = eval_root.get("simple_evaluator")
        if not isinstance(simple, dict) or not simple:
            simple = {
                "type": "combined",
                "weights": {
                    "clip": 0.5,
                    "aesthetic": 0.3,
                    "brisque": 0.2,
                    "imagereward": 0.0,
                    "ugc": 0.0,
                },
                "use_clip": True,
                "use_aesthetic": True,
                "use_imagereward": False,
                "use_brisque": True,
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
                "ugc": {"enabled": False},
            }
        eval_cfg = simple
        label = "simple_evaluator"
    else:
        eval_cfg = eval_root
        label = "evaluator"

    _log_gpu(f"before_{label}")
    before = _gpu_used_mb()
    t0 = time.time()
    evaluator = None
    try:
        evaluator = CombinedQualityEvaluator(eval_cfg)
        image = Image.open(image_path).convert("RGB")
        if hasattr(evaluator, "set_reference"):
            evaluator.set_reference(prompt)
        scores = evaluator.score(image, instruction=prompt)
        overall = (
            float(scores.get("overall_score", 0.0)) if isinstance(scores, dict) else float(scores)
        )
        report.add(
            CaseResult(
                component=label,
                name=label,
                ok=True,
                seconds=time.time() - t0,
                detail=f"overall_score={overall:.4f}",
                vram_before_mb=before,
                vram_after_mb=_gpu_used_mb(),
            )
        )
    except Exception as e:
        report.add(
            CaseResult(
                component=label,
                name=label,
                ok=False,
                seconds=time.time() - t0,
                detail=f"{type(e).__name__}: {e}",
                vram_before_mb=before,
                vram_after_mb=_gpu_used_mb(),
            )
        )
        logger.error("%s failed:\n%s", label, traceback.format_exc())
    finally:
        release_cuda(evaluator)
        _log_gpu(f"after_{label}")


def smoke_one_editor(
    cfg: Dict[str, Any],
    profile: Dict[str, Any],
    *,
    component: str,
    image_path: Path,
    out_dir: Path,
    prompt: str,
    report: SmokeReport,
    all_profiles: Sequence[Dict[str, Any]],
) -> None:
    from PIL import Image

    from photoagent.sub_agents.hybrid_editor import HybridImageEditor

    name = str(profile.get("name") or "unknown")
    extra: List[Dict[str, Any]] = []
    # layered needs a generative/base editor in the same hybrid
    if name == "layered":
        base_name = str(
            ((cfg.get("editor") or {}).get("layered_editor") or {}).get(
                "base_editor", "flux2"
            )
        )
        base = next(
            (p for p in all_profiles if str(p.get("name")) == base_name),
            None,
        )
        if base is None:
            # fall back to flux2 from exec pool if present in catalog merge
            for phase in ("exec", "simple"):
                for p in _profiles_for_phase(cfg, phase):
                    if str(p.get("name")) == base_name:
                        base = p
                        break
                if base is not None:
                    break
        if base is not None:
            extra.append(base)
            logger.info(
                "layered smoke will also load base editor '%s' then unload both",
                base_name,
            )

    _log_gpu(f"before_editor:{name}")
    before = _gpu_used_mb()
    t0 = time.time()
    hybrid = None
    try:
        hcfg = _single_editor_hybrid_config(cfg, profile, extra_profiles=extra)
        hybrid = HybridImageEditor(hcfg)
        image = Image.open(image_path).convert("RGB")
        action = {
            "type": "freeform_instruction",
            "description": prompt,
            "prompt": prompt,
            "operation_type": "brightness" if name == "cv2" else "global_edit",
            "metadata": {},
        }
        # force this editor (skip router wander)
        if hasattr(hybrid, "edit_with_tool"):
            out = hybrid.edit_with_tool(image, action, name)
        else:
            out = hybrid.edit(image, action)
        if out is None:
            raise RuntimeError("editor returned None")
        out_path = out_dir / f"{component}_{name}.png"
        out.convert("RGB").save(out_path)
        changed = out.size != image.size or out.tobytes() != image.tobytes()
        report.add(
            CaseResult(
                component=component,
                name=name,
                ok=True,
                seconds=time.time() - t0,
                detail=(
                    f"saved {out_path.name}; "
                    f"{'pixels changed' if changed else 'unchanged/noop-like'}"
                ),
                vram_before_mb=before,
                vram_after_mb=_gpu_used_mb(),
                output=str(out_path),
            )
        )
    except Exception as e:
        report.add(
            CaseResult(
                component=component,
                name=name,
                ok=False,
                seconds=time.time() - t0,
                detail=f"{type(e).__name__}: {e}",
                vram_before_mb=before,
                vram_after_mb=_gpu_used_mb(),
            )
        )
        logger.error("editor %s failed:\n%s", name, traceback.format_exc())
    finally:
        # Drop registry adapters / pipelines held by hybrid
        if hybrid is not None:
            try:
                reg = getattr(hybrid, "registry", None)
                if reg is not None and hasattr(reg, "_adapters"):
                    for k, ad in list(reg._adapters.items()):
                        if ad is not None and hasattr(ad, "unload"):
                            try:
                                ad.unload()
                            except Exception:
                                pass
                        reg._adapters[k] = None
                    reg._adapters.clear()
            except Exception:
                pass
            try:
                hybrid.tool_map.clear()
            except Exception:
                pass
        release_cuda(hybrid)
        _log_gpu(f"after_editor:{name}")


def _partial_report_path(out_dir: Path, component: str, name: str) -> Path:
    return out_dir / f".smoke_partial_{component}_{name}.json"


def _run_editor_subprocess(
    *,
    cfg_path: Path,
    component: str,
    name: str,
    image_path: Path,
    out_dir: Path,
    prompt: str,
    skip_api: bool,
    timeout_sec: float,
    heartbeat_sec: float,
    report: SmokeReport,
) -> None:
    """Run one editor in a child process; kill on timeout so VRAM can be freed."""
    partial = _partial_report_path(out_dir, component, name)
    if partial.exists():
        try:
            partial.unlink()
        except OSError:
            pass

    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--config",
        str(cfg_path),
        "--input",
        str(image_path),
        "--output-dir",
        str(out_dir),
        "--prompt",
        prompt,
        "--only",
        component,
        "--only-editors",
        name,
        # child: no nested timeout; parent enforces budget
        "--timeout-sec",
        "0",
        "--report-file",
        str(partial),
        "--in-process",
    ]
    if skip_api:
        cmd.append("--skip-api")

    budget = f"{timeout_sec:.0f}s" if timeout_sec > 0 else "unlimited"
    logger.warning(
        "[TIMER] start %s/%s  budget=%s  heartbeat=%.0fs",
        component,
        name,
        budget,
        heartbeat_sec,
    )
    t0 = time.time()
    before = _gpu_used_mb()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=os.environ.copy(),
        stdout=None,
        stderr=None,
    )
    timed_out = False
    try:
        while True:
            wait = heartbeat_sec if heartbeat_sec > 0 else 5.0
            try:
                proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                elapsed = time.time() - t0
                logger.warning(
                    "[TIMER] %s/%s still running  elapsed=%.0fs / budget=%s  pid=%s",
                    component,
                    name,
                    elapsed,
                    budget,
                    proc.pid,
                )
                if timeout_sec > 0 and elapsed >= timeout_sec:
                    timed_out = True
                    logger.error(
                        "[TIMEOUT] %s/%s exceeded %.0fs — killing pid=%s",
                        component,
                        name,
                        timeout_sec,
                        proc.pid,
                    )
                    proc.kill()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        logger.error("child pid=%s did not exit after kill", proc.pid)
                    break
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    elapsed = time.time() - t0
    if timed_out:
        report.add(
            CaseResult(
                component=component,
                name=name,
                ok=False,
                seconds=elapsed,
                detail=f"TIMEOUT after {timeout_sec:.0f}s (treated as stuck)",
                vram_before_mb=before,
                vram_after_mb=_gpu_used_mb(),
            )
        )
        release_cuda()
        _log_gpu(f"after_timeout:{name}")
        return

    # Prefer child's partial report; fall back to exit code
    if partial.is_file():
        try:
            data = json.loads(partial.read_text(encoding="utf-8"))
            for row in data.get("results") or []:
                report.add(
                    CaseResult(
                        component=str(row.get("component") or component),
                        name=str(row.get("name") or name),
                        ok=bool(row.get("ok")),
                        seconds=float(row.get("seconds") or elapsed),
                        detail=str(row.get("detail") or ""),
                        vram_before_mb=row.get("vram_before_mb"),
                        vram_after_mb=row.get("vram_after_mb"),
                        output=row.get("output"),
                    )
                )
            return
        except Exception as e:
            logger.warning("failed to read partial report %s: %s", partial, e)

    rc = proc.returncode
    report.add(
        CaseResult(
            component=component,
            name=name,
            ok=rc == 0,
            seconds=elapsed,
            detail=(
                f"child exit={rc} (no partial report)"
                if rc != 0
                else "child ok (no partial report)"
            ),
            vram_before_mb=before,
            vram_after_mb=_gpu_used_mb(),
        )
    )


def smoke_editor_pool(
    cfg: Dict[str, Any],
    *,
    phase: str,
    component: str,
    image_path: Path,
    out_dir: Path,
    prompt: str,
    report: SmokeReport,
    only_editors: Optional[Sequence[str]],
    skip: Sequence[str],
    skip_api: bool,
    fail_fast: bool = False,
    cfg_path: Optional[Path] = None,
    timeout_sec: float = 180.0,
    heartbeat_sec: float = 15.0,
    in_process: bool = False,
) -> bool:
    """Return False if fail_fast triggered."""
    profiles = _profiles_for_phase(cfg, phase)
    selected = _pick_profiles(
        profiles,
        only_editors=only_editors,
        skip=skip,
        skip_api=skip_api,
    )
    if not selected:
        logger.warning(
            "No %s profiles selected (phase=%s). Check enabled_editors / filters.",
            component,
            phase,
        )
        return True
    logger.warning(
        "Will smoke %d %s editors one-by-one (unload between): %s",
        len(selected),
        component,
        ", ".join(str(p.get("name")) for p in selected),
    )
    if timeout_sec > 0:
        logger.warning(
            "per-editor budget=%.0fs  heartbeat=%.0fs  isolate=%s",
            timeout_sec,
            heartbeat_sec,
            "subprocess" if not in_process else "in-process",
        )
    for profile in selected:
        name = str(profile.get("name") or "unknown")
        if (not in_process) and cfg_path is not None and timeout_sec > 0:
            _run_editor_subprocess(
                cfg_path=cfg_path,
                component=component,
                name=name,
                image_path=image_path,
                out_dir=out_dir,
                prompt=prompt,
                skip_api=skip_api,
                timeout_sec=timeout_sec,
                heartbeat_sec=heartbeat_sec,
                report=report,
            )
        else:
            t_budget = timeout_sec if timeout_sec > 0 else None
            logger.warning(
                "[TIMER] start %s/%s in-process  budget=%s",
                component,
                name,
                f"{t_budget:.0f}s" if t_budget else "unlimited",
            )
            smoke_one_editor(
                cfg,
                profile,
                component=component,
                image_path=image_path,
                out_dir=out_dir,
                prompt=prompt,
                report=report,
                all_profiles=profiles,
            )
            last = report.results[-1] if report.results else None
            if (
                last is not None
                and last.name == name
                and t_budget is not None
                and last.seconds > t_budget
                and last.ok
            ):
                # Soft warn: in-process path cannot hard-kill mid-CUDA.
                logger.error(
                    "[SLOW] %s/%s took %.0fs > budget %.0fs (in-process cannot kill)",
                    component,
                    name,
                    last.seconds,
                    t_budget,
                )
                last.ok = False
                last.detail = (
                    f"TIMEOUT soft-fail: took {last.seconds:.0f}s > {t_budget:.0f}s; "
                    f"was: {last.detail}"
                )
        if fail_fast and report.results and not report.results[-1].ok:
            logger.error("fail-fast: stopping editor pool after %s", profile.get("name"))
            return False
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--config",
        default=str(ROOT / "multimodal_config.yaml"),
        help="agent preset or YAML path (default: full)",
    )
    p.add_argument("--input", default="", help="input image path")
    p.add_argument(
        "--output-dir",
        default=str(ROOT / "scripts" / "smoke_out"),
        help="directory for edited previews + report.json",
    )
    p.add_argument(
        "--prompt",
        default="slightly increase brightness and contrast",
        help="instruction used for VLM / editors / evaluators",
    )
    p.add_argument(
        "--only",
        default="",
        help=f"comma list of components: {','.join(COMPONENT_CHOICES)}",
    )
    p.add_argument(
        "--only-editors",
        default="",
        help="comma list of editor short names to include",
    )
    p.add_argument(
        "--skip",
        default="",
        help="comma list of editor short names to skip (e.g. bagel)",
    )
    p.add_argument(
        "--skip-api",
        action="store_true",
        help="skip hosted editors (VLM and evaluator calls are independent)",
    )
    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop after first failed case",
    )
    p.add_argument(
        "--timeout-sec",
        type=float,
        default=180.0,
        help="per-editor wall-clock budget in seconds (0=disable). Default 180.",
    )
    p.add_argument(
        "--heartbeat-sec",
        type=float,
        default=15.0,
        help="log [TIMER] heartbeat while an editor is running (default 15)",
    )
    p.add_argument(
        "--report-file",
        default="",
        help="optional path to write this run's report JSON (child/partial runs)",
    )
    p.add_argument(
        "--in-process",
        action="store_true",
        help="run editors in this process (used by timeout subprocess children)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    _load_env()

    only = [x.strip() for x in args.only.split(",") if x.strip()] or list(
        COMPONENT_CHOICES
    )
    for c in only:
        if c not in COMPONENT_CHOICES:
            raise SystemExit(f"unknown component {c!r}; choose from {COMPONENT_CHOICES}")

    only_editors = [x.strip() for x in args.only_editors.split(",") if x.strip()] or None
    skip = [x.strip() for x in args.skip.split(",") if x.strip()]

    from photoagent.config_loader import resolve_config_path

    cfg_path = Path(resolve_config_path(args.config))
    cfg = _load_config(cfg_path)
    image_path = Path(args.input).resolve() if args.input else _find_default_image()
    if not image_path.is_file():
        raise SystemExit(f"input image not found: {image_path}")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timeout_sec = float(args.timeout_sec)
    heartbeat_sec = max(1.0, float(args.heartbeat_sec))
    # Child of a timed parent always runs in-process with no nested timeout.
    in_process = bool(args.in_process) or timeout_sec <= 0

    logger.warning("=" * 72)
    logger.warning("PhotoAgent component smoke")
    logger.warning("config=%s", cfg_path)
    logger.warning("input=%s", image_path)
    logger.warning("components=%s", ",".join(only))
    logger.warning(
        "strategy=sequential editors, unload+empty_cache between each local model"
    )
    logger.warning(
        "timeout=%.0fs heartbeat=%.0fs in_process=%s",
        timeout_sec,
        heartbeat_sec,
        in_process,
    )
    logger.warning("resolved_devices=%s", cfg.get("_resolved_devices"))
    logger.warning("=" * 72)
    _log_gpu("start")

    report = SmokeReport()

    def maybe_stop() -> bool:
        if args.fail_fast and report.results and not report.results[-1].ok:
            logger.error("fail-fast: stopping after first failure")
            return True
        return False

    if "vlm" in only:
        smoke_vlm(cfg, image_path, report, prompt=args.prompt)
        if maybe_stop():
            return _finish(report, out_dir, report_file=args.report_file)

    if "simple_evaluator" in only:
        smoke_evaluator(
            cfg, image_path, report, which="simple_evaluator", prompt=args.prompt
        )
        if maybe_stop():
            return _finish(report, out_dir, report_file=args.report_file)

    if "evaluator" in only:
        smoke_evaluator(
            cfg, image_path, report, which="evaluator", prompt=args.prompt
        )
        if maybe_stop():
            return _finish(report, out_dir, report_file=args.report_file)

    if "simple_editor" in only:
        cont = smoke_editor_pool(
            cfg,
            phase="simple",
            component="simple_editor",
            image_path=image_path,
            out_dir=out_dir,
            prompt=args.prompt,
            report=report,
            only_editors=only_editors,
            skip=skip,
            skip_api=args.skip_api,
            fail_fast=args.fail_fast,
            cfg_path=cfg_path,
            timeout_sec=timeout_sec,
            heartbeat_sec=heartbeat_sec,
            in_process=in_process,
        )
        if not cont:
            return _finish(report, out_dir, report_file=args.report_file)

    if "exec_editor" in only:
        smoke_editor_pool(
            cfg,
            phase="exec",
            component="exec_editor",
            image_path=image_path,
            out_dir=out_dir,
            prompt=args.prompt,
            report=report,
            only_editors=only_editors,
            skip=skip,
            skip_api=args.skip_api,
            fail_fast=args.fail_fast,
            cfg_path=cfg_path,
            timeout_sec=timeout_sec,
            heartbeat_sec=heartbeat_sec,
            in_process=in_process,
        )

    return _finish(report, out_dir, report_file=args.report_file)


def _finish(
    report: SmokeReport, out_dir: Path, report_file: str = ""
) -> int:
    summary = report.summary()
    report_path = Path(report_file).resolve() if report_file else (out_dir / "report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.warning("=" * 72)
    logger.warning(
        "DONE: %d/%d OK  → %s",
        summary["ok"],
        summary["total"],
        report_path,
    )
    for r in report.results:
        if not r.ok:
            logger.warning("  FAIL %s/%s: %s", r.component, r.name, r.detail)
        elif r.seconds >= 60:
            logger.warning(
                "  SLOW %s/%s: %.1fs", r.component, r.name, r.seconds
            )
    logger.warning("=" * 72)
    _log_gpu("end")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    # Avoid importing agent (clip) until needed inside helper; keep CLI responsive.
    sys.exit(main())
