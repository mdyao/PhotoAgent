#!/usr/bin/env python3
"""
Loopback HTTP wrapper for PhotoAgent BaseAPIImageEditor (ICEdit): GET /info, POST /run_file.
Delegates diptych framing and editing to PhotoAgent's own ICEdit helper utilities.
"""
import argparse
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

from PIL import Image


# 与上游一致：便于使用仓库内魔改 peft（若存在）
def _prepend_sys_path(clone_root: Path) -> None:
    icedit_pkg = clone_root / "icedit"
    if icedit_pkg.is_dir():
        p = str(icedit_pkg.resolve())
        if p not in sys.path:
            sys.path.insert(0, p)


_pipe = None
_pipe_lock = threading.Lock()


def _get_pipe(flux_path: str, lora_path: str, cpu_offload: bool):
    global _pipe
    import torch
    from diffusers import FluxFillPipeline

    with _pipe_lock:
        if _pipe is None:
            t0 = time.time()
            print(f"[icedit-local-api] loading FluxFillPipeline from {flux_path!r} …", flush=True)
            _pipe = FluxFillPipeline.from_pretrained(flux_path, torch_dtype=torch.bfloat16)
            _pipe.load_lora_weights(lora_path)
            if cpu_offload:
                _pipe.enable_model_cpu_offload()
            else:
                _pipe = _pipe.to("cuda")
            print(f"[icedit-local-api] pipeline ready in {time.time() - t0:.1f}s", flush=True)
        return _pipe


def _run_edit(
    image_path: str,
    prompt: str,
    *,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    clone_root: Path,
    flux_path: str,
    lora_path: str,
    cpu_offload: bool,
) -> Image.Image:
    import torch

    from photoagent.sub_agents.icedit_bootstrap import (
        build_icedit_diptych,
        crop_icedit_right_pane,
    )

    _prepend_sys_path(clone_root)
    pipe = _get_pipe(flux_path, lora_path, cpu_offload)

    with Image.open(image_path) as src:
        canvas, edit_mask, diptych_prompt = build_icedit_diptych(src, prompt)
    canvas_w, canvas_h = canvas.size

    rng_device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = torch.Generator(rng_device).manual_seed(int(seed))

    with torch.inference_mode():
        out_diptych = pipe(
            prompt=diptych_prompt,
            image=canvas,
            mask_image=edit_mask,
            height=canvas_h,
            width=canvas_w,
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(num_inference_steps),
            generator=rng,
        ).images[0]
    return crop_icedit_right_pane(out_diptych)


def _build_app(
    clone_root: Path,
    flux_path: str,
    lora_path: str,
    cpu_offload: bool,
    out_dir: Path,
):
    from fastapi import FastAPI, File, Form, UploadFile

    app = FastAPI(title="ICEdit local API", version="1.0")

    @app.get("/info")
    def info() -> Dict[str, Any]:
        return {
            "service": "icedit-local-api",
            "status": "ok",
        }

    @app.post("/run_file")
    async def run_file(
        file: UploadFile = File(...),
        prompt: str = Form(...),
        negative_prompt: str = Form(""),
        height: int = Form(512),
        width: int = Form(512),
        num_steps: int = Form(28),
        cfg_guidance: float = Form(50.0),
        seed: int = Form(0),
        task_type: str = Form("edit"),
    ) -> Dict[str, Any]:
        del negative_prompt, height, width, task_type  # 与上游 inference 对齐，当前未用
        suffix = Path(file.filename or "in.png").suffix or ".png"
        fd, in_path = tempfile.mkstemp(suffix=suffix, prefix="icedit_in_")
        os.close(fd)
        try:
            raw = await file.read()
            with open(in_path, "wb") as f:
                f.write(raw)
            img = _run_edit(
                in_path,
                prompt,
                seed=seed,
                num_inference_steps=num_steps,
                guidance_scale=cfg_guidance,
                clone_root=clone_root,
                flux_path=flux_path,
                lora_path=lora_path,
                cpu_offload=cpu_offload,
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            final_path = str(out_dir / f"out_{int(time.time() * 1000)}.png")
            img.save(final_path)
            return {"status": "success", "output_path": final_path}
        except Exception as e:
            return {"status": "error", "message": str(e)}
        finally:
            for p in (in_path,):
                try:
                    os.remove(p)
                except OSError:
                    pass

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=23450)
    parser.add_argument(
        "--clone-root",
        type=Path,
        required=True,
        help="ICEdit 仓库根目录（含 icedit/ 子目录）",
    )
    parser.add_argument("--flux-path", default="black-forest-labs/FLUX.1-Fill-dev")
    parser.add_argument("--lora-path", default="sanaka87/ICEdit-MoE-LoRA")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="编辑结果落盘目录（默认同 clone-root/icedit_api_outputs）",
    )
    args = parser.parse_args()
    clone_root = args.clone_root.resolve()
    out_dir = args.output_dir or (clone_root / "icedit_api_outputs")
    _prepend_sys_path(clone_root)

    try:
        import torch  # noqa: F401
        import uvicorn
    except ImportError as e:
        print("请安装: pip install -e '.[local,server]'", file=sys.stderr)
        raise SystemExit(1) from e

    app = _build_app(clone_root, args.flux_path, args.lora_path, args.cpu_offload, out_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", workers=1)


if __name__ == "__main__":
    main()
