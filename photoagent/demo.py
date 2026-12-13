"""Gradio web demo. Run photoagent-demo [--config paper] on localhost."""

from __future__ import annotations

import argparse
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Optional

from photoagent.errors import http_error
from photoagent.types import EditRequest
from photoagent.validation import MAX_UPLOAD_BYTES, validate_image, validate_options

_lock = threading.Lock()
_service = None
_config: Optional[str] = None
_jobs: deque[tempfile.TemporaryDirectory] = deque(maxlen=64)
_DEFAULT = "preset default"


def _get_service():
    global _service
    if _service is None:
        from photoagent.service import PhotoAgentService

        _service = PhotoAgentService(config_path=_config)
    return _service


def _edit(
    image_path: Optional[str], instruction: str, gear: str, max_rounds: float,
    style: str = _DEFAULT, quality: str = "balanced",
):
    import gradio as gr

    if not image_path:
        raise gr.Error("Upload a photo first.")
    if max_rounds not in range(6):
        raise gr.Error("Choose 0 to 5 rounds.")
    steps = int(max_rounds) or None
    style_name = None if style == _DEFAULT else style
    work = None
    try:
        validate_options(steps, quality, style_name)
        validate_image(image_path)
        with _lock:
            work = tempfile.TemporaryDirectory(prefix="photoagent_demo_")
            out = Path(work.name) / "edited.png"
            res = _get_service().edit(EditRequest(
                input_path=image_path, output_path=str(out), prompt=instruction or "",
                gear=None if gear == _DEFAULT else gear,
                max_steps=steps, style=style_name, quality=quality,
            ))
            if not res.success or not out.is_file() or not out.stat().st_size:
                raise RuntimeError("Edit failed.")
            summary = f"**{res.exit_kind}** · **edits applied** {res.edits_applied}"
            if res.initial_score is not None and res.final_score is not None:
                summary += f" · **Score** {res.initial_score:.3f} → {res.final_score:.3f}"
            if len(_jobs) == _jobs.maxlen:
                _jobs.popleft().cleanup()
            _jobs.append(work)
            return (image_path, str(out)), summary, res.trajectory
    except Exception as exc:
        if work:
            work.cleanup()
        raise gr.Error(http_error(exc)[1]) from None


def build_demo():
    import gradio as gr

    from photoagent.retouch import load_styles

    with gr.Blocks(title="PhotoAgent", delete_cache=(600, 3600)) as demo:
        gr.Markdown(
            "# PhotoAgent\nPerceive → plan → edit → evaluate. "
            "[Paper](https://arxiv.org/abs/2602.22809) · "
            "[Project](https://mdyao.github.io/PhotoAgent/)"
        )
        with gr.Row():
            with gr.Column(scale=1):
                # Avoid Gradio decoding untrusted pixels before the callback checks dimensions.
                inp = gr.File(type="filepath", label="Photo", file_types=[
                    ".png", ".jpg", ".jpeg", ".webp",
                ])
                instr = gr.Textbox(label="Instruction (optional)",
                                   placeholder="e.g. warmer evening light, remove the trash can")
                gear = gr.Radio([_DEFAULT, "light", "standard", "vivid", "bold", "none"],
                                value=_DEFAULT, label="Strength (gear)")
                rounds = gr.Slider(0, 5, value=0, step=1,
                                   label="Max rounds (0 = preset / gear default)")
                style = gr.Dropdown([_DEFAULT, "none", "auto", *load_styles()],
                                    value=_DEFAULT, label="Style")
                quality = gr.Radio(["fast", "balanced", "best"], value="balanced", label="Quality")
                btn = gr.Button("Edit", variant="primary")
            with gr.Column(scale=2):
                cmp = gr.ImageSlider(label="Before / after", type="filepath")
                summary = gr.Markdown()
                hist = gr.JSON(label="Edit history")
        btn.click(_edit, [inp, instr, gear, rounds, style, quality], [cmp, summary, hist])
    return demo


def main(argv=None) -> None:
    global _config
    ap = argparse.ArgumentParser(prog="photoagent-demo")
    ap.add_argument("--config", default=None,
                    help="preset (api | retouch | paper | full) or YAML path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args(argv)
    from photoagent.env_loader import load_project_env

    load_project_env()
    _config = args.config
    build_demo().queue(max_size=4).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        max_file_size=MAX_UPLOAD_BYTES,
    )


if __name__ == "__main__":
    main()
