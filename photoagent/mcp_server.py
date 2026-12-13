"""PhotoAgent as an MCP server, usable from Claude Code / Claude Desktop / Cursor / ChatGPT etc.

    pip install -e ".[mcp]"
    photoagent-mcp                                  # stdio (default)
    photoagent-mcp --transport streamable-http      # HTTP on PHOTOAGENT_MCP_PORT (8765)

Claude Code:  claude mcp add photoagent -- photoagent-mcp
Other hosts:  {"mcpServers": {"photoagent": {"command": "photoagent-mcp"}}}

The server reads keys from the environment / .env like the CLI, and uses the preset
in PHOTOAGENT_CONFIG (default ``api``).
"""

from __future__ import annotations

import argparse
import inspect
import io
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, List, Optional

try:  # mcp >= 2
    from mcp.server.mcpserver import Image as MCPImage
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    from mcp.server.fastmcp import Image as MCPImage  # type: ignore[no-redef]

from PIL import Image

from photoagent.env_loader import load_project_env
from photoagent.errors import http_error
from photoagent.result_serialization import format_trajectory
from photoagent.types import EditRequest
from photoagent.validation import stage_image, validate_options

INSTRUCTIONS = (
    "PhotoAgent edits real photographs like a careful photo editor: it looks at the photo, "
    "plans small edits (exposure, color, composition, cleanup, relighting...), applies them "
    "with the best available tool, scores every result and keeps only improvements. "
    "Call edit_photo with a local image path. Leave `instruction` empty to just make the "
    "photo better, or describe the goal. `gear` sets how bold the edits may be."
)

server = MCPServer(name="photoagent", instructions=INSTRUCTIONS)
_lock = threading.Lock()
_service = None


def _get_service():
    global _service
    if _service is None:
        from photoagent.service import PhotoAgentService

        _service = PhotoAgentService(config_path=os.environ.get("PHOTOAGENT_CONFIG") or None)
    return _service


def _preview(path: str, max_side: int = 1024) -> MCPImage:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
    return MCPImage(data=buf.getvalue(), format="jpeg")


def _artifacts(out: Path) -> tuple[Path, Path, Path]:
    # Publish the image last so a visible output always has its completed history.
    return out.with_suffix(".photoagent.json"), out.with_suffix(".holistic.png"), out


def _check_root(path: Path, root: Optional[Path]) -> None:
    if root is not None and not path.resolve().is_relative_to(root):
        raise ValueError("Path outside the allowed directory.")


def _output_path(src: Path, requested: Optional[str], root: Optional[Path]) -> Path:
    if requested is None:
        while True:
            out = src.with_name(f"{src.stem}_photoagent_{uuid.uuid4().hex}.png")
            if not any(os.path.lexists(p) for p in _artifacts(out)):
                return out
    target = Path(requested).expanduser()
    out = target.parent.resolve() / target.name
    _check_root(out.parent, root)
    for path in _artifacts(out):
        if path.is_symlink():
            raise FileExistsError("Output must not be a symbolic link.")
        if path == src or (path.exists() and path.samefile(src)):
            raise ValueError("Output must not overwrite the input.")
        if path.exists():
            raise FileExistsError("Output or associated file already exists.")
    if out.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("Output must be PNG, JPEG or WebP.")
    return out


def _snapshot(src: Path, dest: Path, root: Optional[Path]) -> None:
    """Validate and edit the same private copy even if the caller replaces the input."""
    with src.open("rb") as source:
        _check_root(src, root)
        if not os.path.samestat(os.fstat(source.fileno()), src.stat()):
            raise ValueError("Input changed during upload.")
        stage_image(source, dest)


def _publish(staged: Path, out: Path) -> None:
    """Atomic no-clobber creation, including when another writer wins after preflight."""
    created = []
    try:
        for source, dest in zip(_artifacts(staged), _artifacts(out)):
            if source.is_file():
                os.link(source, dest)
                created.append((source, dest))
    except BaseException:
        for source, dest in created:
            if dest.exists() and dest.samefile(source):
                dest.unlink()
        raise


@server.tool(structured_output=False)
def edit_photo(
    image_path: str,
    instruction: str = "",
    gear: str = "",
    output_path: Optional[str] = None,
    max_rounds: Optional[int] = None,
    quality: str = "balanced",
    style: str = "",
) -> List[Any]:
    """Edit a photo with PhotoAgent and return a summary plus a preview of the result.

    Args:
        image_path: absolute path of the input photo (png / jpg / webp).
        instruction: optional goal, e.g. "warmer evening light, remove the trash can".
            Empty = general beautification.
        gear: light | standard | vivid | bold (how strong the edits may be), none
            (follow the instruction only), or "" for the preset default (standard).
        output_path: new destination, or a unique file next to the input by default.
        max_rounds: optional round limit per attempt (1 to 20).
        style: preset default (empty), none, auto or a named color style.
        quality: fast (≈20-60 s, cheapest) | balanced | best (more rounds and candidates).
    """
    validate_options(max_rounds, quality, style)
    load_project_env()
    allowed = os.environ.get("PHOTOAGENT_MCP_ALLOWED_DIR")
    root = Path(allowed).expanduser().resolve(strict=True) if allowed else None
    with _lock:
        src = Path(image_path).expanduser().resolve()
        _check_root(src, root)
        if not src.is_file():
            raise FileNotFoundError("Input image not found.")
        out = _output_path(src, output_path, root)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".photoagent_") as work:
            staged = Path(work) / out.name
            snapshot = Path(work) / "input"
            _snapshot(src, snapshot, root)
            request = EditRequest(
                input_path=str(snapshot), output_path=str(staged), prompt=instruction,
                gear=gear or None, max_steps=max_rounds, quality=quality, style=style or None,
            )
            try:
                result = _get_service().edit(request)
            except Exception as exc:
                return [f"Status: failed\n{http_error(exc)[1]}\nTrajectory: unavailable"]
            trajectory = format_trajectory(result.trajectory)
            if not result.success or not staged.is_file() or not staged.stat().st_size:
                return [f"Status: failed\n{trajectory}"]
            preview = _preview(str(staged))
            _check_root(out.parent, root)
            _publish(staged, out)
            history = _artifacts(staged)[0].is_file()

    lines = [f"Saved: {out}", f"Status: {result.exit_kind}"]
    if result.initial_score is not None and result.final_score is not None:
        lines.append(
            f"Score: {result.initial_score:.3f} -> {result.final_score:.3f} "
            f"({result.final_score - result.initial_score:+.3f})"
        )
    lines.append(f"Edits applied: {result.edits_applied}")
    if history:
        lines.append(f"Edit history (JSON): {_artifacts(out)[0]}")
    if result.exit_kind == "unchanged_vetoed":
        lines.append("No edit was kept. The saved image may be reoriented or re-encoded.")
    lines.append(trajectory)
    return ["\n".join(lines), preview]


@server.tool()
def photoagent_status() -> str:
    """Check local provider configuration without probing the network."""
    from photoagent.doctor import run_doctor

    buf = io.StringIO()
    run_doctor(stream=buf)
    return buf.getvalue()


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(prog="photoagent-mcp", description=__doc__.split("\n")[0])
    ap.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http", "sse"])
    ap.add_argument("-v", "--verbose", action="store_true", help="log progress to stderr")
    args = ap.parse_args(argv)
    import logging

    # stdout carries the MCP protocol; keep agent logs on stderr and quiet by default.
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR, force=True)
    if args.transport == "stdio":
        server.run("stdio")
    else:
        port = int(os.getenv("PHOTOAGENT_MCP_PORT", "8765"))
        if "port" in inspect.signature(server.run).parameters:
            server.run(args.transport, port=port)
        else:
            server.settings.port = port
            server.run(args.transport)


if __name__ == "__main__":
    main()
