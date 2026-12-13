"""Keep API imports independent of the optional local ML stack."""

import subprocess
import sys
from textwrap import dedent


def test_api_without_local_dependencies():
    # Isolate module caches so even a CPU-torch CI worker exercises the missing imports.
    script = """
        import importlib
        import os
        import pkgutil
        import sys

        os.environ.clear()
        os.environ.update(PHOTOAGENT_NO_DOTENV="1", PHOTOAGENT_VLM_PROVIDER="ollama")

        blocked = {"torch", "torchvision", "transformers"}

        class _FilterFinder:
            def __init__(self, finder):
                self._finder = finder

            def find_spec(self, name, path=None, target=None):
                if name.split(".", 1)[0] in blocked:
                    return None
                return self._finder.find_spec(name, path, target)

            def __getattr__(self, attr):
                return getattr(self._finder, attr)

        sys.meta_path[:] = [
            _FilterFinder(f) if hasattr(f, "find_spec") else f for f in sys.meta_path
        ]
        import photoagent

        for module in pkgutil.walk_packages(photoagent.__path__, "photoagent."):
            extra = {"photoagent.api_server": "fastapi", "photoagent.mcp_server": "mcp"}
            if module.name in extra and importlib.util.find_spec(extra[module.name]) is None:
                continue
            importlib.import_module(module.name)

        from photoagent.cli import main
        from photoagent.sub_agents.evaluation import MultimodalValueEvaluator
        from photoagent.sub_agents.execution import FluxImageEditor, LocalICEditImageEditor

        assert main(["doctor"]) == 0
        for cls in (FluxImageEditor, LocalICEditImageEditor, MultimodalValueEvaluator):
            try:
                cls()
            except ImportError as exc:
                assert "pip install -e '.[local]'" in str(exc), exc
            else:
                raise AssertionError(f"{cls.__name__} accepted missing PyTorch")
    """
    proc = subprocess.run(
        [sys.executable, "-c", dedent(script)], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "torch not installed" in proc.stdout
    assert "ollama" in proc.stdout
    assert "Traceback" not in proc.stderr
