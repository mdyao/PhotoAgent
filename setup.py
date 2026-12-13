"""Bundle repository YAML configs into non-editable wheel distributions."""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_ROOT = Path(__file__).resolve().parent


class _BuildPyWithConfigs(_build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        dest = Path(self.build_lib) / "photoagent" / "_pkg_data"
        dest.mkdir(parents=True, exist_ok=True)
        for root_file in ("multimodal_config.yaml", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            src_file = _ROOT / root_file
            if src_file.is_file():
                shutil.copy2(src_file, dest / root_file)
        src_cfg = _ROOT / "config"
        if src_cfg.is_dir():
            for yaml_file in src_cfg.rglob("*.yaml"):
                rel = yaml_file.relative_to(_ROOT)
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(yaml_file, target)
        src_studio_static = _ROOT / "studio" / "static"
        if src_studio_static.is_dir():
            dest_static = Path(self.build_lib) / "studio" / "static"
            dest_static.mkdir(parents=True, exist_ok=True)
            for asset in src_studio_static.iterdir():
                if asset.is_file():
                    shutil.copy2(asset, dest_static / asset.name)


setup(cmdclass={"build_py": _BuildPyWithConfigs})
