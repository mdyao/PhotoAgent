"""Regression: LocalDiffusion / ICEdit / ZImage 勿双重加非重入锁导致首次 edit 死锁。"""
from __future__ import annotations

import threading
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from photoagent.sub_agents.editor_registry import (
    LocalDiffusionAdapter,
    LocalICEditAdapter,
    ModelCapabilityProfile,
    ZImageAdapter,
)


def _run_with_timeout(fn, timeout_s: float = 2.0) -> None:
    """在独立线程跑 fn；超时则判定为死锁。"""
    err: list = []

    def _target():
        try:
            fn()
        except Exception as e:  # noqa: BLE001 — 收集后在主线程断言
            err.append(e)

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        raise AssertionError(
            f"edit() hung >{timeout_s}s — likely non-reentrant Lock deadlock"
        )
    if err:
        raise err[0]


class TestLazyAdapterNoDoubleLock(unittest.TestCase):
    def test_local_diffusion_first_edit_does_not_deadlock(self):
        profile = ModelCapabilityProfile(
            name="flux2",
            model_type="local_diffusion",
            display_name="FLUX.2",
            api_config={"pipeline_type": "flux2_klein"},
        )
        adapter = LocalDiffusionAdapter(profile)
        fake = MagicMock()
        fake.edit.return_value = Image.new("RGB", (8, 8), color=(1, 2, 3))

        with patch(
            "photoagent.sub_agents.execution.FluxImageEditor", return_value=fake
        ):
            img = Image.new("RGB", (8, 8))
            _run_with_timeout(
                lambda: adapter.edit(img, {"prompt": "brighten", "type": "global_edit"})
            )
        fake.edit.assert_called_once()
        self.assertIs(adapter._editor, fake)

    def test_zimage_first_edit_does_not_deadlock(self):
        profile = ModelCapabilityProfile(
            name="zimage_turbo",
            model_type="zimage",
            display_name="Z-Image",
            api_config={},
        )
        adapter = ZImageAdapter(profile)
        fake = MagicMock()
        fake.edit.return_value = Image.new("RGB", (4, 4))

        with patch(
            "photoagent.sub_agents.execution.ZImageImageEditor", return_value=fake
        ):
            _run_with_timeout(
                lambda: adapter.edit(
                    Image.new("RGB", (4, 4)), {"prompt": "x", "type": "global_edit"}
                )
            )
        fake.edit.assert_called_once()

    def test_icedit_first_edit_does_not_deadlock(self):
        profile = ModelCapabilityProfile(
            name="icedit",
            model_type="local_icedit",
            display_name="ICEdit",
            api_config={"clone_dir": "third_party/ICEdit"},
        )
        adapter = LocalICEditAdapter(profile)
        fake = MagicMock()
        fake.edit.return_value = Image.new("RGB", (4, 4))

        with (
            patch(
                "photoagent.sub_agents.icedit_bootstrap.try_prepare_local_icedit",
                return_value=None,
            ),
            patch(
                "photoagent.sub_agents.icedit_bootstrap.icedit_repo_ready",
                return_value=True,
            ),
            patch(
                "photoagent.sub_agents.execution.LocalICEditImageEditor", return_value=fake
            ),
        ):
            _run_with_timeout(
                lambda: adapter.edit(
                    Image.new("RGB", (4, 4)), {"prompt": "x", "type": "global_edit"}
                )
            )
        fake.edit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
