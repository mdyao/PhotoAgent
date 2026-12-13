"""image_edit_utils: noop detection."""

import unittest

from PIL import Image

from photoagent.sub_agents.image_edit_utils import (
    EditNoopError,
    images_effectively_unchanged,
)


class TestImageEditUtils(unittest.TestCase):
    def test_unchanged_same_object(self):
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        self.assertTrue(images_effectively_unchanged(img, img.copy()))

    def test_changed_after_enhance(self):
        before = Image.new("RGB", (32, 32), color=(10, 10, 10))
        after = Image.new("RGB", (32, 32), color=(200, 10, 10))
        self.assertFalse(images_effectively_unchanged(before, after))

    def test_different_size_not_unchanged(self):
        a = Image.new("RGB", (32, 32), color=(1, 2, 3))
        b = Image.new("RGB", (64, 64), color=(1, 2, 3))
        self.assertFalse(images_effectively_unchanged(a, b))

    def test_edit_noop_error_carries_editor(self):
        err = EditNoopError("gemini_pro")
        self.assertEqual(err.editor, "gemini_pro")


if __name__ == "__main__":
    unittest.main()
