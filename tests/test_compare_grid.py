"""Tests for compare_grid utility."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from photoagent.compare_grid import (
    build_compare_grid,
    discover_output_pairs,
    save_batch_compare_grid,
)


class TestCompareGrid(unittest.TestCase):
    def test_build_small_grid(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "a.jpg"
            dst = td_path / "b.jpg"
            Image.new("RGB", (80, 60), (200, 0, 0)).save(src)
            Image.new("RGB", (80, 60), (0, 200, 0)).save(dst)
            out = build_compare_grid([(src, dst)], td_path / "grid.jpg", cols=1)
            self.assertTrue(out.is_file())
            with Image.open(out) as im:
                self.assertGreater(im.width, 100)
                self.assertGreater(im.height, 60)

    def test_discover_pairs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in"
            out = root / "out"
            inp.mkdir()
            out.mkdir()
            Image.new("RGB", (10, 10)).save(inp / "0001.jpg")
            Image.new("RGB", (10, 10), (1, 1, 1)).save(out / "0001.jpg")
            Image.new("RGB", (10, 10)).save(out / "compare_grid.jpg")
            pairs = discover_output_pairs(inp, out)
            self.assertEqual(len(pairs), 1)
            grid = save_batch_compare_grid(inp, out, cols=1)
            self.assertIsNotNone(grid)
            self.assertTrue(grid.is_file())

    def test_many_pairs_not_capped_at_nine(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in"
            out = root / "out"
            inp.mkdir()
            out.mkdir()
            for i in range(12):
                name = f"{i:04d}.jpg"
                Image.new("RGB", (20, 16), (i * 10, 0, 0)).save(inp / name)
                Image.new("RGB", (20, 16), (0, i * 10, 0)).save(out / name)
            grid = save_batch_compare_grid(inp, out, cols=3, max_rows=1, limit=12)
            self.assertIsNotNone(grid)
            # max_rows=1 would only fit 3 if hard-capped; auto-expand must include all 12
            # 3 cols → 4 rows of tiles; canvas taller than a single-row grid
            with Image.open(grid) as im:
                self.assertGreater(im.height, 16 * 2)


if __name__ == "__main__":
    unittest.main()
