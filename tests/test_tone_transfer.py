import unittest

import numpy as np
from PIL import Image, ImageEnhance

from photoagent.sub_agents.tone_transfer import transfer_tone


class TestToneTransfer(unittest.TestCase):
    def test_keeps_original_content_and_size_but_takes_tone(self):
        rng = np.random.default_rng(0)
        base = (rng.random((300, 400, 3)) * 120).astype(np.uint8)  # dark textured photo
        orig = Image.fromarray(base)
        # "generative" result: brighter, smaller (like a ~1 MP API output)
        edited = ImageEnhance.Brightness(orig).enhance(1.6).resize((200, 150))
        out = transfer_tone(orig, edited, align=False)
        self.assertEqual(out.size, orig.size)
        o, r = np.asarray(orig, float), np.asarray(out, float)
        self.assertGreater(r.mean(), o.mean() + 15)  # took the brightening
        # content (texture) comes from the original: strong pixel correlation
        self.assertGreater(np.corrcoef(o[..., 0].ravel(), r[..., 0].ravel())[0, 1], 0.95)


if __name__ == "__main__":
    unittest.main()
