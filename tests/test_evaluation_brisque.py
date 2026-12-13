import importlib.util
import unittest

import numpy as np
from PIL import Image

from photoagent.sub_agents.evaluation import MultimodalValueEvaluator
from photoagent.sub_agents.evaluation_brisque import score_brisque_compat
from photoagent.sub_agents.evaluation_fusion import uses_legacy_local_weight_format


class _DummyBrisque:
    def __init__(self, result):
        self._result = result

    def score(self, _img_array):
        return self._result


class _FallbackBrisque:
    def score(self, _img_array):
        raise TypeError("only 0-dimensional arrays can be converted to Python scalars")

    def load_image(self, img_array):
        return img_array

    def remove_alpha_channel(self, image):
        return image

    def calculate_brisque_features(self, _image, kernel_size=7, sigma=7 / 6):
        del kernel_size, sigma
        return np.array([np.array([12.0]), np.float64(24.0)], dtype=object)

    def calculate_image_quality_score(self, features):
        self.last_features = features
        return 37.0


class TestBrisqueScalarCoercion(unittest.TestCase):
    def _make_evaluator(self, result):
        evaluator = MultimodalValueEvaluator.__new__(MultimodalValueEvaluator)
        evaluator.use_brisque = True
        evaluator.brisque_model = _DummyBrisque(result)
        return evaluator

    def test_nested_object_array_score(self):
        image = Image.new("RGB", (8, 8), color="white")
        result = np.array([np.array([42.0])], dtype=object)
        evaluator = self._make_evaluator(result)

        score = evaluator._calculate_brisque_score(image)

        self.assertAlmostEqual(score, 0.42)

    def test_nested_list_score(self):
        image = Image.new("RGB", (8, 8), color="white")
        evaluator = self._make_evaluator([[15.0]])

        score = evaluator._calculate_brisque_score(image)

        self.assertAlmostEqual(score, 0.15)

    @unittest.skipUnless(importlib.util.find_spec("skimage"), "needs scikit-image")
    def test_fallback_flattens_feature_arrays(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        model = _FallbackBrisque()

        score = score_brisque_compat(model, image)

        self.assertAlmostEqual(score, 37.0)
        self.assertTrue(np.array_equal(model.last_features, np.array([12.0, 24.0, 12.0, 24.0])))

    def test_ugc_key_alone_does_not_trigger_legacy_weight_format(self):
        self.assertFalse(
            uses_legacy_local_weight_format(
                {"clip": 0.18, "aesthetic": 0.20, "imagereward": 0.18, "ugc": 0.12, "brisque": 0.16}
            )
        )
        self.assertTrue(uses_legacy_local_weight_format({"local": 1.0, "ugc": 0.12}))


if __name__ == "__main__":
    unittest.main()
