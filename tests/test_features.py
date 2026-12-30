import unittest

import numpy as np

from src.features import INPUT_SHAPE, WINDOW_SAMPLES, fix_length, log_mel


class FeatureTests(unittest.TestCase):
    def test_shape_and_finite_on_silence(self):
        out = log_mel(np.zeros(WINDOW_SAMPLES, dtype=np.int16))
        self.assertEqual(out.shape, INPUT_SHAPE)
        self.assertTrue(np.isfinite(out).all())

    def test_int16_matches_float(self):
        pcm = np.random.default_rng(0).integers(-3000, 3000, WINDOW_SAMPLES).astype(np.int16)
        np.testing.assert_allclose(log_mel(pcm), log_mel(pcm.astype(np.float32) / 32768), atol=1e-6)

    def test_wrong_length_rejected(self):
        with self.assertRaises(ValueError):
            log_mel(np.zeros(100, dtype=np.float32))
        self.assertEqual(len(fix_length(np.zeros(100))), WINDOW_SAMPLES)


if __name__ == "__main__":
    unittest.main()
