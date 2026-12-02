import unittest

import numpy as np

from src import calibration as cal
from src.plagiarism import copied_segments


class CalibrationTest(unittest.TestCase):
    def test_ece_zero_for_calibrated_and_platt_fixes_overconfidence(self):
        rng = np.random.default_rng(0)
        p_true = rng.uniform(0, 1, 20000)
        y = (rng.uniform(0, 1, len(p_true)) < p_true).astype(int)
        self.assertLess(cal.reliability(p_true, y)["ece"], 0.02)
        over = cal.sigmoid(4 * cal.logit(p_true))            # тым сенімді модель
        before = cal.reliability(over, y)["ece"]
        params = cal.fit_platt(cal.logit(over), y)
        after = cal.reliability(cal.apply_platt(params, cal.logit(over)), y)["ece"]
        self.assertGreater(before, 0.1)
        self.assertLess(after, 0.03)
        self.assertAlmostEqual(params["w"][0], 0.25, delta=0.05)   # 4 есе созылған логитті кері қысады


class CopiedFractionTest(unittest.TestCase):
    def test_finds_diagonal(self):
        B = np.zeros((80, 300), np.uint8)
        for k in range(40):                                   # сұраныстың 20–59 кадрлары ↔ кандидаттың 100–139
            B[20 + k, 100 + k + (k % 3 == 0)] = 1             # темп аздап ауытқиды
        seg = copied_segments(B)
        self.assertTrue(0.45 <= seg["fraction"] <= 0.55, seg["fraction"])
        a, b, r = seg["ranges"][0]
        self.assertLessEqual(abs(a - 20), 1)
        self.assertLessEqual(abs(b - 60), 1)
        self.assertLessEqual(abs(r - 100), 2)

    def test_ignores_scattered_points(self):
        rng = np.random.default_rng(1)
        B = (rng.uniform(0, 1, (80, 300)) < 0.04).astype(np.uint8)     # cross-recurrence тығыздығы ≈ 4 %
        self.assertLess(copied_segments(B)["fraction"], 0.05)
        self.assertEqual(copied_segments(np.zeros((5, 5), np.uint8))["fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
