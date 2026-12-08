import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.kz_instrument import Probe, _metrics, middle_crop


class KobyzProbeTests(unittest.TestCase):
    def test_probe_outputs_probabilities_per_segment(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "probe.npz"
            w = np.zeros(960, np.float32); w[0] = 2.0
            np.savez(p, mu=np.zeros(960, np.float32), sd=np.ones(960, np.float32), w=w, b=np.float32(0.0))
            (Path(d) / "meta.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
            pr = Probe(p)
            F = np.zeros((3, 960), np.float32); F[:, 0] = [-3.0, 0.0, 3.0]
            seg = pr.segment_p(F)
            self.assertEqual(seg.shape, (3,))
            self.assertTrue(seg[0] < 0.5 < seg[2])
            self.assertAlmostEqual(seg[1], 0.5, places=6)
            self.assertAlmostEqual(pr.track_p(F), float(seg.mean()), places=6)

    def test_middle_crop_keeps_center(self):
        y = np.arange(32000 * 100, dtype=np.float32)
        c = middle_crop(y, sec=10)
        self.assertEqual(len(c), 32000 * 10)
        self.assertEqual(c[0], (len(y) - len(c)) // 2)
        self.assertIs(middle_crop(y[:100], sec=10).base, y)

    def test_metrics_counts(self):
        m = _metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.7, 0.1]), 0.5)
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["false_alarm"], 0.5)


if __name__ == "__main__":
    unittest.main()
