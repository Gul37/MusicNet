"""Әуен желісі (melody_net) және гибрид іздеу."""
import unittest

import numpy as np
import torch

from src import matching as m
from src import melody_net as mn
from tests.test_matching import melody_track


class MelodyNetTest(unittest.TestCase):
    def test_embedding_is_normalised_and_transposition_invariant(self):
        torch.manual_seed(0)
        net = mn.MelodyNet().eval()
        x = torch.rand(4, 1, 12, mn.WIN)
        e = net(x)
        self.assertEqual(tuple(e.shape), (4, mn.EMB))
        self.assertTrue(torch.allclose(e.norm(dim=1), torch.ones(4), atol=1e-5))
        for k in (1, 5, 11):                           # кез келген тонға жылжыту — сол вектор
            self.assertTrue(torch.allclose(net(torch.roll(x, k, dims=2)), e, atol=1e-5))

    def test_augmented_view_shape(self):
        rng = np.random.default_rng(0)
        Fm = np.abs(rng.normal(size=(12, 200))).astype(np.float32)
        v = mn.view(Fm, 50, rng)
        self.assertEqual(v.shape, (12, mn.WIN))
        self.assertTrue(np.all(v >= 0))

    def test_hybrid_check_finds_transposed_copy(self):
        import tempfile
        from pathlib import Path
        import soundfile as sf
        files = []
        with tempfile.TemporaryDirectory() as d:
            for i in range(6):
                p = Path(d) / f"song_{i}.wav"
                sf.write(p, melody_track(i), m.SR)
                files.append(p)
            lib = m.build_from_files(files, log=lambda *_: None)
        torch.manual_seed(0)
        index = mn.MelodyIndex(mn.MelodyNet().eval(), lib, cache=None, log=lambda *_: None)
        self.assertEqual(len(index.off), len(lib.names) + 1)
        short = index.shortlist(m.chroma(melody_track(4, transpose=2)), k=3)
        self.assertEqual(len(short), 3)
        res = m.check(lib, melody_track(4, transpose=2), net_index=index)
        self.assertEqual(res["method"], "hybrid")
        self.assertIsNone(res["match"])
        # 6 ән < NET_SHORTLIST, сондықтан бәрі Qmax-қа түседі: нәтиже классикалықпен бірдей болуы керек
        self.assertEqual(res["suspects"][0]["name"], "song_4")
        self.assertEqual(res["suspects"][0]["transpose"], 2)


if __name__ == "__main__":
    unittest.main()
