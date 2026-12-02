"""Кітапханадан іздеу: жазбаны тану (fingerprint) және әуен ұқсастығы (chroma + Qmax).

Деректер синтезделеді: әр «ән» — кездейсоқ нота тізбегінен тұратын 24 секундтық әуен (гармоникалары бар).
"""
import tempfile
import unittest
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src import matching as m


def melody_track(seed: int, sec: float = 24.0, transpose: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    notes = rng.integers(57, 76, size=int(sec / 0.5))          # әр 0,5 с жаңа нота
    t = np.arange(int(0.5 * m.SR)) / m.SR
    env = np.minimum(1.0, t / 0.02) * np.exp(-t * 3)
    parts = []
    for n in notes:
        f = librosa.midi_to_hz(n + transpose)
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3))
        parts.append(tone * env)
    y = np.concatenate(parts).astype(np.float32)
    return y / np.abs(y).max() * 0.8


class MatchingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.files = []
        for i in range(6):
            p = Path(cls.tmp.name) / f"song_{i}.wav"
            sf.write(p, melody_track(i), m.SR)
            cls.files.append(p)
        cls.lib = m.build_from_files(cls.files, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_recording_is_identified_with_offset(self):
        y = melody_track(2)[4 * m.SR:16 * m.SR]
        y = y + np.random.default_rng(0).normal(0, 0.02, len(y)).astype(np.float32)   # шу
        res = m.check(self.lib, y)
        self.assertIsNotNone(res["match"])
        self.assertEqual(res["match"]["name"], "song_2")
        self.assertAlmostEqual(res["match"]["offset_sec"], 4.0, delta=0.1)

    def test_transposed_copy_is_suspected_not_identified(self):
        y = melody_track(4, transpose=2)                            # сол әуен, 2 жартытон жоғары
        res = m.check(self.lib, y)
        self.assertIsNone(res["match"])                             # жазбасы басқа
        self.assertTrue(res["suspects"])
        self.assertEqual(res["suspects"][0]["name"], "song_4")
        self.assertEqual(res["suspects"][0]["transpose"], 2)

    def test_unrelated_melody_gives_nothing(self):
        res = m.check(self.lib, melody_track(99))
        self.assertIsNone(res["match"])
        self.assertEqual(res["suspects"], [])

    def test_merged_index_finds_songs_from_both_parts(self):
        a = m.build_from_files(self.files[:4], log=lambda *_: None)
        b = m.build_from_files(self.files[4:], log=lambda *_: None)
        lib = a.merged(b)
        self.assertEqual(lib.names, self.lib.names)
        self.assertEqual(lib.frames(5).shape, self.lib.frames(5).shape)
        y = melody_track(5)[2 * m.SR:14 * m.SR]
        self.assertEqual(m.check(lib, y)["match"]["name"], "song_5")         # екінші бөліктен
        self.assertEqual(m.check(lib, melody_track(1, transpose=-3))["suspects"][0]["name"], "song_1")

    def test_index_round_trip(self):
        path = Path(self.tmp.name) / "index.npz"
        self.lib.save(path)
        lib2 = m.Library.load(path)
        self.assertEqual(lib2.names, self.lib.names)
        self.assertTrue(np.array_equal(lib2.fp_hash, self.lib.fp_hash))
        self.assertEqual(lib2.frames(3).shape, self.lib.frames(3).shape)


if __name__ == "__main__":
    unittest.main()
