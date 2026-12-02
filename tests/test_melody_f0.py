import unittest

import numpy as np

from src.melody_f0 import melody_chroma, melody_qmax, middle

HOP = 0.016


def _f0_from_notes(midi_notes, note_sec=0.5, rest_every=4):
    """Ноталар тізбегі → F0 (Гц) және вокал маскасы; әр rest_every-ноттан кейін қысқа үзіліс."""
    f0, voiced = [], []
    for i, n in enumerate(midi_notes):
        k = int(note_sec / HOP)
        f0 += [440.0 * 2 ** ((n - 69) / 12)] * k
        voiced += [True] * k
        if (i + 1) % rest_every == 0:
            f0 += [0.0] * 10
            voiced += [False] * 10
    return np.array(f0, np.float32), np.array(voiced)


class MelodyF0Test(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.tune = list(rng.integers(60, 72, 80))
        self.other = list(rng.integers(60, 72, 80))

    def test_transposed_melody_matches_better_than_other(self):
        q = melody_chroma(*_f0_from_notes(self.tune), HOP)
        same_up3 = melody_chroma(*_f0_from_notes([n + 3 for n in self.tune]), HOP)
        other = melody_chroma(*_f0_from_notes(self.other), HOP)
        s_same, s_other = melody_qmax(*q, *same_up3), melody_qmax(*q, *other)
        self.assertGreater(s_same, 2 * max(s_other, 1.0))

    def test_unvoiced_frames_are_invalid_and_silence_does_not_match(self):
        f0 = np.zeros(2000, np.float32)
        M, valid = melody_chroma(f0, np.zeros(2000, bool), HOP)
        self.assertFalse(valid.any())
        self.assertEqual(float(np.abs(M).sum()), 0.0)
        q = melody_chroma(*_f0_from_notes(self.tune), HOP)
        self.assertEqual(melody_qmax(*q, M, valid), 0.0)


    def test_middle_crop(self):
        self.assertEqual(middle(1000, 10, 20), slice(400, 600))     # 100 с трек → 40–60 с
        self.assertEqual(middle(150, 10, 20), slice(0, 150))        # қысқа трек — толық
        self.assertEqual(middle(1000, 10, None), slice(0, 1000))


if __name__ == "__main__":
    unittest.main()
