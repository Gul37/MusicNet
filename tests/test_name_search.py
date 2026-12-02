import unittest

import numpy as np

from src.kk_query import is_description
from src.name_search import display_name, find_by_name, similar_to, tokens


def _index(names):
    rng = np.random.default_rng(0)
    E = rng.normal(size=(len(names), 8)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return {"names": names, "paths": [f"{n}.mp3" for n in names], "emb": E}


NAMES = ["3244_Ninety_One_Su_A", "Ninety One Lady 2016", "Britney Spears - Toxic", "Zubanys_Zeksenuly_Alakolim_ai",
         "Дима Билан - Держи", "Ariana Grande - 7 Rings", "Rihanna — Disturbia", "2RAR_Ake",
         "AURORA — Theme (www.lightaudio.ru)"]


class NameSearchTest(unittest.TestCase):
    def found(self, q):
        ix = _index(NAMES)
        return {NAMES[i] for i, _ in find_by_name(ix, q)}

    def test_spellings(self):
        both = {"3244_Ninety_One_Su_A", "Ninety One Lady 2016"}
        for q in ("ninety one", "91", "ninetyone"):
            self.assertEqual(self.found(q), both)
        self.assertEqual(self.found("Бритни Спирс"), {"Britney Spears - Toxic"})
        self.assertEqual(self.found("Зұбаныш Жексенұлы"), {"Zubanys_Zeksenuly_Alakolim_ai"})
        self.assertEqual(self.found("2rar"), {"2RAR_Ake"})

    def test_no_false_matches(self):
        self.assertEqual(self.found("dimash"), set())               # «Дима» емес
        self.assertNotIn("Ariana Grande - 7 Rings", self.found("rihanna"))

    def test_similar_excludes_found_and_display(self):
        ix = _index(NAMES)
        sim = similar_to(ix, [0, 1], k=3)
        self.assertTrue(all(i not in (0, 1) for i, _ in sim))
        self.assertEqual(display_name("AURORA — Theme (www.lightaudio.ru)"), "AURORA — Theme")
        self.assertEqual(tokens("2Rar 91")[:2], ["tuo", "rar"])

    def test_description_vs_name(self):
        for q in ("rock", "sad piano", "мұңды ән"):
            self.assertTrue(is_description(q))
        for q in ("the weeknd", "кайрат нуртас", "ninety one"):
            self.assertFalse(is_description(q))


if __name__ == "__main__":
    unittest.main()
