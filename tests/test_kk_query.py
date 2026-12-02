import unittest

from src.kk_query import has_cyrillic, translate


class KkQueryTest(unittest.TestCase):
    def test_suffixes_and_categories(self):
        r = translate("домбырамен айтылған мұңды баяу ән")
        self.assertEqual(r["unknown"], [])
        for w in ("sad", "slow", "song", "dombra"):
            self.assertIn(w, r["prompt"])

    def test_phrases_and_no_duplicate_vocals(self):
        self.assertEqual(translate("әйел дауысымен романтикалық ән")["prompt"], "romantic song with female vocals")
        self.assertIn("lullaby", translate("бесік жыры")["prompt"])

    def test_russian_and_english(self):
        self.assertEqual(translate("весёлая танцевальная музыка")["prompt"], "happy cheerful dance music")
        self.assertEqual(translate("lofi chill")["prompt"], "lofi chill")

    def test_unknown_words(self):
        r = translate("абракадабра")
        self.assertEqual((r["prompt"], r["unknown"]), ("", ["абракадабра"]))
        self.assertTrue(has_cyrillic("Қаракөз"))
        self.assertFalse(has_cyrillic("piano"))


if __name__ == "__main__":
    unittest.main()
