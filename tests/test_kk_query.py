import unittest

from src.kk_query import has_cyrillic, smart_translate, translate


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

    def test_nllb_dropped_words_restored(self):
        fake = lambda text: "Music from a window on a rainy day."              # NLLB «мұңлы»-ны түсірді
        r = smart_translate("жаңбырлы күні терезенің алдында отырып тыңдайтын мұңлы әуен", fake)
        self.assertEqual((r["method"], r["restored"]), ("nllb", ["sad"]))
        self.assertEqual(r["prompt"], "Music from a window on a rainy day, sad")
        r = smart_translate("жаңбырлы күні терезенің алдында отырып тыңдайтын мұңлы әуен", lambda t: "a sad song on a rainy day")
        self.assertEqual(r["restored"], [])                                     # бар сөз қайталанбайды


if __name__ == "__main__":
    unittest.main()
