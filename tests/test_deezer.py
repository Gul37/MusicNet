import io
import json
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from src import deezer as dz


def _song(seed: int, sec: float = 30.0, sr: int = 22050) -> np.ndarray:
    """Жасанды «ән»: әр 0,5 с сайын ауысатын аккордтар (саусақ ізі мен хрома үшін жеткілікті құрылым)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(0.5 * sr)) / sr
    parts = []
    for _ in range(int(sec / 0.5)):
        notes = 220 * 2 ** (rng.integers(0, 24, 3) / 12)
        parts.append(sum(np.sin(2 * np.pi * f * t) for f in notes) * np.hanning(len(t)))
    return (np.concatenate(parts) / 3).astype(np.float32)


def _wav(y: np.ndarray, sr: int = 22050) -> bytes:
    b = io.BytesIO()
    sf.write(b, y, sr, format="WAV")
    return b.getvalue()


class DeezerTests(unittest.TestCase):
    def test_search_keeps_only_tracks_with_preview(self):
        payload = {"data": [
            {"id": 1, "title": "Ән", "artist": {"name": "Әнші"}, "album": {"title": "A", "cover_medium": "c"},
             "preview": "https://x/1.mp3", "link": "https://deezer/1", "duration": 200},
            {"id": 2, "title": "Үзіндісіз", "artist": {"name": "B"}, "album": {}, "preview": ""},
        ]}
        with mock.patch.object(dz, "_get", return_value=json.dumps(payload).encode()) as g:
            out = dz.search("Қайрат Нұртас", 10)
        self.assertEqual([r["id"] for r in out], [1])
        self.assertEqual(out[0]["artist"], "Әнші")
        self.assertIn("q=%D2%9A", g.call_args[0][0])            # кириллица URL-де дұрыс кодталған

    def test_api_error_is_raised(self):
        with mock.patch.object(dz, "_get", return_value=b'{"error": {"message": "Quota limit exceeded"}}'):
            with self.assertRaises(RuntimeError):
                dz.search("x")

    def test_compare_finds_same_recording_and_original(self):
        song, other = _song(1), _song(2)
        items = [{"id": 10, "title": "Басқа", "artist": "B", "preview": "u2"},
                 {"id": 11, "title": "Сол ән", "artist": "A", "preview": "u1"}]
        rows = dz.compare(song, 22050, items, audio=[_wav(other), _wav(song[22050 * 5:22050 * 25])])
        self.assertEqual(rows[0]["id"], 11)
        self.assertEqual(rows[0]["verdict"], "same")
        self.assertNotEqual(rows[1]["verdict"], "same")
        rows[0]["release_date"], rows[1]["release_date"] = "2014-01-02", "2023-10-01"
        self.assertEqual(dz.probable_original(rows)["id"], 11)

    def test_compare_skips_failed_downloads(self):
        self.assertEqual(dz.compare(_song(3), 22050, [{"id": 1, "preview": "u"}], audio=[None]), [])

    def test_compare_maps_results_when_a_download_failed(self):
        song = _song(4)
        items = [{"id": 1, "preview": "u1"}, {"id": 2, "preview": "u2"}]
        rows = dz.compare(song, 22050, items, audio=[None, _wav(song[22050 * 5:22050 * 25])])
        self.assertEqual([r["id"] for r in rows], [2])
        self.assertEqual(rows[0]["verdict"], "same")

    def test_query_from_filename(self):
        self.assertEqual(dz.query_from_filename("KOKTE - BAYANSULU.mp3"), "KOKTE BAYANSULU")
        self.assertEqual(dz.query_from_filename("Bol Janimda (cover Toregali) - Auka.mp3"), "Bol Janimda Auka")
        self.assertEqual(dz.query_from_filename("Қазан (www.lightaudio.ru).m4a"), "Қазан")
        self.assertEqual(dz.query_from_filename("audio.mp3"), "")
        self.assertEqual(dz.query_from_filename("1404_2016.mp3"), "")
        self.assertEqual(dz.query_from_filename("Roza_Alqoza_Men_seni_2018.mp3"), "Roza Alqoza Men seni")

    def test_display_keeps_foreign_names_latin(self):
        self.assertEqual(dz.display_kk("Black Or White", "Michael Jackson"), ("Black Or White", "Michael Jackson"))
        self.assertEqual(dz.display_kk("Fairytale", "Milky Chance"), ("Fairytale", "Milky Chance"))
        self.assertEqual(dz.display_kk("Sondaiym bar endi", "BayanSulu"), ("Сондаийм бар енди", "БаянСулу"))
        self.assertEqual(dz.display_kk("24 SAGAT", "ALTAIR x ABBI"), ("24 САГАТ", "АЛТАЙР x АББИ"))

    def test_original_skips_karaoke_and_tribute_versions(self):
        kar = {"id": 1, "title": "Song (Karaoke Version)", "artist": "K", "verdict": "melody", "release_date": "2010"}
        vsq = {"id": 2, "title": "Song", "artist": "Vitamin String Quartet", "verdict": "melody", "release_date": "2011"}
        self.assertIsNone(dz.probable_original([kar, vsq]))
        own = {"id": 3, "title": "Song", "artist": "Nickelback", "verdict": "same", "release_date": "2012"}
        self.assertEqual(dz.probable_original([kar, vsq, own])["id"], 3)

    def test_transliteration(self):
        self.assertEqual(dz.kk_to_latin("Баянсұлу Көкте"), "Bayansulu Kokte")
        self.assertEqual(dz.latin_to_kk("Kairat Nurtas"), "Кайрат Нуртас")
        self.assertEqual(dz.latin_to_kk("Zhanar Dugalova"), "Жанар Дугалова")
        self.assertEqual(dz.latin_to_kk("Dimash Qudaibergen"), "Димаш Қудайберген")
        self.assertEqual(dz.latin_to_kk("BayanSulu"), "БаянСулу")
        self.assertEqual(dz.latin_to_kk("KOKTE"), "КОКТЕ")
        self.assertEqual(dz.latin_to_kk("ALTAIR x ABBI"), "АЛТАЙР x АББИ")
        self.assertEqual(dz.latin_to_kk("Сен мені түсінбедің"), "Сен мені түсінбедің")

    def test_lookup_reports_original_and_uses_latin_for_cyrillic_names(self):
        same = {"id": 2, "title": "KOKTE", "artist": "BayanSulu", "verdict": "same", "link": "l2"}
        old = {"id": 1, "title": "KOKTE", "artist": "Old", "verdict": "melody", "link": "l1"}
        queries = []
        def fake_search(q, limit=25):
            queries.append(q)
            return [] if dz.has_cyrillic(q) else [{"id": 1}, {"id": 2}]
        with mock.patch.object(dz, "search", side_effect=fake_search), \
             mock.patch.object(dz, "fetch_previews", return_value=[b"x", b"y"]), \
             mock.patch.object(dz, "compare", return_value=[dict(same), dict(old)]), \
             mock.patch.object(dz, "release_dates", return_value={1: "2014-01-02", 2: "2023-10-01"}):
            r = dz.lookup(np.zeros(22050 * 5, np.float32), 22050, "Көкте - Баянсұлу.mp3")
        self.assertEqual(r["status"], "found")
        self.assertEqual(queries[:2], ["Көкте Баянсұлу", "Kokte Bayansulu"])
        self.assertEqual(r["same"]["id"], 2)
        self.assertEqual(r["original"]["id"], 1)

    def test_lookup_failed_downloads_is_error_not_not_found(self):
        with mock.patch.object(dz, "search", return_value=[{"id": 1, "preview": "u"}]), \
             mock.patch.object(dz, "fetch_previews", return_value=[None]):
            r = dz.lookup(np.zeros(22050 * 5, np.float32), 22050, "KOKTE - BAYANSULU.mp3")
        self.assertEqual(r["status"], "error")

    def test_lookup_network_error_does_not_raise(self):
        with mock.patch.object(dz, "search", side_effect=TimeoutError("read timed out")):
            r = dz.lookup(np.zeros(22050 * 5, np.float32), 22050, "KOKTE - BAYANSULU.mp3")
        self.assertEqual(r["status"], "error")
        self.assertEqual(dz.lookup(np.zeros(10, np.float32), 22050, "audio.wav")["status"], "no_query")


if __name__ == "__main__":
    unittest.main()
