import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import plagiarism, storage
from src.report import fmt_p, originality_text, segments_csv

GENRES = ["pop", "rock"]
CHECK = {"match": None, "no_library": False, "library_size": 10, "ai": 0.8,
         "ai_detail": {"p": 0.8, "seg": [0.9, 0.7, 0.2, 0.1], "calibrated": False},
         "suspects": [{"name": "Song X", "p_copy": 0.97, "copied_fraction": 0.5, "score": 60,
                       "copied": [{"query_sec": 0.0, "ref_sec": 30.0, "dur_sec": 6.0}]}],
         "similar": []}


def _A():
    P = np.array([[0.8, 0.2], [0.6, 0.4], [0.3, 0.7], [0.1, 0.9]])
    return {"genre_seg": P, "instr_rows": [{"label": "Piano", "index": 1, "level": "clear", "mean": 0.6}],
            "instr_P": np.array([[0.0, 0.6, 0.1]]), "instr_starts": [0.0], "check": CHECK}


class ReportTest(unittest.TestCase):
    def test_csv_has_every_analysis_per_segment(self):
        rows = list(csv.reader(io.StringIO(segments_csv(_A(), GENRES, None, offset=10.0).decode("utf-8-sig"))))
        head = rows[0]
        for col in ("genre", "p_pop", "ai_prob", "instr_Piano", "plagiarism_song", "plagiarism_song_sec"):
            self.assertIn(col, head)
        r1, r3 = dict(zip(head, rows[1])), dict(zip(head, rows[3]))
        self.assertEqual(r1["start_sec"], "10.0")
        self.assertEqual(r1["ai_prob"], "0.9")
        self.assertEqual(r1["plagiarism_song"], "Song X")
        self.assertEqual(float(rows[2][head.index("plagiarism_song_sec")]), 33.0)   # 3 с кейін сол әнде 30 + 3
        self.assertEqual(r3["plagiarism_song"], "")                                   # 6–9 с сәйкес аралықтан тыс
        self.assertEqual(len(rows), 5)

    def test_csv_without_check_keeps_old_columns(self):
        A = _A()
        del A["check"]
        head = next(csv.reader(io.StringIO(segments_csv(A, GENRES, None).decode("utf-8-sig"))))
        self.assertNotIn("ai_prob", head)
        self.assertNotIn("plagiarism_song", head)

    def test_fmt_p_never_claims_certainty(self):
        self.assertEqual(fmt_p(0.997), ">99%")
        self.assertEqual(fmt_p(0.004), "<1%")
        self.assertEqual(fmt_p(0.42), "42%")

    def test_summary_statuses(self):
        self.assertEqual(plagiarism.summary(CHECK)["status"], "suspect")
        self.assertEqual(plagiarism.summary({"no_library": True})["status"], "no_library")
        self.assertEqual(plagiarism.summary({"match": {"name": "A"}})["status"], "match")
        sm = plagiarism.summary({"match": {"name": "A"}, "suspects": [], "library_size": 10,
                                 "similar": [{"name": "B", "p_copy": 0.03}]})
        self.assertEqual((sm["others"]["status"], sm["others"]["song"]), ("none", "B"))
        txt = originality_text(sm)
        self.assertIn("«A»", txt); self.assertIn("«B»", txt)
        self.assertEqual(plagiarism.summary({"suspects": [], "library_size": 5})["status"], "none")

    def test_none_still_has_percentage(self):
        res = {"suspects": [], "library_size": 5,
               "similar": [{"name": "A", "p_copy": 0.03}, {"name": "B", "p_copy": 0.12}, {"name": "C", "p_copy": None}]}
        s = plagiarism.summary(res)
        self.assertEqual((s["status"], s["song"], s["p"]), ("none", "B", 0.12))
        self.assertIn("12%", originality_text(s))
        self.assertIsNone(plagiarism.summary(None))


class HistoryColumnsTest(unittest.TestCase):
    def test_plagiarism_and_ai_saved_and_old_rows_empty(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "u.sqlite3"
            storage.init_storage(db)
            storage.add_analysis(db, "u", "old.wav", 10, 0, 10, "pop", 0.5, None, [])
            storage.add_analysis(db, "u", "new.wav", 10, 0, 10, "pop", 0.5, None, [],
                                 plagiarism=plagiarism.summary(CHECK), ai_prob=0.8)
            new, old = storage.list_analyses(db, "u")
            self.assertEqual(new["plagiarism"]["song"], "Song X")
            self.assertAlmostEqual(new["ai_prob"], 0.8)
            self.assertIsNone(old["plagiarism"])
            self.assertIsNone(old["ai_prob"])


if __name__ == "__main__":
    unittest.main()
