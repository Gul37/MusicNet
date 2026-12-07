import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src import storage
from src.auth import init_db, register_user


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = Path(self.temp_dir.name) / "users.sqlite3"
        init_db(self.db)
        storage.init_storage(self.db)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_history_is_per_user_and_can_be_cleared(self):
        storage.add_analysis(self.db, "aru", "a.mp3", 120, 0, 120, "jazz", 0.9, "pad", ["Saxophone"])
        storage.add_analysis(self.db, "aru", "b.mp3", 60, 10, 40, "rock", 0.7, None, [])
        storage.add_analysis(self.db, "dana", "c.wav", 30, 0, 30, "pop", 0.8, "lead", [])

        mine = storage.list_analyses(self.db, "aru")
        self.assertEqual([r["filename"] for r in mine], ["b.mp3", "a.mp3"])
        self.assertEqual(mine[1]["instruments"], ["Saxophone"])
        self.assertEqual(len(storage.list_analyses(self.db)), 3)
        self.assertEqual(storage.genre_counts(self.db), {"jazz": 1, "rock": 1, "pop": 1})

        storage.add_comparison(self.db, "aru", "a.mp3", "b.mp3", "jazz", "rock", 0.9, 0.7, 0.61)
        self.assertEqual(storage.list_comparisons(self.db, "aru")[0]["similarity"], 0.61)
        self.assertEqual(storage.list_comparisons(self.db, "dana"), [])

        self.assertEqual(storage.clear_analyses(self.db, "aru"), 3)  # 2 талдау + 1 салыстыру
        self.assertEqual(len(storage.list_analyses(self.db)), 1)
        self.assertEqual(storage.list_comparisons(self.db), [])

    def test_leaderboard_orders_by_correct_answers_then_accuracy(self):
        for ok in [True, True, False]:
            storage.add_quiz_answer(self.db, "aru", "Ару", "genre", ok)
        for ok in [True, True]:
            storage.add_quiz_answer(self.db, "dana", "Дана", "instr", ok)

        board = storage.leaderboard(self.db)
        self.assertEqual([r["username"] for r in board], ["dana", "aru"])
        self.assertEqual([r["rank"] for r in board], [1, 2])
        self.assertAlmostEqual(board[1]["accuracy"], 2 / 3)
        self.assertEqual([r["username"] for r in storage.leaderboard(self.db, "genre")], ["aru"])
        with self.assertRaises(ValueError):
            storage.add_quiz_answer(self.db, "aru", "Ару", "unknown", True, None)

    def test_delete_user_removes_all_records(self):
        register_user("aru", "safe-pass-123", "Ару", self.db, email="aru@example.com")
        storage.add_analysis(self.db, "aru", "a.mp3", 10, 0, 10, "jazz", 0.9, None, [])
        storage.add_quiz_answer(self.db, "aru", "Ару", "class", True)
        storage.add_comparison(self.db, "aru", "a.mp3", "b.mp3", "jazz", "pop", 0.9, 0.8, 0.5)
        self.assertEqual(storage.list_users(self.db)[0]["analyses"], 1)
        self.assertEqual(storage.list_users(self.db)[0]["comparisons"], 1)

        storage.delete_user(self.db, "aru")
        self.assertEqual(storage.totals(self.db)["users"], 0)
        self.assertEqual(storage.totals(self.db)["analyses"], 0)
        self.assertEqual(storage.totals(self.db)["quiz_answers"], 0)
        self.assertEqual(storage.totals(self.db)["comparisons"], 0)

    def test_prefs_have_defaults_and_reject_unknown_values(self):
        self.assertEqual(storage.get_prefs(self.db, "aru"), storage.DEFAULT_PREFS)
        storage.set_prefs(self.db, "aru", {"mark_hits": False, "audio_source": "example", "part_len": 60})
        self.assertEqual(storage.get_prefs(self.db, "aru"),
                         {"mark_hits": False, "audio_source": "example", "part_len": 60})
        with self.assertRaises(ValueError):
            storage.set_prefs(self.db, "aru", {"part_len": 999})
        with self.assertRaises(ValueError):
            storage.set_prefs(self.db, "aru", {"colour": "red"})

    def test_user_quiz_stats_and_rank(self):
        for ok in [True, True, False]:
            storage.add_quiz_answer(self.db, "aru", "Ару", "genre", ok)
        storage.add_quiz_answer(self.db, "aru", "Ару", "instr", True)
        storage.add_quiz_answer(self.db, "dana", "Дана", "class", True)

        st = storage.user_quiz_stats(self.db, "aru")
        self.assertEqual((st["answered"], st["correct"], st["sessions"]), (4, 3, 1))
        self.assertEqual((st["rank"], st["players"]), (1, 2))
        self.assertEqual(st["per_kind"]["genre"], {"answered": 3, "correct": 2})
        self.assertEqual(storage.user_quiz_stats(self.db, "dana")["rank"], 2)
        nobody = storage.user_quiz_stats(self.db, "nobody")
        self.assertIsNone(nobody["rank"])
        self.assertIsNone(nobody["accuracy"])
        self.assertEqual(len(storage.list_quiz_answers(self.db, "aru")), 4)

    def test_quiz_sessions_and_user_activity_log(self):
        register_user("aru", "safe-pass-123", "Ару", self.db, email="aru@example.com")
        storage.record_login(self.db, "aru", "Ару", "user")
        storage.add_analysis(self.db, "aru", "a.mp3", 10, 0, 10, "jazz", 0.9, None, [])
        storage.add_comparison(self.db, "aru", "a.mp3", "b.mp3", "jazz", "pop", 0.9, 0.8, 0.5)
        # үш жауап: екеуі бірден, үшіншісі 2 сағаттан кейін — квизден 2 рет өтті
        with closing(sqlite3.connect(self.db)) as conn, conn:
            for minutes, ok in [(-180, 1), (-175, 0), (-60, 1)]:
                conn.execute("INSERT INTO quiz_answers (username, display_name, kind, correct, created_at) "
                             f"VALUES ('aru', 'Ару', 'genre', ?, datetime('now', 'localtime', '{minutes} minutes'))",
                             (ok,))
        self.assertEqual(storage.quiz_sessions(self.db), {"aru": 2})
        user = storage.list_users(self.db)[0]
        self.assertEqual((user["quiz_sessions"], user["quiz_correct"], user["quiz_answered"]), (2, 2, 3))

        log = storage.user_activity(self.db, "aru")
        self.assertEqual(sorted(e["action"] for e in log),
                         ["analysis", "comparison", "login", "quiz", "quiz", "quiz", "signup"])
        self.assertEqual(log, sorted(log, key=lambda e: e["created_at"], reverse=True))
        self.assertEqual(storage.user_activity(self.db, "nobody"), [])

    def test_quiz_attempts_questions_and_admins(self):
        # aru: екі өту (арасында 2 сағат), boss — әкімші
        with closing(sqlite3.connect(self.db)) as conn, conn:
            for minutes, q, a in [(-180, "oboe", "clarinet"), (-178, "flute", "flute"), (-60, "oboe", "clarinet")]:
                conn.execute("INSERT INTO quiz_answers (username, display_name, kind, correct, question, answer, "
                             f"created_at) VALUES ('aru', 'Ару', 'instr', ?, ?, ?, "
                             f"datetime('now', 'localtime', '{minutes} minutes'))", (int(q == a), q, a))
        storage.touch(self.db, "boss", "Әкімші", "admin")
        storage.add_quiz_answer(self.db, "boss", "Әкімші", "genre", True, question="jazz", answer="jazz")
        with closing(sqlite3.connect(self.db)) as conn, conn:  # ескі түрдегі жауап: сұрағы жоқ, екінші өтуде
            conn.execute("INSERT INTO quiz_answers (username, display_name, kind, correct, created_at) "
                         "VALUES ('aru', 'Ару', 'genre', 0, datetime('now', 'localtime', '-59 minutes'))")

        attempts = storage.quiz_attempts(self.db)
        self.assertEqual([(a["username"], a["answered"], a["correct"]) for a in attempts],
                         [("boss", 1, 1), ("aru", 2, 0), ("aru", 2, 1)])
        self.assertTrue(attempts[0]["is_admin"])
        self.assertEqual(attempts[1]["kinds"], ["instr", "genre"])
        self.assertEqual([a["answered"] for a in storage.quiz_attempts(self.db, kind="instr")], [1, 2])

        hard = storage.hardest_questions([x for a in attempts for x in a["answers"]])
        self.assertEqual(hard, [{"kind": "instr", "question": "oboe", "answered": 2, "wrong": 2, "error_rate": 1.0,
                                 "confused_with": "clarinet"}])
        # әкімші рекордтар кестесіне кірмейді
        self.assertEqual([r["username"] for r in storage.leaderboard(self.db)], ["aru"])
        self.assertIsNone(storage.user_quiz_stats(self.db, "boss")["rank"])
        log = [e for e in storage.user_activity(self.db, "aru") if e["b"] == "oboe"]
        self.assertEqual((log[0]["b"], log[0]["d"]), ("oboe", "clarinet"))
        with self.assertRaises(ValueError):
            storage.quiz_attempts(self.db, period="year")

    def test_logins_presence_and_activity_by_period(self):
        register_user("aru", "safe-pass-123", "Ару", self.db, email="aru@example.com")
        storage.record_login(self.db, "aru", "Ару", "user")
        storage.record_login(self.db, "aru", "Ару", "user")
        storage.touch(self.db, "boss", "Әкімші", "admin")
        storage.add_analysis(self.db, "aru", "a.mp3", 10, 0, 10, "jazz", 0.9, None, [])
        # бір ескі жазба: 40 күн бұрын — «7 күн» мен «30 күнге» кірмеуі керек
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("INSERT INTO analyses (username, created_at, filename, duration, start_sec, end_sec) "
                         "VALUES ('aru', datetime('now', 'localtime', '-40 days'), 'old.mp3', 1, 0, 1)")

        self.assertEqual({p["username"] for p in storage.online_users(self.db)}, {"aru", "boss"})
        user = storage.list_users(self.db)[0]
        self.assertEqual(user["login_count"], 2)
        self.assertIsNotNone(user["last_login"])

        self.assertEqual(storage.period_totals(self.db, "today")["analyses"], 1)
        self.assertEqual(storage.period_totals(self.db, "30d")["analyses"], 1)
        self.assertEqual(storage.period_totals(self.db, "all")["analyses"], 2)
        self.assertEqual(storage.period_totals(self.db, "7d")["logins"], 2)
        self.assertEqual(storage.period_totals(self.db, "today")["users"], 1)

        buckets, series = storage.activity_series(self.db, "7d")
        self.assertEqual(len(buckets), 7)
        self.assertEqual(sum(series["logins"]), 2)
        buckets, series = storage.activity_series(self.db, "all")
        self.assertEqual(len(buckets), 41)  # ең ескі жазбадан бүгінге дейін
        self.assertEqual(sum(series["analyses"]), 2)
        hours, _ = storage.activity_series(self.db, "today")
        self.assertTrue(hours[0] == "00:00" and hours[-1].endswith(":00"))
        with self.assertRaises(ValueError):
            storage.period_totals(self.db, "1y")

        storage.delete_user(self.db, "aru")
        self.assertEqual(storage.period_totals(self.db, "all")["logins"], 0)
        self.assertEqual({p["username"] for p in storage.online_users(self.db)}, {"boss"})

    def test_melody_report_and_searches_are_saved_per_user(self):
        a = storage.add_analysis(self.db, "aru", "cover.mp3", 200, 0, 200, "pop", 0.8, None, [])
        storage.set_analysis_melody(self.db, a, "aru", {"song": "Ер махаббат", "z": 8.9, "semitones": -2,
                                                         "level": "match"})
        storage.set_analysis_report(self.db, a, "aru", b"%PDF-1.4 test")
        storage.set_analysis_report(self.db, a, "dana", b"stolen")          # бөтен пайдаланушы өзгерте алмайды
        row = storage.list_analyses(self.db, "aru")[0]
        self.assertEqual(row["melody"]["song"], "Ер махаббат")
        self.assertTrue(row["has_report"])
        self.assertNotIn("report", row)                                     # тізімде PDF-тің өзі жүктелмейді
        self.assertEqual(storage.get_analysis_report(self.db, a, "aru"), b"%PDF-1.4 test")
        self.assertIsNone(storage.get_analysis_report(self.db, a, "dana"))   # басқа адамның есебі берілмейді

        storage.add_search(self.db, "aru", "text", "мұңды домбыра", [{"name": "x", "score": 0.3}])
        storage.add_search(self.db, "dana", "mic", "микрофон", [])
        found = storage.list_searches(self.db, "aru")
        self.assertEqual([(r["mode"], r["query"], r["results"][0]["name"]) for r in found],
                         [("text", "мұңды домбыра", "x")])
        self.assertIn("search", {e["action"] for e in storage.user_activity(self.db, "aru")})
        storage.clear_analyses(self.db, "aru")
        self.assertEqual(storage.list_searches(self.db, "aru"), [])
        self.assertEqual(len(storage.list_searches(self.db, "dana")), 1)


if __name__ == "__main__":
    unittest.main()
