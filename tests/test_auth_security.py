import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

from src import auth
from src.auth import (TooManyAttempts, WrongSecret, admin_reset_password, change_password, get_email, init_db, login_admin, login_user,
                      register_user, request_reset_code, reset_password_with_code, set_email)
from src.mailer import send_mail, smtp_config


class AuthSecurityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = Path(self.temp_dir.name) / "users.sqlite3"
        init_db(self.db)
        register_user("aru", "safe-pass-123", "Ару", self.db, email="Aru@Example.com")

    def tearDown(self):
        self.temp_dir.cleanup()

    def _sql(self, sql, args=()):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute(sql, args)

    def test_email_is_normalised_validated_and_unique(self):
        self.assertEqual(get_email("aru", self.db), "aru@example.com")
        with self.assertRaises(ValueError):
            register_user("dana", "safe-pass-123", "Дана", self.db, email="ARU@example.com")
        with self.assertRaises(ValueError):
            set_email("aru", "not-an-email", self.db)
        with self.assertRaises(ValueError):  # email міндетті
            register_user("dana", "safe-pass-123", "Дана", self.db)
        register_user("dana", "safe-pass-123", "Дана", self.db, email="dana@example.com")
        self.assertEqual(get_email("dana", self.db), "dana@example.com")
        with self.assertRaises(ValueError):
            set_email("dana", "aru@example.com", self.db)
        with self.assertRaises(ValueError):  # бос жолмен email-ді өшіруге болмайды
            set_email("aru", "", self.db)

    def test_old_database_gets_email_column(self):
        old = Path(self.temp_dir.name) / "old.sqlite3"
        with closing(sqlite3.connect(old)) as conn, conn:
            conn.execute("CREATE TABLE users (username TEXT PRIMARY KEY, display_name TEXT NOT NULL, "
                         "salt BLOB NOT NULL, password_hash BLOB NOT NULL, created_at TEXT)")
        init_db(old)
        register_user("x_user", "safe-pass-123", "X", old, email="x@example.com")
        self.assertEqual(get_email("x_user", old), "x@example.com")

    def test_five_wrong_passwords_lock_the_account(self):
        for left in (4, 3, 2, 1):
            self.assertEqual(login_user("aru", "wrong-pass", self.db), (None, left))
        with self.assertRaises(TooManyAttempts) as ctx:
            login_user("aru", "wrong-pass", self.db)
        self.assertGreater(ctx.exception.seconds, 0)
        with self.assertRaises(TooManyAttempts):  # дұрыс құпиясөз де бұғат кезінде өтпейді
            login_user("aru", "safe-pass-123", self.db)
        self._sql("UPDATE login_attempts SET locked_until = 0")  # бұғат мерзімі өтті
        user, _ = login_user("ARU", "safe-pass-123", self.db)
        self.assertEqual(user["username"], "aru")

    def test_successful_login_resets_the_counter(self):
        login_user("aru", "wrong-pass", self.db)
        login_user("aru", "wrong-pass", self.db)
        login_user("aru", "safe-pass-123", self.db)
        self.assertEqual(login_user("aru", "wrong-pass", self.db), (None, 4))

    def test_unknown_usernames_are_limited_the_same_way(self):
        for _ in range(4):
            login_user("ghost", "x", self.db)
        with self.assertRaises(TooManyAttempts):
            login_user("ghost", "x", self.db)

    def test_admin_login_is_limited(self):
        self.assertEqual(login_admin("admin", "bad", "admin", "secret", self.db), (False, 4))
        self.assertEqual(login_admin("admin", "secret", "admin", "secret", self.db), (True, 5))
        for _ in range(4):
            login_admin("admin", "bad", "admin", "secret", self.db)
        with self.assertRaises(TooManyAttempts):
            login_admin("admin", "bad", "admin", "secret", self.db)

    def test_reset_code_flow(self):
        self.assertIsNone(request_reset_code("nobody", self.db))
        info = request_reset_code("ARU@example.com", self.db)
        self.assertEqual((info["username"], info["email"]), ("aru", "aru@example.com"))
        self.assertRegex(info["code"], r"^\d{6}$")
        with self.assertRaises(ValueError):  # минутына бір реттен жиі емес
            request_reset_code("aru", self.db)

        wrong = "000000" if info["code"] != "000000" else "111111"
        with self.assertRaises(ValueError):
            reset_password_with_code("aru", wrong, "new-pass-456", self.db)
        with self.assertRaises(ValueError):  # жаңа құпиясөз тым қысқа
            reset_password_with_code("aru", info["code"], "short", self.db)
        self.assertEqual(reset_password_with_code("aru", info["code"], "new-pass-456", self.db), "aru")
        self.assertIsNotNone(login_user("aru", "new-pass-456", self.db)[0])
        with self.assertRaises(ValueError):  # код бір рет қана жарамды
            reset_password_with_code("aru", info["code"], "other-pass-789", self.db)

    def test_reset_code_expires_and_has_attempt_limit(self):
        info = request_reset_code("aru", self.db)
        wrong = "000000" if info["code"] != "000000" else "111111"
        for i in range(auth.RESET_CODE_ATTEMPTS - 1):
            with self.assertRaises(WrongSecret) as ctx:
                reset_password_with_code("aru", wrong, "new-pass-456", self.db)
            self.assertEqual(ctx.exception.left, auth.RESET_CODE_ATTEMPTS - i - 1)
        with self.assertRaises(ValueError) as ctx:  # 5-ші қате: код жойылады
            reset_password_with_code("aru", wrong, "new-pass-456", self.db)
        self.assertNotIsInstance(ctx.exception, WrongSecret)
        with self.assertRaises(ValueError):  # 5 қатеден кейін дұрыс код та жарамсыз
            reset_password_with_code("aru", info["code"], "new-pass-456", self.db)

        self._sql("DELETE FROM reset_codes")
        info = request_reset_code("aru", self.db)
        self._sql("UPDATE reset_codes SET expires_at = 0")
        with self.assertRaises(ValueError):
            reset_password_with_code("aru", info["code"], "new-pass-456", self.db)

    def test_password_change_has_five_attempts(self):
        for left in (4, 3, 2, 1):
            with self.assertRaises(WrongSecret) as ctx:
                change_password("aru", "bad-pass-000", "new-pass-456", self.db)
            self.assertEqual(ctx.exception.left, left)
        with self.assertRaises(TooManyAttempts):
            change_password("aru", "bad-pass-000", "new-pass-456", self.db)
        with self.assertRaises(TooManyAttempts):  # бұғат кезінде дұрыс құпиясөз де өтпейді
            change_password("aru", "safe-pass-123", "new-pass-456", self.db)
        self.assertIsNotNone(login_user("aru", "safe-pass-123", self.db)[0])  # кіру бөлек есептеледі
        self._sql("DELETE FROM login_attempts")
        change_password("aru", "safe-pass-123", "new-pass-456", self.db)
        self.assertIsNotNone(login_user("aru", "new-pass-456", self.db)[0])

    def test_reset_code_is_not_stored_in_plain_text(self):
        info = request_reset_code("aru", self.db)
        with closing(sqlite3.connect(self.db)) as conn:
            stored = conn.execute("SELECT code_hash FROM reset_codes").fetchone()[0]
        self.assertNotIn(info["code"].encode(), stored)

    def test_admin_temporary_password_also_unlocks(self):
        for _ in range(4):
            login_user("aru", "wrong-pass", self.db)
        temp = admin_reset_password("aru", self.db)
        self.assertEqual(len(temp), 10)
        self.assertIsNotNone(login_user("aru", temp, self.db)[0])
        with self.assertRaises(ValueError):
            admin_reset_password("nobody", self.db)


class MailerTests(unittest.TestCase):
    def test_config_requires_host_user_and_password(self):
        self.assertIsNone(smtp_config({}))
        self.assertIsNone(smtp_config({"host": "smtp.example.com", "username": "a@example.com"}))
        cfg = smtp_config({"host": "smtp.example.com", "username": "a@example.com", "password": "x"})
        self.assertEqual((cfg["port"], cfg["sender"]), (587, "a@example.com"))

    def test_send_uses_starttls_and_login(self):
        cfg = smtp_config({"host": "smtp.example.com", "username": "a@example.com", "password": "x"})
        with patch("src.mailer.smtplib.SMTP") as smtp:
            server = MagicMock()
            smtp.return_value.__enter__.return_value = server
            send_mail(cfg, "b@example.com", "Тақырып", "Мәтін")
        server.starttls.assert_called_once()
        server.login.assert_called_once_with("a@example.com", "x")
        sent = server.send_message.call_args[0][0]
        self.assertEqual((sent["To"], sent["Subject"]), ("b@example.com", "Тақырып"))


if __name__ == "__main__":
    unittest.main()
