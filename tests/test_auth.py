import tempfile
import unittest
from pathlib import Path

from src.auth import (authenticate_admin, authenticate_user, change_password, init_db, register_user,
                      update_display_name)


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "users.sqlite3"
        init_db(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_registration_login_and_password_validation(self):
        register_user("music_user", "safe-pass-123", "Music User", self.db_path, "admin", email="m@example.com")

        self.assertEqual(authenticate_user("MUSIC_USER", "safe-pass-123", self.db_path)["role"], "user")
        self.assertIsNone(authenticate_user("music_user", "wrong-pass", self.db_path))
        self.assertIsNone(authenticate_user("unknown_user", "safe-pass-123", self.db_path))

        with self.assertRaises(ValueError):
            register_user("another_user", "short", "Another", self.db_path, email="a@example.com")
        with self.assertRaises(ValueError):
            register_user("admin", "safe-pass-123", "Admin", self.db_path, "ADMIN", email="b@example.com")

    def test_profile_name_and_password_can_be_changed(self):
        register_user("music_user", "safe-pass-123", "Music User", self.db_path, email="m@example.com")
        self.assertEqual(update_display_name("music_user", "  Ару Серікқызы ", self.db_path), "Ару Серікқызы")
        self.assertEqual(authenticate_user("music_user", "safe-pass-123", self.db_path)["display_name"], "Ару Серікқызы")
        with self.assertRaises(ValueError):
            update_display_name("music_user", "   ", self.db_path)

        with self.assertRaises(ValueError):
            change_password("music_user", "wrong-old-pass", "new-pass-456", self.db_path)
        with self.assertRaises(ValueError):
            change_password("music_user", "safe-pass-123", "short", self.db_path)
        change_password("music_user", "safe-pass-123", "new-pass-456", self.db_path)
        self.assertIsNone(authenticate_user("music_user", "safe-pass-123", self.db_path))
        self.assertIsNotNone(authenticate_user("music_user", "new-pass-456", self.db_path))

    def test_admin_credentials_are_separate_from_user_accounts(self):
        self.assertTrue(authenticate_admin("ADMIN", "secret", "admin", "secret"))
        self.assertFalse(authenticate_admin("admin", "wrong", "admin", "secret"))
        self.assertFalse(authenticate_admin("admin", "secret", "", ""))


if __name__ == "__main__":
    unittest.main()
