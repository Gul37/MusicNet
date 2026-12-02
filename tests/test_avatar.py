import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src import storage
from src.auth import init_db
from src.avatar import SIZE, avatar_img, prepare_avatar


def _image_bytes(w: int, h: int, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 60)).save(buf, format=fmt)
    return buf.getvalue()


class AvatarTests(unittest.TestCase):
    def test_photo_is_cropped_to_square_jpeg(self):
        out = prepare_avatar(_image_bytes(640, 360))
        with Image.open(io.BytesIO(out)) as img:
            self.assertEqual(img.format, "JPEG")
            self.assertEqual(img.size, (SIZE, SIZE))

    def test_rejects_files_that_are_not_images(self):
        with self.assertRaises(ValueError):
            prepare_avatar(b"definitely not an image")
        with self.assertRaises(ValueError):
            prepare_avatar(b"0" * (6 * 1024 * 1024))

    def test_initials_are_used_without_photo_and_escaped(self):
        self.assertIn("image/svg+xml", avatar_img("Ару Серікқызы", None))
        self.assertIn("image/jpeg", avatar_img("Ару", prepare_avatar(_image_bytes(50, 50))))
        self.assertNotIn("<script", avatar_img("<script>", None))

    def test_avatar_storage_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "users.sqlite3"
            init_db(db)
            storage.init_storage(db)
            self.assertIsNone(storage.get_avatar(db, "aru"))
            storage.set_avatar(db, "aru", b"one")
            storage.set_avatar(db, "aru", b"two")
            self.assertEqual(storage.get_avatar(db, "aru"), b"two")
            storage.delete_avatar(db, "aru")
            self.assertIsNone(storage.get_avatar(db, "aru"))


if __name__ == "__main__":
    unittest.main()
