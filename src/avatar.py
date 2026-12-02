"""Профиль суреті: жүктелген суретті тексеру, шаршы етіп кесу, кішірейту; сурет жоқ болса — бас әріптер."""
from __future__ import annotations

import base64
import html
import io

from PIL import Image, ImageOps, UnidentifiedImageError

SIZE = 192                 # сақталатын суреттің өлшемі, px (экранда 44 px, ретина үшін қор)
MAX_PIXELS = 40_000_000    # тым үлкен («бомба») суреттерден қорғау
MAX_BYTES = 5 * 1024 * 1024


def prepare_avatar(raw: bytes) -> bytes:
    """Кез келген PNG/JPEG/WebP суретін 192×192 JPEG-ке айналдырады. Жарамсыз болса ValueError."""
    if len(raw) > MAX_BYTES:
        raise ValueError("Сурет 5 МБ-тан аспауы керек.")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            if probe.width * probe.height > MAX_PIXELS:
                raise ValueError("Сурет тым үлкен.")
            probe.verify()
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)  # телефон суреттері бұрылып қалмауы үшін
        img = ImageOps.fit(img.convert("RGB"), (SIZE, SIZE), method=Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Файл сурет ретінде оқылмады.") from exc
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88, optimize=True)
    return out.getvalue()


def initials_svg(name: str) -> str:
    initials = "".join(part[0] for part in name.split()[:2]).upper() or "?"
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="44" height="44" viewBox="0 0 44 44">'
            '<circle cx="22" cy="22" r="22" fill="#8C2F39"/>'
            '<text x="22" y="27.5" text-anchor="middle" font-family="PT Sans, Arial, sans-serif" font-size="16" '
            f'font-weight="700" fill="#FBF8F3">{html.escape(initials)}</text></svg>')


def avatar_img(name: str, photo: bytes | None, size: int = 44) -> str:
    """Дөңгелек профиль суретінің <img> тегі (сурет болмаса — бас әріптер)."""
    if photo:
        src = "data:image/jpeg;base64," + base64.b64encode(photo).decode()
    else:
        src = "data:image/svg+xml;base64," + base64.b64encode(initials_svg(name).encode()).decode()
    return (f'<img src="{src}" alt="" width="{size}" height="{size}" '
            f'style="width:{size}px;height:{size}px;border-radius:50%;object-fit:cover;display:block">')
