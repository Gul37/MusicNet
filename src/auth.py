"""SQLite-backed local accounts: password verification, email, sign-in limits and password reset."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import string
import time
from contextlib import closing
from pathlib import Path

PASSWORD_ITERATIONS = 600_000
USERNAME_PATTERN = re.compile(r"^[\w.-]{3,32}$", re.UNICODE)
EMAIL_PATTERN = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
DUMMY_SALT = b"musicnet-auth-dummy"

MAX_FAILURES = 5            # қатарынан қате кіру әрекеттері
LOCK_SECONDS = 5 * 60       # одан кейінгі бұғаттау ұзақтығы
RESET_CODE_TTL = 15 * 60    # қалпына келтіру кодының жарамдылық мерзімі
RESET_CODE_ATTEMPTS = 5     # кодты қате енгізуге болатын рет саны
RESET_RESEND_SECONDS = 60   # жаңа кодты қайта сұрауға дейінгі кідіріс


class TooManyAttempts(Exception):
    """Қате әрекет тым көп болды: кіру `seconds` секундқа бұғатталған."""

    def __init__(self, seconds: int):
        super().__init__(seconds)
        self.seconds = int(seconds)


class WrongSecret(ValueError):
    """Құпиясөз не код қате. `left` — бұғатталғанға (не код жарамсыз болғанға) дейін қалған әрекет саны."""

    def __init__(self, message: str, left: int):
        super().__init__(message)
        self.left = int(left)


def _connect(db_path: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(db_path, timeout=10)


def init_db(db_path: str | Path) -> None:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # email бағаны кейін қосылды: ескі дерекқорларда оны осылай толықтырамыз
        if "email" not in {row[1] for row in conn.execute("PRAGMA table_info(users)")}:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_email ON users(email) WHERE email IS NOT NULL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS login_attempts (
                key TEXT PRIMARY KEY,
                failures INTEGER NOT NULL DEFAULT 0,
                locked_until REAL NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS reset_codes (
                username TEXT PRIMARY KEY,
                code_hash BLOB NOT NULL,
                salt BLOB NOT NULL,
                expires_at REAL NOT NULL,
                sent_at REAL NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0
            );
            """
        )


# ───────── тексерулер ─────────
def _username(value: str) -> str:
    username = value.strip()
    if not USERNAME_PATTERN.fullmatch(username):
        raise ValueError("Логин 3–32 таңбадан тұрып, әріп, сан, нүкте, сызықша не астыңғы сызықты қолдануы керек.")
    return username.casefold()


def _email(value: str | None) -> str:
    """Кіші әріптерге келтірілген email. Бос не жарамсыз болса ValueError (email құпиясөзді қалпына келтіруге керек)."""
    email = (value or "").strip().casefold()
    if not email:
        raise ValueError("Email енгізіңіз.")
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        raise ValueError("Email дұрыс емес.")
    return email


def _check_password(password: str) -> None:
    if len(password) < 8 or len(password) > 128:
        raise ValueError("Құпиясөз 8–128 таңбадан тұруы керек.")


def _check_display_name(display_name: str) -> str:
    name = display_name.strip()
    if not name or len(name) > 80:
        raise ValueError("Аты-жөніңізді енгізіңіз (ең көбі 80 таңба).")
    return name


def _password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS)


def _set_password(conn: sqlite3.Connection, username: str, password: str) -> None:
    salt = secrets.token_bytes(16)
    conn.execute("UPDATE users SET salt = ?, password_hash = ? WHERE username = ?",
                 (salt, _password_hash(password, salt), username))


def _email_taken(conn: sqlite3.Connection, email: str | None, except_user: str = "") -> bool:
    return email is not None and conn.execute(
        "SELECT 1 FROM users WHERE email = ? AND username != ?", (email, except_user)).fetchone() is not None


# ───────── тіркелу және профиль ─────────
def register_user(username: str, password: str, display_name: str, db_path: str | Path,
                  reserved_username: str = "", email: str = "") -> None:
    normalized = _username(username)
    if reserved_username and normalized == reserved_username.strip().casefold():
        raise ValueError("Бұл логин админге сақталған.")
    _check_password(password)
    name = _check_display_name(display_name)
    mail = _email(email)

    salt = secrets.token_bytes(16)
    password_hash = _password_hash(password, salt)
    with closing(_connect(db_path)) as conn, conn:
        if _email_taken(conn, mail):
            raise ValueError("Бұл email басқа аккаунтқа тіркелген.")
        try:
            conn.execute(
                "INSERT INTO users (username, display_name, salt, password_hash, email) VALUES (?, ?, ?, ?, ?)",
                (normalized, name, salt, password_hash, mail),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Бұл логин тіркелген. Басқа логин таңдаңыз.") from exc


def authenticate_user(username: str, password: str, db_path: str | Path) -> dict | None:
    try:
        normalized = _username(username)
    except ValueError:
        normalized = ""

    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT username, display_name, salt, password_hash FROM users WHERE username = ?",
            (normalized,),
        ).fetchone()

    if row is None:
        _password_hash(password, DUMMY_SALT)
        return None
    expected = _password_hash(password, row[2])
    if not hmac.compare_digest(expected, row[3]):
        return None
    return {"username": row[0], "display_name": row[1], "role": "user"}


def update_display_name(username: str, display_name: str, db_path: str | Path) -> str:
    name = _check_display_name(display_name)
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("UPDATE users SET display_name = ? WHERE username = ?", (name, username))
    return name


def get_email(username: str, db_path: str | Path) -> str | None:
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT email FROM users WHERE username = ?", (username,)).fetchone()
    return row[0] if row else None


def set_email(username: str, email: str, db_path: str | Path) -> str:
    """Email-ді өзгертеді. Қайтарады: сақталған email."""
    mail = _email(email)
    with closing(_connect(db_path)) as conn, conn:
        if _email_taken(conn, mail, except_user=username):
            raise ValueError("Бұл email басқа аккаунтқа тіркелген.")
        conn.execute("UPDATE users SET email = ? WHERE username = ?", (mail, username))
    return mail


def change_password(username: str, old_password: str, new_password: str, db_path: str | Path) -> None:
    """Баптаулардан құпиясөзді өзгерту. Қазіргі құпиясөзді терудің де 5 әрекеті бар, кейін 5 минут бұғат."""
    key = "pw:" + username.strip().casefold()
    if seconds := lock_remaining(key, db_path):
        raise TooManyAttempts(seconds)
    if authenticate_user(username, old_password, db_path) is None:
        left, seconds = register_failure(key, db_path)
        if seconds:
            raise TooManyAttempts(seconds)
        raise WrongSecret("Қазіргі құпиясөз дұрыс емес.", left)
    clear_failures(key, db_path)
    _check_password(new_password)
    with closing(_connect(db_path)) as conn, conn:
        _set_password(conn, username, new_password)


def authenticate_admin(username: str, password: str, admin_username: str, admin_password: str) -> bool:
    if not admin_username or not admin_password:
        return False
    # Байттарға айналдырып салыстырамыз: compare_digest кириллица т.б. ASCII емес жолдарды қабылдамайды.
    same_user = hmac.compare_digest(username.strip().casefold().encode("utf-8"),
                                    admin_username.strip().casefold().encode("utf-8"))
    same_pass = hmac.compare_digest(password.encode("utf-8"), admin_password.encode("utf-8"))
    return same_user and same_pass


# ───────── қате кіру әрекеттерін шектеу ─────────
def lock_remaining(key: str, db_path: str | Path) -> int:
    """Бұғаттау аяқталғанға дейін қалған секунд (бұғатталмаса 0)."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT locked_until FROM login_attempts WHERE key = ?", (key,)).fetchone()
    return max(0, int(row[0] - time.time()) + 1) if row and row[0] > time.time() else 0


def register_failure(key: str, db_path: str | Path) -> tuple[int, int]:
    """Қате әрекетті тіркейді. Қайтарады: (қалған әрекет саны, бұғаттау секундтары)."""
    now = time.time()
    with closing(_connect(db_path)) as conn, conn:
        row = conn.execute("SELECT failures, locked_until FROM login_attempts WHERE key = ?", (key,)).fetchone()
        failures = (row[0] if row and row[1] <= now else 0) + 1
        if row and row[1] > now:
            return 0, int(row[1] - now) + 1
        if failures >= MAX_FAILURES:
            conn.execute("INSERT INTO login_attempts (key, failures, locked_until) VALUES (?, 0, ?) "
                         "ON CONFLICT(key) DO UPDATE SET failures = 0, locked_until = excluded.locked_until",
                         (key, now + LOCK_SECONDS))
            return 0, LOCK_SECONDS
        conn.execute("INSERT INTO login_attempts (key, failures, locked_until) VALUES (?, ?, 0) "
                     "ON CONFLICT(key) DO UPDATE SET failures = excluded.failures, locked_until = 0",
                     (key, failures))
        return MAX_FAILURES - failures, 0


def clear_failures(key: str, db_path: str | Path) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM login_attempts WHERE key = ?", (key,))


def user_key(username: str) -> str:
    return "user:" + username.strip().casefold()


def login_user(username: str, password: str, db_path: str | Path) -> tuple[dict | None, int]:
    """Кіру + әрекеттерді шектеу. Қайтарады: (пайдаланушы немесе None, қалған әрекет саны).

    Бұғатталған болса TooManyAttempts көтереді. Бұғаттау логин бойынша есептеледі, сондықтан тіркелмеген
    логин де тіркелген логин сияқты бұғатталады — сырттан қарағанда айырмашылық жоқ.
    """
    key = user_key(username)
    if seconds := lock_remaining(key, db_path):
        raise TooManyAttempts(seconds)
    user = authenticate_user(username, password, db_path)
    if user:
        clear_failures(key, db_path)
        return user, MAX_FAILURES
    left, seconds = register_failure(key, db_path)
    if seconds:
        raise TooManyAttempts(seconds)
    return None, left


def login_admin(username: str, password: str, admin_username: str, admin_password: str,
                db_path: str | Path) -> tuple[bool, int]:
    """Әкімші кіруі, дәл осындай шектеумен. Қайтарады: (сәтті ме, қалған әрекет саны)."""
    key = "admin"
    if seconds := lock_remaining(key, db_path):
        raise TooManyAttempts(seconds)
    if authenticate_admin(username, password, admin_username, admin_password):
        clear_failures(key, db_path)
        return True, MAX_FAILURES
    left, seconds = register_failure(key, db_path)
    if seconds:
        raise TooManyAttempts(seconds)
    return False, left


# ───────── құпиясөзді қалпына келтіру ─────────
def _find_user(identifier: str, conn: sqlite3.Connection):
    ident = identifier.strip().casefold()
    return conn.execute("SELECT username, display_name, email FROM users WHERE username = ? OR email = ?",
                        (ident, ident)).fetchone() if ident else None


def _code_hash(code: str, salt: bytes) -> bytes:
    return hmac.new(salt, code.strip().encode(), hashlib.sha256).digest()


def request_reset_code(identifier: str, db_path: str | Path) -> dict | None:
    """Логин немесе email бойынша 6 таңбалы код жасайды. Email-і бар аккаунт табылмаса None.

    Кодтың өзі сақталмайды, тек оның HMAC хэші. Қайтарады: {"username", "display_name", "email", "code"}.
    """
    now = time.time()
    with closing(_connect(db_path)) as conn, conn:
        row = _find_user(identifier, conn)
        if row is None or not row[2]:
            return None
        prev = conn.execute("SELECT sent_at FROM reset_codes WHERE username = ?", (row[0],)).fetchone()
        if prev and now - prev[0] < RESET_RESEND_SECONDS:
            raise ValueError("Код жаңа ғана жіберілді. Бір минуттан кейін қайталаңыз.")
        code, salt = f"{secrets.randbelow(10**6):06d}", secrets.token_bytes(16)
        conn.execute("INSERT INTO reset_codes (username, code_hash, salt, expires_at, sent_at, attempts) "
                     "VALUES (?, ?, ?, ?, ?, 0) ON CONFLICT(username) DO UPDATE SET code_hash = excluded.code_hash, "
                     "salt = excluded.salt, expires_at = excluded.expires_at, sent_at = excluded.sent_at, attempts = 0",
                     (row[0], _code_hash(code, salt), salt, now + RESET_CODE_TTL, now))
    return {"username": row[0], "display_name": row[1], "email": row[2], "code": code}


def cancel_reset_code(username: str, db_path: str | Path) -> None:
    """Хат жіберілмей қалса кодты өшіреді (пайдаланушы бірден қайта сұрай алуы үшін)."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM reset_codes WHERE username = ?", (username,))


def reset_password_with_code(identifier: str, code: str, new_password: str, db_path: str | Path) -> str:
    """Код дұрыс болса жаңа құпиясөз қояды. Қайтарады: логин."""
    invalid = "Код жарамсыз немесе мерзімі өтіп кеткен. Жаңа код сұраңыз."
    with closing(_connect(db_path)) as conn, conn:
        row = _find_user(identifier, conn)
        rec = conn.execute("SELECT code_hash, salt, expires_at, attempts FROM reset_codes WHERE username = ?",
                           (row[0],)).fetchone() if row else None
        if rec is None or rec[2] < time.time() or rec[3] >= RESET_CODE_ATTEMPTS:
            if row:
                conn.execute("DELETE FROM reset_codes WHERE username = ?", (row[0],))
                conn.commit()  # қате көтерілгенде `with conn` өзгерісті кері қайтармауы үшін
            raise ValueError(invalid)
        if not hmac.compare_digest(_code_hash(code, rec[1]), rec[0]):
            left = RESET_CODE_ATTEMPTS - rec[3] - 1
            if left <= 0:  # 5 қате әрекет: код жойылады, жаңасын сұрау керек
                conn.execute("DELETE FROM reset_codes WHERE username = ?", (row[0],))
                conn.commit()
                raise ValueError(invalid)
            conn.execute("UPDATE reset_codes SET attempts = attempts + 1 WHERE username = ?", (row[0],))
            conn.commit()
            raise WrongSecret("Код дұрыс емес.", left)
        _check_password(new_password)
        _set_password(conn, row[0], new_password)
        conn.execute("DELETE FROM reset_codes WHERE username = ?", (row[0],))
        conn.execute("DELETE FROM login_attempts WHERE key = ?", (user_key(row[0]),))
        return row[0]


def admin_reset_password(username: str, db_path: str | Path) -> str:
    """Әкімші пайдаланушыға уақытша құпиясөз жасайды (пайдаланушы кейін оны баптаулардан ауыстырады)."""
    alphabet = string.ascii_letters + string.digits
    temp = "".join(secrets.choice(alphabet) for _ in range(10))
    with closing(_connect(db_path)) as conn, conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone() is None:
            raise ValueError("Пайдаланушы табылмады.")
        _set_password(conn, username, temp)
        conn.execute("DELETE FROM reset_codes WHERE username = ?", (username,))
        conn.execute("DELETE FROM login_attempts WHERE key = ?", (user_key(username),))
    return temp
