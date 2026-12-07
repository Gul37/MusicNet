"""Талдау тарихы мен квиз жауаптарын SQLite-та сақтау (пайдаланушылар кестесімен бір файлда)."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

QUIZ_KINDS = ("instr", "class", "genre")


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_storage(db_path: str | Path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(db_path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                filename TEXT NOT NULL,
                duration REAL NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                genre TEXT,
                genre_conf REAL,
                sound_class TEXT,
                instruments TEXT NOT NULL DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS analyses_user ON analyses(username);

            CREATE TABLE IF NOT EXISTS quiz_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                display_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                correct INTEGER NOT NULL,
                model_correct INTEGER,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                question TEXT,
                answer TEXT
            );
            CREATE INDEX IF NOT EXISTS quiz_user ON quiz_answers(username);

            CREATE TABLE IF NOT EXISTS comparisons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                file_a TEXT NOT NULL,
                file_b TEXT NOT NULL,
                genre_a TEXT,
                genre_b TEXT,
                conf_a REAL,
                conf_b REAL,
                similarity REAL
            );
            CREATE INDEX IF NOT EXISTS comparisons_user ON comparisons(username);

            CREATE TABLE IF NOT EXISTS avatars (
                username TEXT PRIMARY KEY,
                image BLOB NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );

            CREATE TABLE IF NOT EXISTS user_prefs (
                username TEXT PRIMARY KEY,
                prefs TEXT NOT NULL DEFAULT '{}'
            );

            -- әр кіру (уақыт бойынша белсенділік графигі үшін)
            CREATE TABLE IF NOT EXISTS logins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );
            CREATE INDEX IF NOT EXISTS logins_user ON logins(username);

            -- әр адамның соңғы кіруі мен соңғы белсенділігі («қазір сайтта» үшін)
            CREATE TABLE IF NOT EXISTS presence (
                username TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL,
                last_login TEXT,
                last_seen TEXT NOT NULL
            );
            """
        )
        # ескі дерекқорда бұл бағандар жоқ: қосып қоямыз (бұрынғы жауаптарда бос қалады)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(quiz_answers)")}
        for col in ("question", "answer"):
            if col not in cols:
                conn.execute(f"ALTER TABLE quiz_answers ADD COLUMN {col} TEXT")
        # плагиат (JSON: status, song, p, share) және ЖИ ықтималдығы — кейін қосылған бағандар
        cols = {r[1] for r in conn.execute("PRAGMA table_info(analyses)")}
        for col, typ in (("plagiarism", "TEXT"), ("ai_prob", "REAL"), ("melody", "TEXT"), ("report", "BLOB")):
            if col not in cols:
                conn.execute(f"ALTER TABLE analyses ADD COLUMN {col} {typ}")
        # іздеу тарихы: mode = text | name | audio | mic; results — үздік әндер (JSON: [{name, score}])
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS searches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                mode TEXT NOT NULL,
                query TEXT NOT NULL,
                results TEXT NOT NULL DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS searches_user ON searches(username);
            """
        )


# ───────── талдау тарихы ─────────
def add_analysis(db_path, username: str, filename: str, duration: float, start_sec: float, end_sec: float,
                 genre: str | None, genre_conf: float | None, sound_class: str | None,
                 instruments: list[str], plagiarism: dict | None = None, ai_prob: float | None = None) -> int:
    """plagiarism: {"status": "match" | "suspect" | "none" | "no_library", "song": ..., "p": ..., "share": ...}."""
    with closing(_connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO analyses (username, filename, duration, start_sec, end_sec, genre, genre_conf, "
            "sound_class, instruments, plagiarism, ai_prob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (username, filename, duration, start_sec, end_sec, genre, genre_conf, sound_class,
             json.dumps(instruments, ensure_ascii=False),
             None if plagiarism is None else json.dumps(plagiarism, ensure_ascii=False), ai_prob),
        )
        return int(cur.lastrowid)


def set_analysis_melody(db_path, analysis_id: int, username: str, melody: dict | None) -> None:
    """Әуен бойынша тексерістің нәтижесі: {"song", "z", "semitones", "level"} (сәйкес ән болмаса song=None)."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("UPDATE analyses SET melody = ? WHERE id = ? AND username = ?",
                     (None if melody is None else json.dumps(melody, ensure_ascii=False), analysis_id, username))


def set_analysis_report(db_path, analysis_id: int, username: str, pdf: bytes) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("UPDATE analyses SET report = ? WHERE id = ? AND username = ?",
                     (sqlite3.Binary(pdf), analysis_id, username))


def get_analysis_report(db_path, analysis_id: int, username: str) -> bytes | None:
    """PDF есеп — тек өз талдауының (басқа пайдаланушының id-ін беру арқылы алу мүмкін емес)."""
    with closing(_connect(db_path)) as conn:
        r = conn.execute("SELECT report FROM analyses WHERE id = ? AND username = ?", (analysis_id, username)).fetchone()
    return None if r is None or r[0] is None else bytes(r[0])


_ANALYSIS_COLS = ("id, username, created_at, filename, duration, start_sec, end_sec, genre, genre_conf, sound_class, "
                  "instruments, plagiarism, ai_prob, melody, report IS NOT NULL AS has_report")


def list_analyses(db_path, username: str | None = None, limit: int = 500) -> list[dict]:
    """username=None болса, барлық пайдаланушылардың талдаулары (админ үшін). PDF-тің өзі алынбайды (тек has_report)."""
    sql = f"SELECT {_ANALYSIS_COLS} FROM analyses"
    args: tuple = ()
    if username is not None:
        sql += " WHERE username = ?"
        args = (username,)
    sql += " ORDER BY id DESC LIMIT ?"
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, args + (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["instruments"] = json.loads(d["instruments"] or "[]")
        d["plagiarism"] = json.loads(d["plagiarism"]) if d.get("plagiarism") else None
        d["melody"] = json.loads(d["melody"]) if d.get("melody") else None
        d["has_report"] = bool(d.get("has_report"))
        d.setdefault("ai_prob", None)
        out.append(d)
    return out


def clear_analyses(db_path, username: str) -> int:
    """Пайдаланушының бүкіл тарихын (талдаулар мен салыстырулар) өшіреді."""
    with closing(_connect(db_path)) as conn, conn:
        n = conn.execute("DELETE FROM analyses WHERE username = ?", (username,)).rowcount
        n += conn.execute("DELETE FROM searches WHERE username = ?", (username,)).rowcount
        return n + conn.execute("DELETE FROM comparisons WHERE username = ?", (username,)).rowcount


# ───────── іздеу тарихы ─────────
def add_search(db_path, username: str, mode: str, query: str, results: list[dict]) -> int:
    with closing(_connect(db_path)) as conn, conn:
        cur = conn.execute("INSERT INTO searches (username, mode, query, results) VALUES (?, ?, ?, ?)",
                           (username, mode, query, json.dumps(results, ensure_ascii=False)))
        return int(cur.lastrowid)


def list_searches(db_path, username: str | None = None, limit: int = 500) -> list[dict]:
    sql, args = "SELECT * FROM searches", ()
    if username is not None:
        sql, args = sql + " WHERE username = ?", (username,)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + (limit,)).fetchall()
    return [dict(r, results=json.loads(r["results"] or "[]")) for r in rows]


# ───────── екі тректі салыстыру тарихы ─────────
def add_comparison(db_path, username: str, file_a: str, file_b: str, genre_a: str | None, genre_b: str | None,
                   conf_a: float | None, conf_b: float | None, similarity: float | None) -> int:
    with closing(_connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO comparisons (username, file_a, file_b, genre_a, genre_b, conf_a, conf_b, similarity) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (username, file_a, file_b, genre_a, genre_b, conf_a, conf_b, similarity),
        )
        return int(cur.lastrowid)


def list_comparisons(db_path, username: str | None = None, limit: int = 500) -> list[dict]:
    sql, args = "SELECT * FROM comparisons", ()
    if username is not None:
        sql, args = sql + " WHERE username = ?", (username,)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + (limit,)).fetchall()
    return [dict(r) for r in rows]


# ───────── квиз ─────────
def add_quiz_answer(db_path, username: str, display_name: str, kind: str, correct: bool,
                    model_correct: bool | None = None, *, question: str | None = None,
                    answer: str | None = None) -> None:
    """question — дұрыс жауап (аспап/класс/жанр кілті), answer — пайдаланушы таңдағаны.
    model_correct — ескі нұсқадан қалған баған (модельмен жарыс), жаңа жауаптарда бос қалады."""
    if kind not in QUIZ_KINDS:
        raise ValueError(f"Белгісіз квиз түрі: {kind}")
    with closing(_connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO quiz_answers (username, display_name, kind, correct, model_correct, question, answer) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (username, display_name, kind, int(correct), None if model_correct is None else int(model_correct),
             question, answer),
        )


def leaderboard(db_path, kind: str | None = None, limit: int | None = 20) -> list[dict]:
    """Рекордтар кестесі: орны дұрыс жауаптар санымен анықталады, тең болса — дәлдігі жоғарысы алда.

    Әкімшілердің жауаптары (тексеру үшін берілгендер) кестеге кірмейді.
    Әр жолда rank (орны) бар; limit=None болса, барлық қатысушы қайтарылады.
    """
    where = "WHERE username NOT IN (SELECT username FROM presence WHERE role = 'admin')"
    args: tuple = ()
    if kind:
        where, args = where + " AND kind = ?", (kind,)
    sql = f"""
        SELECT username,
               (SELECT display_name FROM quiz_answers q2 WHERE q2.username = q.username
                ORDER BY id DESC LIMIT 1) AS display_name,
               COUNT(*) AS answered,
               SUM(correct) AS correct
        FROM quiz_answers q {where}
        GROUP BY username
        ORDER BY correct DESC, CAST(correct AS REAL) / answered DESC, answered ASC
        LIMIT ?
    """
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, args + (-1 if limit is None else limit,)).fetchall()
    return [dict(r) | {"rank": i + 1, "accuracy": r["correct"] / r["answered"]} for i, r in enumerate(rows)]


def quiz_summary(db_path) -> list[dict]:
    """Әр квиз бөлімі бойынша: жауап саны, қатысушылар саны, орташа дәлдік."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT kind, COUNT(*) AS answered, COUNT(DISTINCT username) AS players, AVG(correct) AS accuracy "
            "FROM quiz_answers GROUP BY kind"
        ).fetchall()
    return [dict(r) for r in rows]


# Квизден «бір рет өту»: жауаптар арасында QUIZ_SESSION_GAP минуттан көп үзіліс болса, жаңа рет басталады.
QUIZ_SESSION_GAP = 30
_QUIZ_SESSIONS_SQL = f"""
    SELECT username, SUM(is_new) AS sessions FROM (
        SELECT username,
               CASE WHEN prev IS NULL OR (julianday(created_at) - julianday(prev)) * 1440 > {QUIZ_SESSION_GAP}
                    THEN 1 ELSE 0 END AS is_new
        FROM (SELECT username, created_at,
                     LAG(created_at) OVER (PARTITION BY username ORDER BY id) AS prev
              FROM quiz_answers))
    GROUP BY username
"""


def quiz_sessions(db_path) -> dict[str, int]:
    """Әр пайдаланушы квизден неше рет өтті (бір рет = үзіліссіз берілген жауаптар тобы)."""
    with closing(_connect(db_path)) as conn:
        return {u: n for u, n in conn.execute(_QUIZ_SESSIONS_SQL).fetchall()}


# ───────── профиль суреті ─────────
def set_avatar(db_path, username: str, image: bytes) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("INSERT INTO avatars (username, image) VALUES (?, ?) "
                     "ON CONFLICT(username) DO UPDATE SET image = excluded.image, "
                     "updated_at = datetime('now', 'localtime')", (username, image))


def get_avatar(db_path, username: str) -> bytes | None:
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT image FROM avatars WHERE username = ?", (username,)).fetchone()
    return bytes(row[0]) if row else None


def delete_avatar(db_path, username: str) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM avatars WHERE username = ?", (username,))


# ───────── талдаудың әдепкі параметрлері ─────────
DEFAULT_PREFS = {"mark_hits": True, "audio_source": "upload", "part_len": 30}
_PREF_CHOICES = {"mark_hits": (True, False), "audio_source": ("upload", "example"), "part_len": (15, 30, 60)}


def get_prefs(db_path, username: str) -> dict:
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT prefs FROM user_prefs WHERE username = ?", (username,)).fetchone()
    saved = json.loads(row[0]) if row else {}
    return {k: saved[k] if saved.get(k) in _PREF_CHOICES[k] else v for k, v in DEFAULT_PREFS.items()}


def set_prefs(db_path, username: str, prefs: dict) -> None:
    clean = {k: prefs[k] for k in DEFAULT_PREFS if k in prefs and prefs[k] in _PREF_CHOICES[k]}
    if len(clean) != len(prefs):
        raise ValueError(f"Белгісіз параметр: {sorted(set(prefs) - set(clean))}")
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("INSERT INTO user_prefs (username, prefs) VALUES (?, ?) "
                     "ON CONFLICT(username) DO UPDATE SET prefs = excluded.prefs", (username, json.dumps(clean)))


# ───────── жеке статистика және деректер ─────────
def get_user(db_path, username: str) -> dict | None:
    with closing(_connect(db_path)) as conn:
        # users.created_at UTC-пен жазылады (auth.py), қалған кестелер сияқты жергілікті уақытқа келтіреміз
        row = conn.execute("SELECT username, display_name, email, datetime(created_at, 'localtime') AS created_at "
                           "FROM users WHERE username = ?",
                           (username,)).fetchone()
    return dict(row) if row else None


def list_quiz_answers(db_path, username: str | None = None, limit: int = 100_000) -> list[dict]:
    """username=None болса, барлық пайдаланушылардың жауаптары (админ үшін)."""
    sql, args = "SELECT username, display_name, kind, question, answer, correct, created_at FROM quiz_answers", ()
    if username is not None:
        sql, args = sql + " WHERE username = ?", (username,)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + (limit,)).fetchall()
    return [dict(r) for r in rows]


def user_quiz_stats(db_path, username: str) -> dict:
    """Пайдаланушының квиз нәтижесі: жалпы және әр бөлім бойынша, рекордтар кестесіндегі орны."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute("SELECT kind, COUNT(*), SUM(correct) FROM quiz_answers WHERE username = ? "
                            "GROUP BY kind", (username,)).fetchall()
    per_kind = {k: {"answered": n, "correct": c or 0} for k, n, c in rows}
    answered = sum(v["answered"] for v in per_kind.values())
    correct = sum(v["correct"] for v in per_kind.values())
    board = leaderboard(db_path, limit=None)
    rank = next((r["rank"] for r in board if r["username"] == username), None)
    return {"answered": answered, "correct": correct, "accuracy": correct / answered if answered else None,
            "per_kind": per_kind, "rank": rank, "players": len(board),
            "sessions": quiz_sessions(db_path).get(username, 0)}


def user_activity(db_path, username: str, limit: int = 500) -> list[dict]:
    """Пайдаланушының барлық әрекеті уақыт бойынша (жаңасы басында).

    action: signup | login | analysis | comparison | search | quiz. Қосымша өрістер:
    analysis — a=файл, b=жанр, c=сенімділік; comparison — a=«A · B» файлдары, c=ұқсастық;
    search — a=сұраныс, b=тәсіл;
    quiz — a=бөлім, b=сұрақ, c=дұрыс (1/0), d=пайдаланушының жауабы.
    """
    sql = """
        SELECT * FROM (
            SELECT 'signup' AS action, datetime(created_at, 'localtime') AS created_at, NULL AS a, NULL AS b,
                   NULL AS c, NULL AS d FROM users WHERE username = :u
            UNION ALL SELECT 'login', created_at, NULL, NULL, NULL, NULL FROM logins WHERE username = :u
            UNION ALL SELECT 'analysis', created_at, filename, genre, genre_conf, NULL FROM analyses
                      WHERE username = :u
            UNION ALL SELECT 'comparison', created_at, file_a || ' · ' || file_b, NULL, similarity, NULL
                      FROM comparisons WHERE username = :u
            UNION ALL SELECT 'search', created_at, query, mode, NULL, NULL FROM searches WHERE username = :u
            UNION ALL SELECT 'quiz', created_at, kind, question, correct, answer FROM quiz_answers
                      WHERE username = :u)
        ORDER BY created_at DESC LIMIT :n
    """
    with closing(_connect(db_path)) as conn:
        return [dict(r) for r in conn.execute(sql, {"u": username, "n": limit}).fetchall()]


# ───────── админ ─────────
def list_users(db_path) -> list[dict]:
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT u.username, u.display_name, u.email, datetime(u.created_at, 'localtime') AS created_at,
                   (SELECT COUNT(*) FROM analyses a WHERE a.username = u.username) AS analyses,
                   (SELECT COUNT(*) FROM quiz_answers q WHERE q.username = u.username) AS quiz_answered,
                   (SELECT COALESCE(SUM(correct), 0) FROM quiz_answers q
                    WHERE q.username = u.username) AS quiz_correct,
                   (SELECT AVG(correct) FROM quiz_answers q WHERE q.username = u.username) AS quiz_acc,
                   COALESCE(s.sessions, 0) AS quiz_sessions,
                   (SELECT COUNT(*) FROM comparisons c WHERE c.username = u.username) AS comparisons,
                   (SELECT MAX(created_at) FROM analyses a WHERE a.username = u.username) AS last_analysis,
                   (SELECT COUNT(*) FROM logins l WHERE l.username = u.username) AS login_count,
                   p.last_login, p.last_seen
            FROM users u LEFT JOIN presence p ON p.username = u.username
                 LEFT JOIN (""" + _QUIZ_SESSIONS_SQL + """) s ON s.username = u.username
            ORDER BY COALESCE(p.last_seen, u.created_at) DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def delete_user(db_path, username: str) -> None:
    """Пайдаланушыны және оның барлық жазбаларын өшіреді."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM analyses WHERE username = ?", (username,))
        conn.execute("DELETE FROM quiz_answers WHERE username = ?", (username,))
        conn.execute("DELETE FROM comparisons WHERE username = ?", (username,))
        conn.execute("DELETE FROM searches WHERE username = ?", (username,))
        conn.execute("DELETE FROM avatars WHERE username = ?", (username,))
        conn.execute("DELETE FROM user_prefs WHERE username = ?", (username,))
        conn.execute("DELETE FROM logins WHERE username = ?", (username,))
        conn.execute("DELETE FROM presence WHERE username = ?", (username,))
        conn.execute("DELETE FROM reset_codes WHERE username = ?", (username,))
        conn.execute("DELETE FROM login_attempts WHERE key IN (?, ?)", ("user:" + username, "pw:" + username))
        conn.execute("DELETE FROM users WHERE username = ?", (username,))


def totals(db_path) -> dict:
    with closing(_connect(db_path)) as conn:
        one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        today = "date('now', 'localtime')"
        return {
            "users": one("SELECT COUNT(*) FROM users"),
            # users.created_at UTC-пен жазылады, қалғандары жергілікті уақытпен
            "users_today": one(f"SELECT COUNT(*) FROM users WHERE date(created_at, 'localtime') = {today}"),
            "analyses": one("SELECT COUNT(*) FROM analyses"),
            "analyses_today": one(f"SELECT COUNT(*) FROM analyses WHERE date(created_at) = {today}"),
            "comparisons": one("SELECT COUNT(*) FROM comparisons"),
            "comparisons_today": one(f"SELECT COUNT(*) FROM comparisons WHERE date(created_at) = {today}"),
            "quiz_answers": one("SELECT COUNT(*) FROM quiz_answers"),
            "quiz_answers_today": one(f"SELECT COUNT(*) FROM quiz_answers WHERE date(created_at) = {today}"),
        }


def genre_counts(db_path) -> dict[str, int]:
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT genre, COUNT(*) FROM analyses WHERE genre IS NOT NULL GROUP BY genre ORDER BY 2 DESC"
        ).fetchall()
    return {g: n for g, n in rows}


# ───────── кірулер, «қазір сайтта», кезеңдер бойынша белсенділік ─────────
ONLINE_MINUTES = 10
PERIODS = ("today", "7d", "30d", "all")
# Кезеңнің басы (жергілікті уақыт). «7 күн» — бүгінді қоса алғанда соңғы 7 күнтізбелік күн.
_SINCE = {"today": "date('now', 'localtime')", "7d": "date('now', 'localtime', '-6 days')",
          "30d": "date('now', 'localtime', '-29 days')"}
# кесте → уақыт бағаны (users.created_at UTC-пен жазылады, қалғандары жергілікті уақытпен)
_ACTIVITY = {"logins": "created_at", "analyses": "created_at", "comparisons": "created_at",
             "quiz_answers": "created_at", "users": "datetime(created_at, 'localtime')"}


def record_login(db_path, username: str, display_name: str, role: str) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("INSERT INTO logins (username) VALUES (?)", (username,))
        conn.execute(
            "INSERT INTO presence (username, display_name, role, last_login, last_seen) "
            "VALUES (?, ?, ?, datetime('now', 'localtime'), datetime('now', 'localtime')) "
            "ON CONFLICT(username) DO UPDATE SET display_name = excluded.display_name, role = excluded.role, "
            "last_login = excluded.last_login, last_seen = excluded.last_seen",
            (username, display_name, role))


def touch(db_path, username: str, display_name: str, role: str) -> None:
    """Адам сайтта бірдеңе істеген сайын «соңғы белсенділік» уақытын жаңартады."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO presence (username, display_name, role, last_seen) "
            "VALUES (?, ?, ?, datetime('now', 'localtime')) "
            "ON CONFLICT(username) DO UPDATE SET display_name = excluded.display_name, role = excluded.role, "
            "last_seen = excluded.last_seen", (username, display_name, role))


def online_users(db_path, minutes: int = ONLINE_MINUTES) -> list[dict]:
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT username, display_name, role, last_seen FROM presence "
            f"WHERE last_seen >= datetime('now', 'localtime', '-{int(minutes)} minutes') ORDER BY last_seen DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def period_totals(db_path, period: str) -> dict:
    """Таңдалған кезеңдегі жаңа жазбалар саны (period="all" — барлығы)."""
    if period not in PERIODS:
        raise ValueError(f"Белгісіз кезең: {period}")
    out = {}
    with closing(_connect(db_path)) as conn:
        for table, col in _ACTIVITY.items():
            where = f" WHERE {col} >= {_SINCE[period]}" if period in _SINCE else ""
            out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}{where}").fetchone()[0]
    return out


def activity_series(db_path, period: str) -> tuple[list[str], dict[str, list[int]]]:
    """Белсенділік уақыт бойынша: «бүгін» үшін сағат сайын, қалған кезеңдер үшін күн сайын.

    Қайтарады: (бөліктер тізімі, {кесте: әр бөліктегі сан}). Бос бөліктер нөлмен толтырылады.
    """
    if period not in PERIODS:
        raise ValueError(f"Белгісіз кезең: {period}")
    hourly = period == "today"
    fmt = "%H:00" if hourly else "%Y-%m-%d"
    with closing(_connect(db_path)) as conn:
        counts = {}
        for table, col in _ACTIVITY.items():
            where = f" WHERE {col} >= {_SINCE[period]}" if period in _SINCE else ""
            counts[table] = dict(conn.execute(f"SELECT strftime('{fmt}', {col}) AS b, COUNT(*) FROM {table}{where} "
                                              "GROUP BY b").fetchall())
        hour, today, since = conn.execute("SELECT strftime('%H', 'now', 'localtime'), date('now', 'localtime'), "
                                          f"{_SINCE.get(period, 'NULL')}").fetchone()
    if hourly:
        buckets = [f"{h:02d}:00" for h in range(int(hour) + 1)]
    else:
        seen = [b for c in counts.values() for b in c]
        start = date.fromisoformat(since or min(seen, default=today))  # «барлығы»: ең алғашқы жазбадан бастап
        end = date.fromisoformat(today)
        buckets = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    return buckets, {table: [counts[table].get(b, 0) for b in buckets] for table in _ACTIVITY}


# ───────── квиз: өтулер және ең қиын сұрақтар (әкімші үшін) ─────────
def quiz_attempts(db_path, period: str = "all", kind: str | None = None) -> list[dict]:
    """Квизден әр өту бір жазба: арасында QUIZ_SESSION_GAP минуттан көп үзіліс жоқ жауаптар бір өтуге жиналады.

    Әр өтуде: username, display_name, is_admin, started, ended, kinds, answered, correct, answers
    (сол өтудің жауаптары уақыт ретімен). Жаңа өтулер басында.
    """
    if period not in PERIODS:
        raise ValueError(f"Белгісіз кезең: {period}")
    conds, args = [], []
    if period in _SINCE:
        conds.append(f"created_at >= {_SINCE[period]}")
    if kind:
        conds.append("kind = ?")
        args.append(kind)
    where = (" WHERE " + " AND ".join(conds)) if conds else ""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute("SELECT username, display_name, kind, question, answer, correct, created_at "
                            f"FROM quiz_answers{where} ORDER BY username, id", args).fetchall()
        admins = {r[0] for r in conn.execute("SELECT username FROM presence WHERE role = 'admin'")}
    groups: list[list[dict]] = []
    last_time = None
    for r in map(dict, rows):
        when = datetime.fromisoformat(r["created_at"])
        same = (groups and groups[-1][0]["username"] == r["username"]
                and (when - last_time).total_seconds() <= QUIZ_SESSION_GAP * 60)
        if same:
            groups[-1].append(r)
        else:
            groups.append([r])
        last_time = when
    out = [{"username": g[0]["username"], "display_name": g[-1]["display_name"],
            "is_admin": g[0]["username"] in admins, "started": g[0]["created_at"], "ended": g[-1]["created_at"],
            "kinds": [k for k in QUIZ_KINDS if any(x["kind"] == k for x in g)],
            "answered": len(g), "correct": sum(x["correct"] for x in g), "answers": g} for g in groups]
    return sorted(out, key=lambda a: a["started"], reverse=True)


def hardest_questions(answers: list[dict], limit: int = 10) -> list[dict]:
    """Жауаптар ішінен ең жиі қате табылған сұрақтар және оларды немен жиі шатастыратыны.

    Сұрағы сақталмаған ескі жауаптар есептелмейді.
    """
    stats: dict[tuple, dict] = {}
    for a in answers:
        if not a.get("question"):
            continue
        s = stats.setdefault((a["kind"], a["question"]), {"answered": 0, "wrong": 0, "confused": Counter()})
        s["answered"] += 1
        if not a["correct"]:
            s["wrong"] += 1
            if a.get("answer"):
                s["confused"][a["answer"]] += 1
    rows = [{"kind": k, "question": q, "answered": s["answered"], "wrong": s["wrong"],
             "error_rate": s["wrong"] / s["answered"],
             "confused_with": s["confused"].most_common(1)[0][0] if s["confused"] else None}
            for (k, q), s in stats.items() if s["wrong"]]
    rows.sort(key=lambda r: (-r["error_rate"], -r["wrong"], r["question"]))
    return rows[:limit]
