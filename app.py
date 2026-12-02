"""MusicNet — музыкалық аудио-спектрограммаларды жіктеу және интерактивті оқыту жүйесі.

Іске қосу:  streamlit run app.py
"""
from __future__ import annotations

import csv
import io
import json
import random
import zipfile
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import altair as alt
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src import matching, storage
from src.auth import (EMAIL_PATTERN, TooManyAttempts, WrongSecret, admin_reset_password, authenticate_user, cancel_reset_code,
                      change_password, get_email, init_db, login_admin, login_user, register_user, request_reset_code, reset_password_with_code,
                      set_email, update_display_name)
from src.mailer import send_mail, smtp_config
from src.classes_info import QUIZ_INSTRUMENTS
from src.avatar import avatar_img, prepare_avatar
from src.drums import drum_hits
from src.features import SR, CLIP_LEN, SpecConfig, fix_length, load_audio, load_uploaded_audio, log_mel, stft_db
from src.i18n import (LANGS, cgroup_info, cinfo, cname, error_text, igroup, ilevel, iname, lang, quiz_instr, t,
                      use_lang)
from src.inference import Classifier, model_exists
from src.instruments import INSTRUMENTS
from src.plots import (GOLD_CMAP, fig_ai_timeline, fig_cam_profile, fig_compare_probs, fig_confusion, fig_curves,
                       fig_instr_timeline, fig_instruments, fig_probs, fig_reliability, fig_robustness, fig_runs_curves,
                       fig_spec, fig_timeline, fig_wave, plt)
from src.report import analysis_pdf, fmt_p, originality_text, segments_csv
from src.synth import CLASSES as DEMO_CLASSES, make_demo_dataset, synth_clip
from src.train import train_iter

ROOT = Path(__file__).parent
DATA_ROOT = ROOT / "data"
MODEL_GENRE = ROOT / "models"            # жанр моделі (GTZAN, 10 жанр)
MODEL_CLASS = ROOT / "models_classes"    # дыбыс класы моделі (pluck, bass, drums, pad, lead)
MODEL_AI = ROOT / "models_ai"            # ЖИ детекторы (data/ai_detect: ai / real)
MODEL_MELODY = ROOT / "models_melody"    # әуен ұқсастығының CNN-і (гибрид іздеу: CNN іріктейді, Qmax растайды)
RUNS_DIR = ROOT / "models_runs"          # әр оқытудың meta.json көшірмесі (нұсқаларды салыстыру үшін)
MODEL_VERIFIER = ROOT / "models_verifier"  # плагиатты нейрондық тексеру (VerifierNet) + калибрлеу
RESULTS_DIR = ROOT / "results"           # ablation кестесі мен графиктері (python -m src.ablation)
ASSETS = ROOT / "assets"
QUIZ_INSTR = ASSETS / "quiz" / "instrument"
QUIZ_GENRE = ASSETS / "quiz" / "genre"
EXAMPLE = ASSETS / "example.ogg"
MAX_MIN = 10  # талданатын ең ұзақ уақыт, минут
MAX_UPLOAD_MB = 500
USER_DB = DATA_ROOT / "users.sqlite3"
AUDIO_TYPES = ["wav", "mp3", "flac", "ogg", "m4a", "au"]

st.set_page_config(page_title="MusicNet", page_icon=":material/graphic_eq:", layout="wide")
THEME_CSS = ASSETS / "theme.css"  # config.toml тақырыбын толықтыратын стильдер (карталар, hero, мәзір)
if not THEME_CSS.exists():
    raise FileNotFoundError(f"Стиль файлы табылмады: {THEME_CSS}")
st.html(THEME_CSS)


# ═════════════════════════ тіл және кіру ═════════════════════════
LANG_SHORT = {"kk": "ҚАЗ", "ru": "РУС", "en": "ENG"}


def _sync_lang(widget_key: str) -> None:
    st.session_state["lang"] = st.session_state[widget_key]


def language_picker(widget_key: str, container=st, width="stretch", label_visibility="visible") -> None:
    """Тіл таңдағыш. Таңдалған тіл виджеттің өз кілтінде емес, бөлек "lang" кілтінде сақталады:
    виджет көрінбейтін беттерде Streamlit оның күйін өшіреді, ал тіл барлық бетте сақталуы керек."""
    st.session_state.setdefault("lang", "kk")
    container.segmented_control(t("Тіл", "Язык", "Language"), list(LANGS), format_func=LANG_SHORT.get,
                                default=lang(), key=widget_key, required=True, on_change=_sync_lang,
                                args=(widget_key,), width=width, label_visibility=label_visibility)


def _admin_config() -> tuple[str, str, str]:
    """Әкімшінің логині, құпиясөзі және аты-жөні (міндетті емес `name` жолы) secrets.toml-дан."""
    try:
        config = st.secrets.get("admin", {})
    except StreamlitSecretNotFoundError:
        return "", "", ""
    username = str(config.get("username", "")).strip()
    return username, str(config.get("password", "")), str(config.get("name", "")).strip() or username


def _smtp() -> dict | None:
    """Пошта баптаулары ([smtp] бөлімі). Бапталмаса email арқылы қалпына келтіру өшірулі тұрады."""
    try:
        return smtp_config(st.secrets.get("smtp", {}))
    except StreamlitSecretNotFoundError:
        return None


def lock_message(seconds: int, action: str = "login") -> str:
    minutes = max(1, -(-seconds // 60))
    if action == "password":
        return t(f"Қате әрекет тым көп болды. Қауіпсіздік үшін құпиясөзді өзгерту {minutes} минутқа тоқтатылды.",
                 f"Слишком много неудачных попыток. В целях безопасности смена пароля приостановлена на {minutes} мин.",
                 f"Too many failed attempts. For security, password change is paused for {minutes} min.")
    return t(f"Қате әрекет тым көп болды. Қауіпсіздік үшін кіру {minutes} минутқа тоқтатылды.",
             f"Слишком много неудачных попыток. В целях безопасности вход приостановлен на {minutes} мин.",
             f"Too many failed attempts. For security, sign-in is paused for {minutes} min.")


def attempts_left(left: int) -> str:
    return t(f"Қалған әрекет: {left}.", f"Осталось попыток: {left}.", f"Attempts left: {left}.")


def wrong_login_message(left: int, admin: bool = False, typed: str = "") -> str:
    base = (t("Әкімші логині немесе құпиясөзі дұрыс емес.", "Неверный логин или пароль администратора.",
              "Wrong admin username or password.") if admin else
            t("Логин немесе құпиясөз дұрыс емес.", "Неверный логин или пароль.", "Wrong username or password."))
    msg = base + " " + attempts_left(left)
    if any("а" <= ch.lower() <= "я" or ch.lower() in "ёәғқңөұүһі" for ch in typed):
        msg += " " + t("Пернетақта тілін тексеріңіз: мәтін кириллицамен терілген.",
                       "Проверьте раскладку клавиатуры: текст набран кириллицей.",
                       "Check your keyboard layout: the text was typed in Cyrillic.")
    return msg


def _reset_mail(info: dict) -> tuple[str, str]:
    """Қалпына келтіру хатының тақырыбы мен мәтіні (логин де жазылады — оны да ұмытқан болуы мүмкін)."""
    name, login, code = info["display_name"], info["username"], info["code"]
    subject = t("MusicNet: аккаунтқа кіруді қалпына келтіру", "MusicNet: восстановление доступа к аккаунту",
                "MusicNet: account recovery")
    body = t(f"Сәлеметсіз бе, {name}!\n\nMusicNet сайтында аккаунтқа кіруді қалпына келтіру сұралды.\n\n"
             f"Логиніңіз: {login}\nРастау коды: {code}\n\nКод 15 минут жарамды. Егер бұл сұранысты сіз "
             "жібермесеңіз, бұл хатты елемеңіз — аккаунтыңыз қауіпсіз.",
             f"Здравствуйте, {name}!\n\nНа сайте MusicNet запрошено восстановление доступа к аккаунту.\n\n"
             f"Ваш логин: {login}\nКод подтверждения: {code}\n\nКод действует 15 минут. Если вы не отправляли "
             "этот запрос, просто проигнорируйте письмо — ваш аккаунт в безопасности.",
             f"Hello, {name}!\n\nAccount recovery was requested on MusicNet.\n\n"
             f"Your username: {login}\nConfirmation code: {code}\n\nThe code is valid for 15 minutes. If you did "
             "not request this, simply ignore this email — your account is safe.")
    return subject, body


def _send_reset_code(email: str) -> bool:
    """Email-ге код жібереді. Сәтті болса (немесе мұндай email жоқ болса) True — аккаунттың бар-жоғы білінбейді."""
    smtp = _smtp()
    try:
        if smtp is None:
            raise RuntimeError("SMTP is not configured")
        info = request_reset_code(email, USER_DB)
        if info:
            try:
                send_mail(smtp, info["email"], *_reset_mail(info))
            except Exception:
                cancel_reset_code(info["username"], USER_DB)
                raise
    except ValueError as exc:
        st.error(error_text(exc))
        return False
    except Exception:  # пошта бапталмаған не SMTP қатесі (желі, құпиясөз т.б.)
        st.error(t("Хатты жіберу мүмкін болмады. Кейінірек қайталаңыз.",
                   "Не удалось отправить письмо. Попробуйте позже.",
                   "Could not send the email. Please try again later."))
        return False
    return True


def _close_recovery() -> None:
    st.session_state.pop("recover", None)
    st.session_state.pop("recover_email", None)


def recovery_panel() -> None:
    """«Құпиясөзіңізді немесе логиніңізді ұмыттыңыз ба?»: email → 6 таңбалы код (+ логин) → жаңа құпиясөз."""
    st.markdown("**" + t("Аккаунтқа кіруді қалпына келтіру", "Восстановление доступа", "Account recovery") + "**")
    email = st.session_state.get("recover_email")
    if not email:
        st.caption(t("Тіркелу кезінде көрсеткен email-ді енгізіңіз. Оған растау коды мен логиніңіз жіберіледі.",
                     "Введите email, указанный при регистрации. На него придут код подтверждения и ваш логин.",
                     "Enter the email you used to sign up. We will send a confirmation code and your username."))
        with st.form("reset_request", border=False):
            value = st.text_input(t("Email", "Email", "Email"), placeholder="name@example.com")
            send = st.form_submit_button(t("Код жіберу", "Отправить код", "Send code"), type="primary", width="stretch")
        if send:
            value = value.strip()
            if not EMAIL_PATTERN.fullmatch(value):
                st.error(error_text(ValueError("Email дұрыс емес.")))
            elif _send_reset_code(value):
                st.session_state["recover_email"] = value
                st.rerun()
    else:
        # Аккаунттың бар-жоғын білдірмеу үшін хабар әрқашан бірдей.
        st.info(t(f"Егер {email} мекенжайы тіркелген болса, оған 6 таңбалы код пен логиніңіз жіберілді. "
                  "Код 15 минут жарамды. Хат көрінбесе, «Спам» бумасын тексеріңіз.",
                  f"Если адрес {email} зарегистрирован, на него отправлены 6-значный код и ваш логин. "
                  "Код действует 15 минут. Если письма нет, проверьте папку «Спам».",
                  f"If {email} is registered, a 6-digit code and your username have been sent to it. "
                  "The code is valid for 15 minutes. If you don't see it, check your Spam folder."))
        with st.form("reset_confirm", border=False):
            code = st.text_input(t("Код", "Код", "Code"), max_chars=6)
            new = st.text_input(t("Жаңа құпиясөз (кемінде 8 таңба)", "Новый пароль (минимум 8 символов)",
                                  "New password (at least 8 characters)"), type="password")
            again = st.text_input(t("Жаңа құпиясөзді қайталаңыз", "Повторите новый пароль", "Repeat the new password"),
                                  type="password")
            confirm = st.form_submit_button(t("Құпиясөзді өзгерту", "Сменить пароль", "Change password"),
                                            type="primary", width="stretch")
        if confirm:
            if new != again:
                st.error(t("Құпиясөздер сәйкес емес.", "Пароли не совпадают.", "Passwords do not match."))
            else:
                try:
                    login = reset_password_with_code(email, code, new, USER_DB)
                except WrongSecret as exc:
                    st.error(error_text(exc) + " " + attempts_left(exc.left))
                except ValueError as exc:
                    st.error(error_text(exc))
                else:
                    _close_recovery()
                    st.session_state["login_username"] = login
                    st.session_state["login_flash"] = t(
                        f"Құпиясөз өзгертілді. Логиніңіз: {login}. Енді жаңа құпиясөзбен кіріңіз.",
                        f"Пароль изменён. Ваш логин: {login}. Теперь войдите с новым паролем.",
                        f"Password changed. Your username: {login}. Sign in with your new password.")
                    st.rerun()
        c1, c2 = st.columns(2)
        if c1.button(t("Кодты қайта жіберу", "Отправить код снова", "Resend code"), type="tertiary",
                     key="recover_resend") and _send_reset_code(email):
            st.toast(t("Код қайта жіберілді.", "Код отправлен повторно.", "The code has been sent again."))
        if c2.button(t("Басқа email енгізу", "Ввести другой email", "Use another email"), type="tertiary",
                     key="recover_other"):
            st.session_state.pop("recover_email", None)
            st.rerun()
    if st.button("← " + t("Кіру бетіне оралу", "Вернуться ко входу", "Back to sign in"), type="tertiary",
                 key="recover_back"):
        _close_recovery()
        st.rerun()


def login_form() -> None:
    with st.form("user_login", border=False):
        username = st.text_input(t("Логин", "Логин", "Username"), key="login_username")
        password = st.text_input(t("Құпиясөз", "Пароль", "Password"), type="password", key="login_password")
        submitted = st.form_submit_button(t("Кіру", "Войти", "Sign in"), type="primary", width="stretch")
    if submitted:
        try:
            user, left_attempts = login_user(username, password, USER_DB)
        except TooManyAttempts as exc:
            st.error(lock_message(exc.seconds))
        else:
            if user:
                st.session_state["auth_user"] = user
                storage.record_login(USER_DB, user["username"], user["display_name"], user["role"])
                st.rerun()
            st.error(wrong_login_message(left_attempts, typed=username + password))
    if st.button(t("Құпиясөзіңізді немесе логиніңізді ұмыттыңыз ба?", "Забыли пароль или логин?",
                   "Forgot your password or username?"), type="tertiary", key="recover_open"):
        st.session_state["recover"] = True
        st.rerun()


def auth_gate() -> dict:
    init_db(USER_DB)
    storage.init_storage(USER_DB)
    user = st.session_state.get("auth_user")
    if user:
        return user

    # Кіру бетінде бүйірлік мәзір бос болмауы үшін тіл ауыстырғыш негізгі аймақтың оң жақ жоғарғы бұрышында.
    with st.container(horizontal=True, horizontal_alignment="right"):
        language_picker("_lang_login", width="content", label_visibility="collapsed")
    admin_username, admin_password, admin_name = _admin_config()
    intro, left = st.columns([5, 6], gap="large")
    with intro.container(key="hero", height="stretch"):
        eyebrow("Терең оқыту · спектрограмма · музыка", "Глубокое обучение · спектрограмма · музыка",
                "Deep learning · spectrogram · music")
        st.title("MusicNet")
        st.markdown(t("Музыкалық аудио-спектрограммаларды жіктеу және интерактивті оқыту жүйесі.",
                      "Система классификации музыкальных аудио-спектрограмм и интерактивного обучения.",
                      "A system for classifying music audio spectrograms and learning interactively."))
        st.divider()
        features = [(":material/graphic_eq:", t("Жанрды анықтау", "Определение жанра", "Genre recognition"),
                     t("10 жанр, 3 секундтық бөліктер бойынша", "10 жанров, по фрагментам в 3 секунды",
                       "10 genres, in 3-second pieces")),
                    (":material/piano:", t("Аспаптарды табу", "Поиск инструментов", "Instrument detection"),
                     t(f"{len(INSTRUMENTS)} аспап, уақыт бойынша", f"{len(INSTRUMENTS)} инструментов, во времени",
                       f"{len(INSTRUMENTS)} instruments, over time")),
                    (":material/quiz:", t("Квиз", "Квиз", "Quiz"),
                     t("Құлақты жаттықтыру және рекордтар кестесі", "Тренировка слуха и таблица рекордов",
                       "Ear training and a leaderboard")),
                    (":material/description:", t("Есеп", "Отчёт", "Report"),
                     t("PDF, CSV және PNG форматында", "В форматах PDF, CSV и PNG", "As PDF, CSV and PNG"))]
        for icon, title, desc in features:
            st.markdown(f"{icon} &nbsp; **{title}** — {desc}")
    with left.container(key="card_auth", height="stretch"):
        flash = st.session_state.pop("login_flash", None)
        if flash:
            st.success(flash)
        st.subheader(t("Жүйеге кіру", "Вход в систему", "Welcome"))
        st.caption(t("Жалғастыру үшін жүйеге кіріңіз немесе тіркеліңіз.",
                     "Чтобы продолжить, войдите или зарегистрируйтесь.",
                     "Sign in or create an account to continue."))
        user_tab, admin_tab, register_tab = st.tabs([t("Кіру", "Вход", "Sign in"),
                                                      t("Әкімші", "Администратор", "Admin"),
                                                      t("Тіркелу", "Регистрация", "Sign up")])

        with user_tab:
            if st.session_state.get("recover"):
                recovery_panel()
            else:
                login_form()

        with admin_tab:
            if not admin_username or not admin_password:
                st.info(t("Әкімші кіруі қазір қолжетімсіз.", "Вход администратора сейчас недоступен.",
                          "Administrator sign-in is currently unavailable."))
            with st.form("admin_login", border=False):
                username = st.text_input(t("Әкімші логині", "Логин администратора", "Admin username"),
                                         key="admin_username")
                password = st.text_input(t("Құпиясөз", "Пароль", "Password"), type="password", key="admin_password")
                submitted = st.form_submit_button(t("Әкімші ретінде кіру", "Войти как администратор",
                                                    "Sign in as admin"), type="primary", width="stretch",
                                                  disabled=not (admin_username and admin_password))
            if submitted:
                try:
                    ok, left_attempts = login_admin(username, password, admin_username, admin_password, USER_DB)
                except TooManyAttempts as exc:
                    st.error(lock_message(exc.seconds))
                else:
                    if ok:
                        st.session_state["auth_user"] = {"username": admin_username, "display_name": admin_name,
                                                         "role": "admin"}
                        storage.record_login(USER_DB, admin_username, admin_name, "admin")
                        st.rerun()
                    st.error(wrong_login_message(left_attempts, admin=True, typed=username + password))

        with register_tab:
            with st.form("user_register", border=False):
                display_name = st.text_input(t("Аты-жөніңіз", "Имя и фамилия", "Full name"))
                username = st.text_input(t("Жаңа логин", "Новый логин", "New username"), key="register_username")
                email = st.text_input("Email",
                                      help=t("Құпиясөзді ұмытсаңыз, оны қалпына келтіру коды осы мекенжайға келеді.",
                                             "Если забудете пароль, код восстановления придёт на этот адрес.",
                                             "If you forget your password, the reset code is sent here."))
                password = st.text_input(t("Құпиясөз (кемінде 8 таңба)", "Пароль (минимум 8 символов)",
                                           "Password (at least 8 characters)"), type="password", key="register_password")
                confirm = st.text_input(t("Құпиясөзді қайталаңыз", "Повторите пароль", "Repeat the password"),
                                        type="password")
                submitted = st.form_submit_button(t("Тіркелу", "Зарегистрироваться", "Sign up"), type="primary", width="stretch")
            if submitted:
                if password != confirm:
                    st.error(t("Құпиясөздер сәйкес емес.", "Пароли не совпадают.", "Passwords do not match."))
                else:
                    try:
                        register_user(username, password, display_name, USER_DB, admin_username, email=email)
                    except ValueError as exc:
                        st.error(error_text(exc))
                    else:
                        st.success(t("Тіркелу сәтті аяқталды. Енді «Кіру» қойындысынан кіріңіз.",
                                     "Готово! Теперь войдите на вкладке «Вход».",
                                     "Done! Now sign in on the “Sign in” tab."))
    st.stop()


def current_user() -> dict:
    return st.session_state["auth_user"]


def role_name(user: dict) -> str:
    return (t("Әкімші", "Администратор", "Admin") if user["role"] == "admin"
            else t("Пайдаланушы", "Пользователь", "User"))


def show_avatar(user: dict, size: int = 44) -> None:
    """Дөңгелек профиль суреті. st.image-тің орнына <img>: оның «толық экран» батырмасы мұнда керек емес."""
    st.html(avatar_img(user["display_name"], storage.get_avatar(USER_DB, user["username"]), size), width="content")


def md_escape(text: str) -> str:
    """Пайдаланушы енгізген мәтін Markdown ретінде түсіндірілмеуі үшін."""
    return "".join("\\" + ch if ch in "\\`*_{}[]()#+-.!|~<>$" else ch for ch in text)


def mark_active(user: dict) -> None:
    """«Қазір сайтта» үшін соңғы белсенділік уақытын жаңарту. Дерекқорға минутына бір реттен жиі жазбаймыз."""
    now = datetime.now().timestamp()
    if now - st.session_state.get("_last_touch", 0) >= 60:
        storage.touch(USER_DB, user["username"], user["display_name"], user["role"])
        st.session_state["_last_touch"] = now


def nav_link(key: str, current) -> None:
    """Мәзірдегі бір бет. Белсенді бет «nav_active» кілтті контейнерге оралады: CSS оған алтын индикатор береді."""
    active = PAGES[key].url_path == current.url_path
    with st.container(key=f"nav_active_{key}" if active else f"nav_{key}"):
        st.page_link(PAGES[key], width="stretch")


def sidebar(user: dict, sections: list[tuple[str, list[str]]], current) -> None:
    """Бүйірлік мәзір: жоғарыда атау мен профиль, ортада беттер, төменде баптаулар мен шығу."""
    mark_active(user)
    with st.sidebar:
        with st.container(key="sb_brand", gap="xxsmall"):
            st.markdown("### MusicNet")
            st.caption(t("Музыканы терең оқыту арқылы талдау", "Анализ музыки глубоким обучением",
                         "Music analysis with deep learning"))
        with st.container(key="sb_profile", horizontal=True, vertical_alignment="center", gap="small"):
            show_avatar(user)
            with st.container(gap=None):
                st.markdown(f"**{md_escape(user['display_name'])}**")
                st.badge(role_name(user), color="primary" if user["role"] == "admin" else "gray")
        for title, keys in sections:
            st.caption(title)
            for key in keys:
                nav_link(key, current)
        st.space("medium")
        st.divider()
        nav_link("settings", current)
        if st.button(t("Шығу", "Выйти", "Sign out"), icon=":material/logout:", width="stretch"):
            keep = lang()
            st.session_state.clear()  # келесі пайдаланушыға алдыңғының нәтижелері көрінбеуі үшін
            st.session_state["lang"] = keep
            st.rerun()


# ═════════════════════════ модельдер ═════════════════════════
@st.cache_resource(show_spinner=False)
def _load_clf(path: str, mtime: float) -> Classifier:
    return Classifier(path)


def load_clf(d: Path) -> Classifier | None:
    if not model_exists(d):
        return None
    return _load_clf(str(d), (d / "model.pt").stat().st_mtime)


def genre_clf():
    return load_clf(MODEL_GENRE)


def ai_clf():
    return load_clf(MODEL_AI)


@st.cache_resource(show_spinner=False)
def _library(stamp: float):
    return matching.Library.load(matching.INDEX_PATH)


def song_library():
    """Салыстыру кітапханасының индексі (python -m src.matching build). Жоқ болса — None."""
    p = matching.INDEX_PATH
    return _library(p.stat().st_mtime) if p.exists() else None


@st.cache_resource(show_spinner=False)
def _melody_index(lib_stamp: float, model_stamp: float):
    from src import melody_net
    net = melody_net.load_model(MODEL_MELODY)
    lib = song_library()
    return None if net is None or lib is None else melody_net.MelodyIndex(net, lib, log=lambda *_: None)


def melody_index():
    """Әуен CNN-і оқытылған болса — гибрид іздеуге арналған индекс, әйтпесе None (классикалық іріктеу)."""
    p, q = MODEL_MELODY / "model.pt", matching.INDEX_PATH
    return _melody_index(q.stat().st_mtime, p.stat().st_mtime) if p.exists() and q.exists() else None


@st.cache_resource(show_spinner=False)
def _verifier(stamp: float):
    from src import verifier
    return verifier.load(MODEL_VERIFIER)


def verifier_bundle():
    """(VerifierNet не None, калибрлеу параметрлері не None). Калибрлеу жоқ болса, плагиат бұрынғыдай
    Qmax ≥ 30 ережесімен шешіледі."""
    from src import plagiarism
    p = MODEL_VERIFIER / "model.pt"
    net = _verifier(p.stat().st_mtime) if p.exists() else None
    return net, plagiarism.load_calibration(MODEL_VERIFIER / "calibration.json")


def ai_calibration() -> dict | None:
    p = MODEL_AI / "calibration.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def class_clf():
    return load_clf(MODEL_CLASS)


@st.cache_resource(show_spinner=False)
def clap_model():
    """CLAP (мәтін ↔ дыбыс). transformers жоқ не модель жүктелмесе — None."""
    try:
        from src.clap_search import Clap
        return Clap()
    except Exception as e:                       # мыс. интернетсіз, модель кэште жоқ
        st.session_state["clap_error"] = f"{type(e).__name__}: {e}"
        return None


@st.cache_resource(show_spinner=False)
def _nllb(ready: bool):
    if not ready:
        return None
    try:
        from src.kk_query import Translator
        return Translator()
    except Exception as e:                       # мыс. файл бүлінген
        st.session_state["nllb_error"] = f"{type(e).__name__}: {e}"
        return None


def nllb_translator():
    """NLLB-200 (int8) — сөздік түсінбеген еркін сөйлемдер үшін. Модель толық жүктелмесе None (тек сөздік);
    кэш кілті «дайын ба» — модель кейін жүктелсе, сайтты қайта іске қоспай-ақ қосылады."""
    from src.kk_query import nllb_available
    return _nllb(nllb_available())


@st.cache_resource(show_spinner=False)
def _clap_index(stamp: float):
    from src.clap_search import load_index
    return load_index()


def clap_index():
    from src.clap_search import INDEX
    return _clap_index(INDEX.stat().st_mtime) if INDEX.exists() else None


@st.cache_resource(show_spinner=False)
def _arch_models(stamp: tuple) -> dict:
    from src import arch_zoo
    return {a["key"]: arch_zoo.load(a, ROOT) for a in arch_zoo.available(ROOT)}


def arch_models() -> dict:
    """Жанрдың барлық оқытылған архитектурасы (SpecCNN, CRNN, Transformer, EfficientAT) — салыстыру үшін."""
    from src import arch_zoo
    av = arch_zoo.available(ROOT)
    return _arch_models(tuple((a["key"], (ROOT / a["dir"] / "model.pt").stat().st_mtime) for a in av)) if av else {}


def main_genre_model():
    """EfficientAT validation-да SpecCNN-нен жақсы болса — сол модель (arch_zoo.main_genre_key), әйтпесе None."""
    from src import arch_zoo
    if arch_zoo.main_genre_key(ROOT) != "efficientat":
        return None
    return arch_models().get("efficientat")


def arch_compare_view(y: np.ndarray, key) -> None:
    """«Жанр» қойындысы: бір трекке төрт архитектураның жауабы қатар."""
    from src import arch_zoo
    models = arch_models()
    if len(models) < 2:
        st.info(t("Басқа архитектуралар әлі оқытылмаған (`python -m src.train --arch crnn|transformer`, "
                  "`python -m src.transfer finetune`).",
                  "Другие архитектуры ещё не обучены (`python -m src.train --arch crnn|transformer`, "
                  "`python -m src.transfer finetune`).",
                  "Other architectures are not trained yet (`python -m src.train --arch crnn|transformer`, "
                  "`python -m src.transfer finetune`)."))
        return
    st.caption(t("Бір тапсырмада оқытылған әртүрлі терең оқыту архитектуралары тректің алғашқы 30 секундына "
                 "қалай жауап береді. Test дәлдігі — бірдей 150 GTZAN тректегі нәтиже.",
                 "Как разные архитектуры глубокого обучения, обученные на одной задаче, отвечают на первые 30 секунд "
                 "трека. Точность на тесте — результат на одних и тех же 150 треках GTZAN.",
                 "How different deep learning architectures trained on the same task answer for the first 30 seconds "
                 "of the track. Test accuracy is on the same 150 GTZAN tracks."))
    sk = ("arch_cmp", key)
    if st.session_state.get("arch_cmp_key") != sk:
        if not st.button(t("Салыстыру", "Сравнить", "Compare"), key="arch_cmp_btn", icon=":material/compare:"):
            return
        with st.spinner(t("Модельдер есептеп жатыр…", "Модели считают…", "Models are running…")):
            st.session_state["arch_cmp"] = arch_zoo.predict_all(models, y, SR)
            st.session_state["arch_cmp_key"] = sk
    rows = st.session_state["arch_cmp"]
    res = (arch_results() or {}).get("models", {})
    conf, acc = t("Сенімділік", "Уверенность", "Confidence"), t("Test дәлдігі", "Точность на тесте", "Test accuracy")
    pct = lambda v: st.column_config.ProgressColumn(v, format="percent", min_value=0, max_value=1)
    table = []
    for r in rows:
        k = int(np.argmax(r["p"]))
        a = next(x for x in arch_zoo.ARCHS if x["key"] == r["key"])
        table.append({t("Архитектура", "Архитектура", "Architecture"): r["name"], t("Түрі", "Тип", "Type"): arch_zoo.family(a),
                      t("Жанр", "Жанр", "Genre"): cname(r["classes"][k]), conf: float(r["p"][k]),
                      acc: res.get(r["key"], {}).get("test_track_acc"),
                      t("Уақыт, мс", "Время, мс", "Time, ms"): round(r["sec"] * 1000)})
    st.dataframe(table, hide_index=True, column_config={conf: pct(conf), acc: pct(acc)})
    answers = {row[t("Жанр", "Жанр", "Genre")] for row in table}
    if len(answers) == 1:
        st.success(t(f"Барлық {len(table)} архитектура бір жауапқа келді.", f"Все {len(table)} архитектуры согласны.",
                     f"All {len(table)} architectures agree."), icon=":material/check_circle:")
    else:
        st.info(t("Архитектуралардың жауабы әртүрлі: бұл тректе жанр белгілері аралас немесе модельдер оны әртүрлі "
                  "«көреді» (CNN — жергілікті тембр, GRU — уақыттағы рет, Transformer — бүкіл спектрограммадағы байланыс).",
                  "Архитектуры отвечают по-разному: признаки жанров смешаны или модели «видят» трек по-разному "
                  "(CNN — локальный тембр, GRU — порядок во времени, Transformer — связи по всей спектрограмме).",
                  "The architectures disagree: the genre cues are mixed or the models “see” the track differently "
                  "(CNN: local timbre, GRU: order in time, Transformer: links across the whole spectrogram)."))


@st.cache_resource(show_spinner=False)
def get_tagger():
    from src.instruments import InstrumentTagger, default_weights
    w = default_weights(ROOT)
    if not w.exists():
        return None
    try:
        return InstrumentTagger(w)
    except Exception as e:  # мыс. torchvision орнатылмаған
        st.session_state["tagger_error"] = str(e)
        return None


# ═════════════════════════ көмекші функциялар ═════════════════════════
def wav_bytes(y: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class MetricRow:
    """Ені мен биіктігі бірдей карточкалар қатары: әр көрсеткіш өз бағанында, биіктігі ең биігіне теңеседі."""

    def __init__(self, n: int):
        self._cols = iter(st.columns(n))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def metric(self, label, value, delta=None, **kwargs):
        kwargs.update(border=True, height="stretch")
        next(self._cols).metric(label, value, delta, **kwargs)


def show(fig):
    """Matplotlib графигі мөлдір фонмен: карта мен беттің түсіне өзі сәйкеседі.
    (st.pyplot-қа savefig параметрлерін беру ескірген, сондықтан PNG-ді өзіміз жасаймыз.)"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)
    st.image(buf.getvalue(), width="stretch")


def png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return buf.getvalue()


def test_metrics(m):
    test = m.get("test")
    if not test:
        return None
    return test["track"]["accuracy"], test["track"]["macro_f1"], test["segment"]["accuracy"]


def verdict(ok: bool) -> str:
    return t("Дұрыс", "Верно", "Correct") if ok else t("Қате", "Неверно", "Wrong")


def analyze(y32: np.ndarray, sr32: int) -> dict:
    """Тректі толық талдайды: жанр (+ embedding), дыбыс класы, аспаптар."""
    out = {"y16": librosa.resample(y32, orig_sr=sr32, target_sr=SR).astype(np.float32) if sr32 != SR
           else y32.astype(np.float32)}
    g = genre_clf()
    if g:
        out["genre_seg"], out["genre_emb"] = g.analyze_segments(out["y16"])
        out["genre_model"] = "SpecCNN"
        main = main_genre_model()
        if main is not None and main.classes == g.classes:
            # EfficientAT (AudioSet + fine-tune) validation-да жақсы болса — негізгі жауап сонікі; SpecCNN-нің
            # сегменттері Grad-CAM мен «Ұқсас үзінділер» үшін сақталады
            out["genre_seg_cnn"] = out["genre_seg"]
            out["genre_seg"] = main.predict_on_grid(y32, sr32, len(out["genre_seg"]))
            out["genre_model"] = "EfficientAT"
    c = class_clf()
    if c:
        out["class_seg"] = c.predict_segments(out["y16"], max_segments=10**6)
    out["drums"] = drum_hits(out["y16"])
    tagger = get_tagger()
    if tagger:
        P, starts = tagger.tag_segments(y32, sr32)
        out["instr_P"], out["instr_starts"] = P, starts
        out["instr_rows"] = tagger.instruments(P)
    clap = clap_model()
    if clap is not None:                         # тректі сөзбен сипаттау (zero-shot, src/clap_search.py)
        out["clap_emb"] = clap.audio(y32, sr32)
        out["clap_tags"] = clap.tags(out["clap_emb"], lambda kk, ru, en: (kk, ru, en))
    return out


@st.cache_data(show_spinner=False, max_entries=12)
def analyze_example(path: str, stamp: float):
    y32, sr32 = librosa.load(path, sr=32000, mono=True)
    return y32, sr32, analyze(y32, sr32)


@st.cache_data(show_spinner=False, max_entries=2)
def clip_library(model_stamp: float) -> tuple[list[str], np.ndarray]:
    """Жинақтағы GTZAN үзінділерінің (test бөлігі) embedding-тері — ұқсас тректерді іздеу үшін."""
    g = genre_clf()
    files = sorted(QUIZ_GENRE.glob("*/*.ogg"))
    embs = [g.embed(load_audio(f, sr=SR, clip_len=9 * SR)) for f in files]
    return [str(f) for f in files], np.stack(embs)


def similar_clips(emb: np.ndarray, k: int = 3) -> list[tuple[Path, float]]:
    g = genre_clf()
    if g is None or not QUIZ_GENRE.exists():
        return []
    files, E = clip_library((MODEL_GENRE / "model.pt").stat().st_mtime)
    sims = E @ emb
    return [(Path(files[i]), float(sims[i])) for i in np.argsort(-sims)[:k]]


@st.cache_data(show_spinner=False, max_entries=2)
def example_tracks(model_stamp: float) -> list[tuple[str, str]]:
    """Мысал тректер: (файл, жанр). Біріншісі — 15 секундтық джаз тректі, қалғаны әр жанрдан бір GTZAN үзіндісі
    (test бөлігінен, яғни модель оқыту кезінде көрмеген). Жанрдың 4 үзіндісінің ішінен модель ең айқын танитыны алынады:
    мысал ретінде сол жанрдың ең сипатты дыбысы көрсетілсін."""
    out = [(str(EXAMPLE), "jazz")] if EXAMPLE.exists() else []
    if not QUIZ_GENRE.exists():
        return out
    g = genre_clf()
    for genre in (g.classes if g else sorted(p.name for p in QUIZ_GENRE.iterdir() if p.is_dir())):
        files = sorted((QUIZ_GENRE / genre).glob("*.ogg"))
        if not files or (genre == "jazz" and out):
            continue
        if g:
            k = g.classes.index(genre)
            files.sort(key=lambda f: -float(g.predict(load_audio(f, sr=SR, clip_len=9 * SR))[k]))
        out.append((str(files[0]), genre))
    return out


def examples() -> list[tuple[str, str]]:
    stamp = (MODEL_GENRE / "model.pt").stat().st_mtime if model_exists(MODEL_GENRE) else 0.0
    with st.spinner(t("Мысалдар дайындалуда…", "Готовлю примеры…", "Preparing examples…")):
        return example_tracks(stamp)


def example_picker(key: str) -> tuple[str, str] | None:
    """Мысал тректі таңдау тізімі. Қайтарады: (файл, жанр)."""
    items = examples()
    if not items:
        return None
    genre = dict(items)
    stem = lambda p: "jazz.00076" if Path(p) == EXAMPLE else Path(p).stem  # noqa: E731 (example.ogg — GTZAN jazz.00076)
    opts = list(genre)
    prev = kept(key, opts[0])
    path = st.selectbox(t("Мысал", "Пример", "Example"), opts, key=key, index=opts.index(prev) if prev in opts else 0,
                        format_func=lambda p: f"{cname(genre[p])} — {stem(p)}", on_change=keep_widget, args=(key,))
    return path, genre[path]


def audio_fingerprint(y: np.ndarray) -> float:
    return float(np.abs(y[:: max(1, len(y) // 5000)]).sum())


def keep_widget(k: str) -> None:
    """Виджет мәнін тұрақты кілтке көшіру (басқа беттен қайтқанда қалпына келтіру үшін)."""
    st.session_state[f"_keep_{k}"] = st.session_state[k]


def kept(k: str, default):
    return st.session_state.get(f"_keep_{k}", default)


def file_row(key: str, cur: dict) -> None:
    """Жүктелген файлдың жолағы: аты, көлемі, ұзақтығы және оң жақ шетте ✕ (файлды өшіру)."""
    with st.container(key=f"{key}_filerow", horizontal=True, vertical_alignment="center", gap="small"):
        st.markdown(":material/music_note:", width="content")
        st.markdown(f"**{md_escape(cur['name'])}**  \n:gray[{cur['size'] / 2**20:.1f} MB · "
                    f"{mmss(len(cur['y']) / 32000)}]", width="content")
        st.space("stretch")
        if st.button("", icon=":material/close:", key=f"{key}_del", type="tertiary",
                     help=t("Файлды өшіру", "Удалить файл", "Remove the file")):
            st.session_state.pop(f"{key}_file", None)
            st.rerun()


def pick_audio(key: str, sources: tuple[str, ...], default: str) -> tuple[np.ndarray, int, str] | None:
    """Аудио көзін таңдау: файл жүктеу, мысал трек немесе жинақтағы GTZAN үзіндісі."""
    labels = {"upload": t("Файл жүктеу", "Загрузить файл", "Upload a file"),
              "example": t("Мысал трек", "Пример", "Example track"),
              "clip": t("GTZAN үзіндісі", "Фрагмент GTZAN", "GTZAN clip")}
    if not examples():
        sources = tuple(s for s in sources if s != "example")
    if not QUIZ_GENRE.exists():
        sources = tuple(s for s in sources if s != "clip")
    # Виджеттің мәні басқа бетке өткенде өшеді, сондықтан таңдау виджеттен тыс кілтте де сақталады
    keep_src = st.session_state.get(f"_keep_{key}_src", default)
    src = st.segmented_control(t("Аудио көзі", "Источник аудио", "Audio source"), sources, format_func=labels.get,
                               default=keep_src if keep_src in sources else sources[0], required=True,
                               key=f"{key}_src", label_visibility="collapsed",
                               on_change=keep_widget, args=(f"{key}_src",))
    if src == "upload":
        # Жүктелген файл виджеттен тыс сақталады: басқа бетке өтіп қайтқанда да талдау орнында тұрады.
        # Файл тек ✕ батырмасымен өшіріледі.
        cur = st.session_state.get(f"{key}_file")
        if cur is None:
            nonce = st.session_state.get(f"{key}_nonce", 0)
            up = st.file_uploader(t(f"WAV, MP3, FLAC, OGG немесе M4A, {MAX_UPLOAD_MB} МБ-қа дейін",
                                    f"WAV, MP3, FLAC, OGG или M4A, до {MAX_UPLOAD_MB} МБ",
                                    f"WAV, MP3, FLAC, OGG or M4A, up to {MAX_UPLOAD_MB} MB"),
                                  type=AUDIO_TYPES, key=f"{key}_up{nonce}", label_visibility="collapsed")
            if not up:
                return None
            try:
                with st.spinner(t("Файл оқылуда…", "Читаю файл…", "Reading the file…")):
                    y = load_uploaded_audio(up, sr=32000, duration_sec=MAX_MIN * 60)
            except ValueError as e:
                st.error(t("Файлды оқу мүмкін болмады: ", "Не удалось прочитать файл: ",
                           "Could not read the file: ") + error_text(e))
                return None
            st.session_state[f"{key}_file"] = {"name": up.name, "size": up.size, "y": y}
            st.session_state[f"{key}_nonce"] = nonce + 1       # келесі жүктеу үшін таза өріс
            st.rerun()
        file_row(key, cur)
        return cur["y"], 32000, cur["name"]
    if src == "example":
        path, _ = example_picker(f"{key}_ex")
        y, sr = librosa.load(path, sr=32000, mono=True)
        return y, sr, Path(path).name
    files = sorted(QUIZ_GENRE.glob("*/*.ogg"))
    f = st.selectbox(t("Үзінді", "Фрагмент", "Clip"), files, key=f"{key}_clip",
                     format_func=lambda p: f"{cname(p.parent.name)} — {p.stem}")
    y, sr = librosa.load(f, sr=32000, mono=True)
    return y, sr, f.name


# ═════════════════════════ Басты бет ═════════════════════════
def eyebrow(kk: str, ru: str, en: str) -> None:
    """Блоктың үстіндегі кішкентай алтын белгі (бөлімнің атауы)."""
    st.markdown(f":orange[**{t(kk, ru, en).upper()}**]")


def confidence_bar(p: float) -> None:
    st.progress(float(min(max(p, 0.0), 1.0)),
                text=t(f"Сенімділік {p:.0%}", f"Уверенность {p:.0%}", f"Confidence {p:.0%}"))


def chips(items: list[str], color: str = "gray") -> None:
    """Қысқа тізімді (аспаптар т.б.) визуалды чиптермен көрсету."""
    st.markdown(" ".join(f":{color}-badge[{md_escape(x)}]" for x in items))


def page_home():
    g = genre_clf()
    with st.container(key="hero"):
        text_col, visual_col = st.columns([5, 7], gap="large", vertical_alignment="center")
        with text_col:
            eyebrow("Терең оқыту · спектрограмма · музыка", "Глубокое обучение · спектрограмма · музыка",
                    "Deep learning · spectrogram · music")
            st.title("MusicNet")
            st.markdown(t(
                "Музыканы суретке айналдырып, сол сурет арқылы оның жанрын, аспаптарын және дыбыс сипатын анықтайтын жүйе. "
                "Төменде — мысал тректің спектрограммасы: жүйе әр талдауды осындай суреттен бастайды. "
                "Басқа жанрды таңдап, суреттің қалай өзгеретінін салыстырып көріңіз.",
                "Система превращает музыку в изображение и по нему определяет жанр, инструменты и характер звука. "
                "Ниже — спектрограмма примера: с такой картинки начинается любой анализ. "
                "Выберите другой жанр и сравните, как меняется картинка.",
                "MusicNet turns music into a picture and reads the genre, the instruments and the character of the sound "
                "from it. Below is the spectrogram of an example track: every analysis starts with an image like this. "
                "Pick another genre and see how the picture changes."))
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                if st.button(t("Талдауды бастау", "Начать анализ", "Start analysing"), type="primary",
                             icon=":material/graphic_eq:", key="hero_start"):
                    st.switch_page(PAGES["analyze"])
                st.page_link(PAGES["compare"])
        with visual_col:
            picked = example_picker("home_ex") if g is not None else None
            if picked is None:
                st.warning(t("Мысал трек немесе жанр моделі табылмады.", "Не найден пример трека или модель жанров.",
                             "The example track or the genre model is missing."))
                return
            path, true_genre = picked
            with st.spinner(t("Мысал трек талдануда…", "Анализирую пример…", "Analysing the example…")):
                y32, sr32, A = analyze_example(path, Path(path).stat().st_mtime)
            y = A["y16"]
            cfg = g.cfg
            show(fig_spec(log_mel(y, cfg), cfg, "mel", h=3.0, w=9, colorbar=False))
            st.audio(wav_bytes(y32, sr32), format="audio/wav")
            if Path(path) == EXAMPLE:
                st.caption(t("GTZAN, jazz.00076, 5–20 с. Көлденең жолақтар — саксофон мен фортепианоның ноталары, "
                             "тік сызықтар — барабан соққылары.",
                             "GTZAN, jazz.00076, 5–20 с. Горизонтальные полосы — ноты саксофона и фортепиано, "
                             "вертикальные линии — удары барабанов.",
                             "GTZAN, jazz.00076, 5–20 s. Horizontal bands are saxophone and piano notes, "
                             "vertical lines are drum hits."))
            else:
                st.caption(f"GTZAN, {Path(path).stem}, {len(y32) / sr32:.0f} " + t("с", "с", "s") + ". "
                           + cinfo(true_genre))

    # ── үш қадам: аудио → талдау → нәтижелер ──
    steps = [(":material/upload_file:", t("Аудио жүктеу", "Загрузка аудио", "Upload audio"),
              t(f"WAV, MP3, FLAC, OGG немесе M4A файлы, {MAX_MIN} минутқа дейін.",
                f"Файл WAV, MP3, FLAC, OGG или M4A, до {MAX_MIN} минут.",
                f"A WAV, MP3, FLAC, OGG or M4A file, up to {MAX_MIN} minutes.")),
             (":material/neurology:", t("Талдау", "Анализ", "Analysis"),
              t("Спектрограмма 3 секундтық бөліктерге бөлініп, нейрондық желілерден өтеді.",
                "Спектрограмма делится на куски по 3 секунды и проходит через нейросети.",
                "The spectrogram is split into 3-second pieces and passed through neural networks.")),
             (":material/insights:", t("Нәтижелер", "Результаты", "Results"),
              t("Жанр, аспаптар, дыбыс класы, Grad-CAM және PDF/CSV есеп.",
                "Жанр, инструменты, класс звука, Grad-CAM и отчёт PDF/CSV.",
                "Genre, instruments, sound class, Grad-CAM and a PDF/CSV report."))]
    for i, (col, (icon, title, desc)) in enumerate(zip(st.columns(3), steps), start=1):
        with col.container(key=f"card_step{i}", height="stretch"):
            st.markdown(f":orange[**0{i}**] &nbsp; {icon} &nbsp; **{title}**")
            st.caption(desc)

    tm = test_metrics(g.meta)
    with MetricRow(4 if tm else 3) as row:
        if tm:
            row.metric(t("Жанрды тану дәлдігі", "Точность по жанрам", "Genre accuracy"), f"{tm[0]:.1%}",
                      help=t("Модель оқыту кезінде мүлде көрмеген 150 тректе тексерілді.",
                             "Проверено на 150 треках, которых модель не видела при обучении.",
                             "Measured on 150 tracks the model never saw during training."), border=True)
        row.metric(t("Жанрлар", "Жанров", "Genres"), len(g.classes), border=True)
        row.metric(t("Танылатын аспаптар", "Распознаваемых инструментов", "Instruments recognised"), len(INSTRUMENTS),
                  border=True)
        row.metric(t("Ең ұзын трек", "Самый длинный трек", "Longest track"),
                   t(f"{MAX_MIN} мин", f"{MAX_MIN} мин", f"{MAX_MIN} min"),
                   help=t("Жүйе тректі басынан аяғына дейін, 10 минутқа дейін толық талдайды.",
                          "Система анализирует трек целиком, до 10 минут.",
                          "The system analyses the whole track, up to 10 minutes."))

    st.header(t("Ішінде не болып жатыр", "Как это работает", "What happens inside"))

    # ── 01 · сигнал → спектрограмма ──
    a, b = st.columns([2, 3], gap="large")
    with a:
        eyebrow("01 · Сигнал", "01 · Сигнал", "01 · Signal")
        st.markdown(t(
            "Жүктелген файл 16 кГц моно сигналға келтіріледі. Толқын пішінінен дыбыстың қаттылығы ғана көрінеді, "
            "ал қандай нота немесе аспап ойнап тұрғанын одан айыру қиын.\n\n"
            "Сондықтан сигнал 64 мс терезелерге бөлініп, әрқайсысына **Фурье түрлендіруі** жасалады. Нәтижесінде "
            "көлденең ось — уақыт, тік ось — жиілік, ал түс — қаттылық болатын сурет шығады. Жиілік осі адам "
            "құлағына жақын **mel шкаласына** келтіріледі.",
            "Загруженный файл приводится к моно-сигналу 16 кГц. По форме волны видна только громкость — "
            "какие ноты и инструменты звучат, по ней не понять.\n\n"
            "Поэтому сигнал режется на окна по 64 мс, и к каждому применяется **преобразование Фурье**. "
            "Получается картинка: по горизонтали время, по вертикали частота, цвет — громкость. Ось частот "
            "переводится в **mel-шкалу**, близкую к человеческому слуху.",
            "The uploaded file is converted to a 16 kHz mono signal. The waveform only shows loudness — "
            "you can't tell which notes or instruments are playing.\n\n"
            "So the signal is cut into 64 ms windows and each one goes through a **Fourier transform**. The "
            "result is a picture: time runs left to right, frequency bottom to top, colour is loudness. The "
            "frequency axis is warped to the **mel scale**, which is close to how we hear."))
    with b:
        show(fig_wave(y, SR, h=1.5, w=7))
        show(fig_spec(stft_db(y, cfg), cfg, "hz", title=t("STFT спектрограммасы", "STFT-спектрограмма",
                                                          "STFT spectrogram"), h=2.6, w=7))

    # ── 02 · жанр ──
    P = A["genre_seg"]
    p = P.mean(0)
    k = int(p.argmax())
    with st.container(key="card_genre_stage"):
        a, b = st.columns([2, 3], gap="large", vertical_alignment="center")
        with a:
            eyebrow("02 · Жанр", "02 · Жанр", "02 · Genre")
            st.markdown(t(
                "Жанрды біз өзіміз оқытқан **конволюциялық нейрондық желі** анықтайды. Спектрограмма 3 секундтық "
                "бөліктерге бөлінеді, желі әр бөлікке сурет сияқты «қарап», 10 жанрдың ықтималдығын береді. "
                "Тректің жанры — осы бөліктердің орташасы.",
                "Жанр определяет **свёрточная нейросеть**, которую мы обучили сами. Спектрограмма делится на куски "
                "по 3 секунды, сеть «смотрит» на каждый как на картинку и выдаёт вероятности 10 жанров. Жанр "
                "трека — их среднее.",
                "The genre comes from a **convolutional neural network** we trained ourselves. The spectrogram is "
                "split into 3-second pieces, the network looks at each one like an image and outputs probabilities "
                "for 10 genres. The track's genre is their average."))
            st.metric(t("Бұл тректің жанры", "Жанр этого трека", "This track's genre"), cname(g.classes[k]))
            confidence_bar(float(p[k]))
        with b:
            show(fig_probs([cname(c) for c in g.classes], p, top=5, w=6))

    # ── 03 · аспаптар ──
    if A.get("instr_rows"):
        a, b = st.columns([2, 3], gap="large", vertical_alignment="center")
        with a:
            eyebrow("03 · Аспаптар", "03 · Инструменты", "03 · Instruments")
            st.markdown(t(
                "Аспаптарды AudioSet жинағында (~2 млн аудио) оқытылған **EfficientAT** моделі табады. Ол тректі "
                "10 секундтық терезелермен тыңдап, әр аспаптың естілу ықтималдығын береді.",
                "Инструменты находит модель **EfficientAT**, обученная на AudioSet (~2 млн записей). Она слушает "
                "трек окнами по 10 секунд и оценивает вероятность каждого инструмента.",
                "Instruments are found by **EfficientAT**, a model trained on AudioSet (~2M clips). It listens "
                "to the track in 10-second windows and scores every instrument."))
            with st.container(key="lbl_home_instr"):
                st.caption(t("Бұл тректе", "В этом треке", "In this track"))
                chips([iname(r["label"]) for r in A["instr_rows"][:4]], "primary")
        with b:
            show(fig_instruments(A["instr_rows"][:6], ilevel))

    # ── 04 · дыбыс класы ──
    c = class_clf()
    if c is not None and "class_seg" in A:
        pc = A["class_seg"].mean(0)
        kc = int(pc.argmax())
        a, b = st.columns([2, 3], gap="large", vertical_alignment="center")
        with a:
            eyebrow("04 · Дыбыс класы", "04 · Класс звука", "04 · Sound class")
            st.metric(t("Басым дыбыс класы", "Преобладающий класс", "Dominant class"), cname(c.classes[kc]))
            confidence_bar(float(pc[kc]))
            st.caption(cgroup_info(c.classes[kc]))
        with b:
            show(fig_probs([cname(x) for x in c.classes], pc, w=6))

    st.header(t("Өзіңіз байқап көріңіз", "Попробуйте сами", "Try it yourself"))
    with st.container(horizontal=True):
        for key in ("analyze", "compare", "quiz", "lab"):
            st.page_link(PAGES[key], width="content")


# ═════════════════════════ Музыканы талдау ═════════════════════════
def notes_box():
    with st.expander(t("Ескертулер", "Примечания", "Notes")):
        st.markdown(t(
            f"- Файл форматы: WAV, MP3, FLAC, OGG, M4A. Көлемі {MAX_UPLOAD_MB} МБ-қа дейін, алғашқы {MAX_MIN} минуты талданады.\n"
            "- Талдау уақыты трек ұзақтығына байланысты: 3 минуттық тректі өңдеуге шамамен жарты минут кетеді.\n"
            "- Жанр моделі GTZAN жинағының 10 жанрын ажыратады: блюз, классика, кантри, диско, хип-хоп, джаз, метал, поп, регги, рок.\n"
            "- Аспаптар бөлімінде пайыздан гөрі аспаптардың **реті** маңызды: бірнеше аспап қатар ойнағанда әрқайсысының үлесі бөлінеді.\n"
            "- Дыбыс класы дыбыстың сипатын бес түрге бөледі: шертпелі, бас, барабан, пад және лид.\n"
            "- Соққылар спектрограммадағы тік сызықтар бойынша автоматты түрде белгіленеді: дыбыс созылмалы (ноталар) "
            "және соққылы бөліктерге бөлінеді, белгі соққылы бөлік күрт күшейген сәтте қойылады. Соққы — дыбыстың кенет "
            "басталуы: көбіне барабан мен перкуссия, кейде фортепиано не гитараның өткір басталуы.",
            f"- Форматы: WAV, MP3, FLAC, OGG, M4A. Размер до {MAX_UPLOAD_MB} МБ, анализируются первые {MAX_MIN} минут.\n"
            "- Время анализа зависит от длины: 3-минутный трек обрабатывается примерно полминуты.\n"
            "- Модель жанров различает 10 жанров GTZAN: блюз, классика, кантри, диско, хип-хоп, джаз, метал, поп, регги, рок.\n"
            "- В разделе инструментов важнее **порядок**, чем проценты: когда звучит несколько инструментов, доля каждого делится.\n"
            "- Класс звука описывает характер звучания одним из пяти типов: щипковый, бас, ударные, пэд и лид.\n"
            "- Удары отмечаются автоматически по вертикальным линиям спектрограммы: звук делится на протяжную (ноты) "
            "и ударную части, отметка ставится там, где ударная часть резко усиливается. Удар — резкое начало звука: "
            "чаще всего барабаны и перкуссия, иногда резкая атака фортепиано или гитары.",
            f"- Formats: WAV, MP3, FLAC, OGG, M4A. Up to {MAX_UPLOAD_MB} MB; the first {MAX_MIN} minutes are analysed.\n"
            "- Analysis time depends on length: a 3-minute track takes about half a minute.\n"
            "- The genre model tells apart the 10 GTZAN genres: blues, classical, country, disco, hip-hop, jazz, metal, pop, reggae, rock.\n"
            "- For instruments, the **order** matters more than the percentages: when several play together, the score is shared.\n"
            "- Sound class describes the character of the sound as one of five types: pluck, bass, drums, pad and lead.\n"
            "- Hits are marked automatically from the vertical lines of the spectrogram: the sound is split into a "
            "sustained (notes) and a percussive part, and a mark is placed where the percussive part jumps. A hit is a "
            "sharp sound onset: mostly drums and percussion, sometimes a sharp piano or guitar attack."))


def page_analyze():
    st.header(t("Музыканы талдау", "Анализ музыки", "Analyse music"))
    st.caption(t("Тректі жүктеңіз: жүйе оның жанрын, аспаптарын және дыбыс класын анықтайды, плагиат пен ЖИ-ге "
                 "тексереді және есеп дайындайды.",
                 "Загрузите трек: система определит жанр, инструменты и класс звука, проверит на плагиат и ИИ "
                 "и подготовит отчёт.",
                 "Upload a track: the system finds its genre, instruments and sound class, checks it for plagiarism "
                 "and AI, and prepares a report."))
    g = genre_clf()
    if g is None:
        st.warning(t("Жанр моделі жоқ. Әкімші оны «Модельді оқыту» бетінен оқыта алады.",
                     "Модели жанров нет. Администратор может обучить её на странице «Обучение модели».",
                     "There is no genre model yet. An admin can train one on the “Train the model” page."))
        return
    prefs = storage.get_prefs(USER_DB, current_user()["username"])  # «Баптаулар → Талдау» бөлімінен
    with st.container(key="card_upload"):
        eyebrow("Аудио файл", "Аудиофайл", "Audio file")
        chips(["WAV", "MP3", "FLAC", "OGG", "M4A"])
        st.caption(t(f"{MAX_UPLOAD_MB} МБ-қа дейін · алғашқы {MAX_MIN} минуты талданады · кемінде 3 секунд",
                     f"До {MAX_UPLOAD_MB} МБ · анализируются первые {MAX_MIN} минут · не короче 3 секунд",
                     f"Up to {MAX_UPLOAD_MB} MB · the first {MAX_MIN} minutes are analysed · at least 3 seconds"))
        got = pick_audio("an", ("upload", "example"), prefs["audio_source"])
    notes_box()
    if not got:
        return
    y32, sr32, name = got
    dur = len(y32) / sr32
    if dur < 3:
        st.error(t("Аудио тым қысқа: кемінде 3 секунд керек.", "Аудио слишком короткое: нужно хотя бы 3 секунды.",
                   "The audio is too short: at least 3 seconds are needed."))
        return

    start, end = 0, int(dur)
    with st.container(key="card_player"):
        eyebrow("Тыңдау", "Прослушивание", "Listen")
        if dur > 10 and st.toggle(t("Тректің бір бөлігін ғана талдау", "Анализировать только фрагмент",
                                    "Analyse only a part of the track"), key="an_part", value=kept("an_part", False),
                                  on_change=keep_widget, args=("an_part",)):
            rk = f"an_range_{name}_{int(dur)}"
            start, end = st.slider(t("Бөлік, секунд", "Фрагмент, секунды", "Part, seconds"), 0, int(dur),
                                   kept(rk, (0, min(int(dur), prefs["part_len"]))), key=rk,
                                   on_change=keep_widget, args=(rk,))
            if end - start < 3:
                st.warning(t("Кемінде 3 секунд таңдаңыз.", "Выберите хотя бы 3 секунды.",
                             "Select at least 3 seconds."))
                return
        ys = y32[int(start * sr32):int(min(end, dur) * sr32)] if (start, end) != (0, int(dur)) else y32
        st.audio(wav_bytes(ys, sr32), format="audio/wav")

    key = (name, len(y32), audio_fingerprint(y32), start, end)
    if st.session_state.get("an_key") != key:
        secs = len(ys) / sr32
        with st.status(t(f"Талдануда ({secs:.0f} с)…", f"Анализ ({secs:.0f} с)…", f"Analysing ({secs:.0f} s)…"),
                       expanded=False) as status:
            A = analyze(ys, sr32)
            A["check"] = run_check(ys, sr32)
            status.update(label=t(f"Талдау аяқталды · {secs:.0f} с аудио", f"Анализ завершён · {secs:.0f} с аудио",
                                  f"Analysis complete · {secs:.0f} s of audio"), state="complete")
        st.session_state["an"], st.session_state["an_key"] = A, key
        save_history(A, name, dur, start, start + len(ys) / sr32)
    A = st.session_state["an"]
    y = A["y16"]
    cfg = g.cfg
    seg_len = len(y) / SR
    P = A["genre_seg"]
    p = P.mean(0)
    k = int(p.argmax())
    c = class_clf()
    has_class = c is not None and "class_seg" in A

    # ── негізгі нәтиже: бір картада ──
    with st.container(key="card_result"):
        eyebrow("Нәтиже", "Результат", "Result")
        st.caption(f"{md_escape(name)} · {seg_len:.0f} " + t("с", "с", "s"))
        cols = st.columns([3, 2, 3] if has_class else [3, 3], gap="large")
        with cols[0]:
            st.metric(t("Жанр", "Жанр", "Genre"), cname(g.classes[k]))
            confidence_bar(float(p[k]))
            st.caption(cinfo(g.classes[k]))
        if has_class:
            pc = A["class_seg"].mean(0)
            kc = int(pc.argmax())
            with cols[1]:
                st.metric(t("Басым дыбыс класы", "Преобладающий класс", "Dominant class"), cname(c.classes[kc]))
                confidence_bar(float(pc[kc]))
        with cols[-1].container(key="lbl_result_instr"):
            st.caption(t("Анық естілетін аспаптар", "Отчётливо слышны", "Clearly audible"))
            heard = [iname(r["label"]) for r in A.get("instr_rows", []) if r["level"] != "weak"][:6]
            if heard:
                chips(heard, "primary")
            else:
                st.caption("—")
            if A.get("clap_tags"):
                st.caption(t("Сөзбен сипаттама (CLAP, болжам)", "Описание словами (CLAP, предположение)",
                             "Described in words (CLAP, a guess)"),
                           help=t("Дыбыс пен мәтінді бір кеңістікке түсіретін CLAP моделі тректі дайын сипаттамалармен "
                                  "салыстырады (арнайы оқытусыз). Пайыз — сол топ ішіндегі ықтималдық.",
                                  "Модель CLAP, переводящая звук и текст в одно пространство, сравнивает трек с готовыми "
                                  "описаниями (без дообучения). Процент — вероятность внутри группы.",
                                  "The CLAP model, which maps audio and text into one space, compares the track with "
                                  "ready-made descriptions (no extra training). The percentage is within each group."))
                chips([f"{t(*tag)} {p:.0%}" for _, tag, p in A["clap_tags"]], "violet")
        st.divider()
        check_summary(A.get("check"))

    tab_names = [t("Спектрограмма", "Спектрограмма", "Spectrogram"),
                 t("Плагиат және ЖИ", "Плагиат и ИИ", "Plagiarism & AI"), t("Жанр", "Жанр", "Genre"),
                 t("Аспаптар", "Инструменты", "Instruments")]
    if has_class:
        tab_names.append(t("Дыбыс класы", "Класс звука", "Sound class"))
    sims = similar_clips(A["genre_emb"]) if "genre_emb" in A else []
    if sims:
        tab_names.append(t("Ұқсас үзінділер", "Похожие фрагменты", "Similar clips"))
    tabs = iter(st.tabs(tab_names))

    # ── спектрограмма ──
    with next(tabs):
        show(fig_wave(y, SR))
        hits = A.get("drums")
        mark = hits is not None and st.toggle(t("Соққыларды белгілеу", "Отметить удары", "Mark hits"),
                                              value=prefs["mark_hits"], key="an_drums")
        spec_fig = fig_spec(log_mel(y, cfg), cfg, "mel", title=f"{name} · {seg_len:.0f} s", h=3.4,
                            w=max(10, min(18, seg_len / 12)), hits=hits if mark else None)
        spec_png = png_bytes(spec_fig)
        show(spec_fig)
        if mark:
            n = len(hits["times"])
            if n:
                st.caption(t(f"{n} соққы белгіленді (секундына ~{n / seg_len:.1f}). Көгілдір үшбұрыштар — соққылар, "
                             "үлкенірегі күштірек. Соққы — дыбыстың кенет басталуы: көбіне барабан мен перкуссия, "
                             "кейде фортепиано не гитараның өткір басталуы.",
                             f"Отмечено ударов: {n} (~{n / seg_len:.1f} в секунду). Бирюзовые треугольники — удары, "
                             "крупнее — сильнее. Удар — резкое начало звука: чаще всего барабаны и перкуссия, "
                             "иногда резкая атака фортепиано или гитары.",
                             f"{n} hits marked (~{n / seg_len:.1f} per second). Teal triangles are hits, bigger means "
                             "stronger. A hit is a sharp sound onset: mostly drums and percussion, sometimes a sharp "
                             "piano or guitar attack."))
            else:
                st.caption(t("Бұл бөлікте айқын соққы табылмады.", "Явных ударов не найдено.",
                             "No clear hits in this part."))

    # ── плагиат және ЖИ ──
    with next(tabs):
        check_tab(A.get("check"))

    # ── жанр ──
    with next(tabs):
        a, b = st.columns([2, 3], gap="large")
        with a:
            votes = np.bincount(P.argmax(1), minlength=len(g.classes))
            st.markdown(t(f"3 секундтық {len(P)} бөліктің {votes[k]}-і «{cname(g.classes[k])}» деп танылды.",
                          f"{votes[k]} из {len(P)} трёхсекундных фрагментов распознаны как «{cname(g.classes[k])}».",
                          f"{votes[k]} of {len(P)} three-second pieces were recognised as “{cname(g.classes[k])}”."))
            if A.get("genre_model") == "EfficientAT":
                st.caption(t("Негізгі жанр моделі — EfficientAT (AudioSet-те алдын ала оқытылған, GTZAN-ға бейімделген): "
                             "validation-да SpecCNN-нен дәлірек. Grad-CAM картасы SpecCNN-нен алынады.",
                             "Основная модель жанров — EfficientAT (предобучена на AudioSet, дообучена на GTZAN): на "
                             "валидации точнее SpecCNN. Карта Grad-CAM строится по SpecCNN.",
                             "The main genre model is EfficientAT (pre-trained on AudioSet, fine-tuned on GTZAN): it is "
                             "more accurate than SpecCNN on validation. The Grad-CAM map comes from SpecCNN."))
            if p[k] < 0.5:
                second = int(np.argsort(-p)[1])
                st.info(t(f"Тректе бірнеше жанрдың белгілері бар: екінші орында — {cname(g.classes[second])} ({p[second]:.0%}).",
                          f"В треке смешаны признаки нескольких жанров: на втором месте — {cname(g.classes[second])} ({p[second]:.0%}).",
                          f"The track mixes several genres: second place is {cname(g.classes[second])} ({p[second]:.0%})."))
        with b:
            show(fig_probs([cname(c_) for c_ in g.classes], p, top=6))
        if len(P) > 1:
            show(fig_timeline([cname(c_) for c_ in g.classes], P, 3.0,
                              t("Жанр уақыт бойынша (әр 3 секунд)", "Жанр во времени (каждые 3 секунды)",
                                "Genre over time (every 3 seconds)"), offset=start))
        with st.expander(t("Модель неге осылай шешті? (Grad-CAM)", "Почему модель так решила? (Grad-CAM)",
                           "Why did the model decide this? (Grad-CAM)")):
            si = (st.slider(t("3 секундтық бөлік", "Трёхсекундный фрагмент", "3-second piece"), 1, len(P),
                            int(np.argmax(P[:, k])) + 1) - 1) if len(P) > 1 else 0
            seg = fix_length(y[si * CLIP_LEN:(si + 1) * CLIP_LEN])
            s, cam, _ = g.explain(seg, target=k)
            t0 = start + si * 3
            show(fig_spec(s, cfg, "mel", cam, t(f"{t0}–{t0 + 3} с · «{cname(g.classes[k])}» шешіміне әсер еткен аймақтар",
                                                f"{t0}–{t0 + 3} с · области, повлиявшие на ответ «{cname(g.classes[k])}»",
                                                f"{t0}–{t0 + 3} s · regions behind the “{cname(g.classes[k])}” answer")))
        with st.expander(t("Төрт архитектураның жауабы (CNN · CRNN · Transformer · EfficientAT)",
                           "Ответ четырёх архитектур (CNN · CRNN · Transformer · EfficientAT)",
                           "Four architectures’ answers (CNN · CRNN · Transformer · EfficientAT)"),
                         icon=":material/hub:"):
            arch_compare_view(y, key)

    # ── аспаптар ──
    with next(tabs):
        if "instr_rows" not in A:
            st.info(t("Аспаптар моделі қосылмаған (`models_instr/` папкасы немесе `torchvision`). ",
                      "Модель инструментов не подключена (папка `models_instr/` или `torchvision`). ",
                      "The instrument model is not available (`models_instr/` folder or `torchvision`). ")
                    + st.session_state.get("tagger_error", ""))
        elif not A["instr_rows"]:
            st.info(t("Бұл бөлікте анық естілетін аспап табылмады.", "Явно звучащих инструментов не найдено.",
                      "No clearly audible instruments were found."))
        else:
            rows = A["instr_rows"]
            a, b = st.columns([3, 2], gap="large")
            with a:
                show(fig_instruments(rows, ilevel))
            with b:
                groups: dict = {}
                for r in rows:
                    if r["level"] != "weak":
                        groups.setdefault(igroup(r["group"]), []).append(iname(r["label"]))
                if groups:
                    st.markdown(f"**{t('Аспаптар топтары', 'Группы инструментов', 'Instrument families')}**")
                    for gname, v in groups.items():
                        st.caption(gname)
                        chips(v)
            if len(A["instr_starts"]) > 1:
                show(fig_instr_timeline(rows, A["instr_P"], A["instr_starts"], offset=start))

    # ── дыбыс класы ──
    if has_class:
        with next(tabs):
            Pc = A["class_seg"]
            a, b = st.columns([2, 3], gap="large")
            with a:
                st.markdown(f"**{cname(c.classes[kc])}**")
                st.caption(cgroup_info(c.classes[kc]))
            with b:
                show(fig_probs([cname(x) for x in c.classes], pc))
            if len(Pc) > 1:
                show(fig_timeline([cname(x) for x in c.classes], Pc, 3.0,
                                  t("Дыбыс класы уақыт бойынша", "Класс звука во времени", "Sound class over time"),
                                  cmap=GOLD_CMAP, offset=start))

    # ── ұқсас үзінділер ──
    if sims:
        with next(tabs):
            st.caption(t("Жанр моделінің ішкі векторлары бойынша GTZAN жинағындағы 40 үзіндінің ішінен ең жақындары.",
                         "Ближайшие из 40 фрагментов GTZAN по внутренним векторам модели жанров.",
                         "The closest of 40 GTZAN clips, measured with the genre model's internal vectors."))
            for i, (col, (f, sim)) in enumerate(zip(st.columns(len(sims)), sims)):
                with col.container(key=f"card_sim{i}"):
                    st.markdown(f"**{cname(f.parent.name)}**")
                    st.progress(float(min(max(sim, 0.0), 1.0)),
                                text=t(f"Ұқсастық {sim:.2f}", f"Сходство {sim:.2f}", f"Similarity {sim:.2f}"))
                    st.audio(str(f))
                    st.caption(f.stem)

    # ── жүктеп алу ──
    stem = Path(name).stem
    cur_lang = lang()
    sound_classes = c.classes if has_class else None

    def make_pdf() -> bytes:
        with use_lang(cur_lang):
            return analysis_pdf(A, name, dur, start, start + seg_len, g.classes, sound_classes, cfg,
                                mark_drums=mark)

    with st.container(key="card_download"):
        eyebrow("Нәтижені жүктеп алу", "Скачать результат", "Download the result")
        d1, d2, d3 = st.columns(3)
        d1.download_button(t("PDF есеп", "Отчёт PDF", "PDF report"), make_pdf, file_name=f"{stem}_report.pdf",
                           mime="application/pdf", type="primary", on_click="ignore", icon=":material/description:",
                           width="stretch")
        d2.download_button(t("Кесте (CSV)", "Таблица (CSV)", "Table (CSV)"),
                           segments_csv(A, g.classes, sound_classes, offset=start),
                           file_name=f"{stem}_segments.csv", mime="text/csv", on_click="ignore",
                           icon=":material/table_view:", width="stretch")
        d3.download_button(t("Спектрограмма (PNG)", "Спектрограмма (PNG)", "Spectrogram (PNG)"), spec_png,
                           file_name=f"{stem}_spectrogram.png", mime="image/png", on_click="ignore",
                           icon=":material/image:", width="stretch")
        st.caption(t("PDF — толық есеп: барлық талдаудың қорытындысы, уақыт бойынша графиктер, плагиат пен ЖИ бөлімі. "
                     "CSV — әр 3 секундтық бөлік бір жол: жанр, дыбыс класы, ЖИ ықтималдығы, аспаптар және "
                     "плагиат (бұл бөлік қай әннің қай секундына сәйкес).",
                     "PDF — полный отчёт: итог всех анализов, графики во времени, раздел о плагиате и ИИ. "
                     "CSV — по строке на каждые 3 секунды: жанр, класс звука, вероятность ИИ, инструменты и "
                     "плагиат (какой песне и какой секунде соответствует фрагмент).",
                     "PDF: the full report with every result, timelines and a plagiarism & AI section. "
                     "CSV: one row per 3 seconds with genre, sound class, AI probability, instruments and "
                     "plagiarism (which song and second the piece matches)."))


def save_history(A: dict, name: str, duration: float, start: float, end: float) -> None:
    user = current_user()
    g, c = genre_clf(), class_clf()
    genre = conf = sound = None
    if "genre_seg" in A:
        p = A["genre_seg"].mean(0)
        genre, conf = g.classes[int(p.argmax())], float(p.max())
    if c is not None and "class_seg" in A:
        sound = c.classes[int(A["class_seg"].mean(0).argmax())]
    instr = [r["label"] for r in A.get("instr_rows", []) if r["level"] != "weak"][:5]
    from src import plagiarism
    check = A.get("check")
    storage.add_analysis(USER_DB, user["username"], name, duration, start, end, genre, conf, sound, instr,
                         plagiarism=plagiarism.summary(check), ai_prob=None if check is None else check.get("ai"))


# ═════════════════════════ Екі тректі салыстыру ═════════════════════════
def analyzed_side(key: str, default: str):
    got = pick_audio(key, ("upload", "clip", "example"), default)
    if not got:
        return None
    y32, sr32, name = got
    if len(y32) < 3 * sr32:
        st.error(t("Аудио тым қысқа: кемінде 3 секунд керек.", "Аудио слишком короткое: нужно хотя бы 3 секунды.",
                   "The audio is too short: at least 3 seconds are needed."))
        return None
    k = (name, len(y32), audio_fingerprint(y32))
    if st.session_state.get(f"{key}_key") != k:
        with st.spinner(t("Талдануда…", "Анализ…", "Analysing…")):
            st.session_state[f"{key}_res"] = analyze(y32, sr32)
        st.session_state[f"{key}_key"] = k
    return y32, sr32, name, st.session_state[f"{key}_res"]


def page_compare():
    st.header(t("Екі тректі салыстыру", "Сравнение двух треков", "Compare two tracks"))
    st.caption(t("Екі музыканы қатар қойып, жанрын, аспаптарын және дыбысының қаншалықты ұқсас екенін көріңіз.",
                 "Поставьте две композиции рядом и посмотрите, насколько похожи их жанр, инструменты и звучание.",
                 "Put two pieces side by side and see how close their genre, instruments and sound are."))
    g = genre_clf()
    if g is None:
        st.warning(t("Жанр моделі жоқ.", "Модели жанров нет.", "There is no genre model."))
        return
    cfg = g.cfg
    left, right = st.columns(2, gap="medium")
    sides = []
    for col, key, default, letter in ((left, "cmpA", "upload", "A"), (right, "cmpB", "clip", "B")):
        with col.container(key=f"card_{key}", height="stretch"):
            eyebrow(f"{letter} трегі", f"Трек {letter}", f"Track {letter}")
            res = analyzed_side(key, default)
            sides.append(res)
            if res:
                y32, sr32, name, A = res
                st.audio(wav_bytes(y32, sr32), format="audio/wav")
                show(fig_spec(log_mel(A["y16"], cfg), cfg, "mel", title=name, h=2.6, w=6))
                p = A["genre_seg"].mean(0)
                k = int(p.argmax())
                st.metric(t("Жанр", "Жанр", "Genre"), cname(g.classes[k]))
                confidence_bar(float(p[k]))
    if not all(sides):
        st.info(t("Салыстыру үшін екі жаққа да аудио таңдаңыз.", "Выберите аудио с обеих сторон.",
                  "Choose audio on both sides to compare."))
        return
    (_, _, name_a, A), (_, _, name_b, B) = sides
    sim = float(A["genre_emb"] @ B["genre_emb"])
    pa, pb = A["genre_seg"].mean(0), B["genre_seg"].mean(0)
    ka, kb = int(pa.argmax()), int(pb.argmax())
    pair = (st.session_state.get("cmpA_key"), st.session_state.get("cmpB_key"))
    if st.session_state.get("cmp_saved") != pair:  # әр жаңа жұп тарихқа бір рет жазылады
        storage.add_comparison(USER_DB, current_user()["username"], name_a, name_b, g.classes[ka], g.classes[kb],
                               float(pa[ka]), float(pb[kb]), sim)
        st.session_state["cmp_saved"] = pair

    # ── негізгі қорытынды: бір ерекшеленген картада ──
    with st.container(key="card_summary"):
        eyebrow("Қорытынды", "Итог", "Summary")
        a, b = st.columns([2, 3], gap="large", vertical_alignment="center")
        with a:
            st.metric(t("Дыбыс ұқсастығы", "Сходство звучания", "Sound similarity"), f"{sim:.2f}",
                      help=t("Жанр моделінің ішкі векторларының косинустық ұқсастығы: 1 — бірдей, 0 — мүлде басқа.",
                             "Косинусное сходство внутренних векторов модели жанров: 1 — одинаковые, 0 — совсем разные.",
                             "Cosine similarity of the genre model's internal vectors: 1 means identical, 0 completely different."))
            st.progress(float(min(max(sim, 0.0), 1.0)),
                        text=t("0 — мүлде басқа · 1 — бірдей", "0 — совсем разные · 1 — одинаковые",
                               "0 — completely different · 1 — identical"))
            if ka == kb:
                st.markdown(t(f"Екі трек те **{cname(g.classes[ka])}** жанрына жатады.",
                              f"Оба трека относятся к жанру **{cname(g.classes[ka])}**.",
                              f"Both tracks are **{cname(g.classes[ka])}**."))
            else:
                st.markdown(t(f"A — **{cname(g.classes[ka])}**, B — **{cname(g.classes[kb])}**.",
                              f"A — **{cname(g.classes[ka])}**, B — **{cname(g.classes[kb])}**.",
                              f"A is **{cname(g.classes[ka])}**, B is **{cname(g.classes[kb])}**."))
            overlap = float(np.minimum(pa, pb).sum())
            st.progress(float(min(max(overlap, 0.0), 1.0)),
                        text=t(f"Жанр ықтималдықтарының ортақ бөлігі: {overlap:.0%}.",
                               f"Общая часть распределений жанров: {overlap:.0%}.",
                               f"Overlap of the genre distributions: {overlap:.0%}."))
        with b:
            show(fig_compare_probs([cname(c) for c in g.classes], pa, pb, f"A · {name_a}", f"B · {name_b}"))

    if A.get("instr_rows") is not None and B.get("instr_rows") is not None:
        st.subheader(t("Аспаптар", "Инструменты", "Instruments"))
        idx = []
        for r in A["instr_rows"] + B["instr_rows"]:
            if r["level"] != "weak" and r["index"] not in [i for i, _ in idx]:
                idx.append((r["index"], r["label"]))
        if idx:
            ma, mb = A["instr_P"].mean(0), B["instr_P"].mean(0)
            st.dataframe(
                [{t("Аспап", "Инструмент", "Instrument"): iname(lbl), "A": float(ma[i]), "B": float(mb[i])}
                 for i, lbl in sorted(idx, key=lambda x: -(ma[x[0]] + mb[x[0]]))],
                column_config={"A": st.column_config.ProgressColumn("A", format="percent", min_value=0, max_value=1),
                               "B": st.column_config.ProgressColumn("B", format="percent", min_value=0, max_value=1)},
                hide_index=True)
        else:
            st.caption(t("Анық естілетін аспап табылмады.", "Явных инструментов не найдено.",
                         "No clearly audible instruments."))

    c = class_clf()
    if c is not None and "class_seg" in A and "class_seg" in B:
        st.subheader(t("Дыбыс класы", "Класс звука", "Sound class"))
        a, _ = st.columns([3, 2])
        with a:
            show(fig_compare_probs([cname(x) for x in c.classes], A["class_seg"].mean(0), B["class_seg"].mean(0),
                                   "A", "B", w=6))


# ═════════════════════════ Плагиат пен ЖИ тексеру ═════════════════════════
def mmss(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 60}:{sec % 60:02d}"


def ai_probability(y32: np.ndarray) -> dict | None:
    """ЖИ детекторы бар болса: тректің ЖИ ықтималдығы (3 с сегменттер бойынша орташа) және әр сегменттің
    ықтималдығы. models_ai/calibration.json бар болса, екеуі де Platt бойынша калибрленеді."""
    from src import calibration
    clf = ai_clf()
    if clf is None or "ai" not in clf.classes:
        return None
    y16 = librosa.resample(y32, orig_sr=32000, target_sr=SR)
    ai = clf.classes.index("ai")
    seg = clf.predict_segments(y16, max_segments=10**6)[:, ai]   # жанр сегменттерімен бірдей
    raw = float(seg.mean())
    ens = ensemble_ai()
    if ens is not None:
        # Негізгі детектор — ансамбль: w · SpecCNN + (1 − w) · EfficientAT (AudioSet + LogReg), w validation-да
        # таңдалған (src/ai_transfer.py). Бұзылуларда ең нашар дәлдік 58 → 93 %; TTA-ның қажеті жоқ.
        p_cnn, p_eff = raw, ens.p_eff(y16)
        return {"p": ens.combine(p_cnn, p_eff), "raw": raw, "p_speccnn": p_cnn, "p_eff": p_eff, "w": ens.w,
                "seg": seg.tolist(), "calibrated": False, "ensemble": True, "tta_p": None, "tta_flag": False}
    # TTA (src/ai_tta.py) негізгі санды өзгертпейді: таза файлда дәлдікті 100 → 98 %-ға түсірді. Ол бөлек тексеру:
    # жылдамдығы қалпына келтірілген нұсқада ЖИ ықтималдығы шектен асса, «жылдамдатылған ЖИ әні болуы мүмкін» ескертуі.
    tta, p_tta = ai_tta_config(), None
    if tta:
        from src import ai_augment
        rates, agg = tta["modes"][tta["chosen"]]
        ps = [raw if r == 1.0 else float(clf.predict_segments(ai_augment.speed(y16, SR, r), 10**6)[:, ai].mean())
              for r in rates]
        p_tta = float(np.mean(ps) if agg == "mean" else np.max(ps))
    out = {"raw": raw, "tta_p": p_tta, "tta_flag": p_tta is not None and raw < 0.5 <= p_tta}
    cal = ai_calibration()
    if cal is None or not cal.get("use", True):     # калибрлеу test-те ECE-ні азайтпаса қолданылмайды
        return {**out, "p": raw, "seg": seg.tolist(), "calibrated": False}
    f = lambda p: calibration.apply_platt(cal["params"], calibration.logit(p))
    return {**out, "p": float(f([raw])[0]), "seg": f(seg).tolist(), "calibrated": True}


@st.cache_resource(show_spinner=False)
def _ensemble_ai(stamp: float):
    from src.ai_transfer import EnsembleAI
    return EnsembleAI()


def ensemble_ai():
    """ЖИ ансамблі (models_ai_transfer/ensemble.json + logreg.npz) бар болса — сол, әйтпесе None (тек SpecCNN)."""
    p, q = ROOT / "models_ai_transfer" / "ensemble.json", ROOT / "models_ai_transfer" / "logreg.npz"
    if not (p.exists() and q.exists()):
        return None
    try:
        return _ensemble_ai(max(p.stat().st_mtime, q.stat().st_mtime))
    except Exception as e:                        # мыс. EfficientAT салмақтары жоқ
        st.session_state["ensemble_error"] = f"{type(e).__name__}: {e}"
        return None


def ai_tta_config() -> dict | None:
    """models_ai/tta.json: validation-да таңдалған TTA нұсқасы (қосымша тексеру үшін); жоқ не «none» болса — None."""
    p = MODEL_AI / "tta.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text(encoding="utf-8"))
    return c if c.get("chosen", "none") != "none" else None


def run_check(y32: np.ndarray, sr: int) -> dict:
    """Плагиат (салыстыру кітапханасынан іздеу) және ЖИ тексеруі. Кітапхана жоқ болса — тек ЖИ."""
    from src import plagiarism
    lib = song_library()
    res = {"match": None, "matches": [], "suspects": [], "similar": [], "library_size": 0, "no_library": lib is None}
    if lib is not None:
        st.write(t("Кітапханадан іздеу (дыбыстық саусақ ізі мен әуен)…", "Поиск по библиотеке (отпечаток и мелодия)…",
                   "Searching the library (fingerprint and melody)…"))
        y22 = librosa.resample(y32, orig_sr=sr, target_sr=matching.SR)
        res.update(matching.check(lib, y22, net_index=melody_index(), n_similar=plagiarism.N_VERIFY))
        net, calib = verifier_bundle()
        st.write(t("Ұқсас әндерді нейрондық желімен тексеру…", "Проверка похожих песен нейросетью…",
                   "Verifying similar songs with a neural network…"))
        plagiarism.assess(lib, y22, res, net, calib)
    st.write(t("ЖИ детекторы…", "Детектор ИИ…", "AI detector…"))
    ai = ai_probability(y32)
    res["ai"] = None if ai is None else ai["p"]
    res["ai_detail"] = ai
    return res


def check_summary(res: dict | None) -> None:
    """«Нәтиже» картасындағы қысқа қорытынды: түпнұсқалық және ЖИ."""
    if res is None:
        return
    a, b = st.columns(2, gap="large")
    with a:
        if res.get("no_library"):
            st.metric(t("Түпнұсқалық", "Оригинальность", "Originality"), "—")
            st.caption(t("Салыстыру кітапханасы жоқ.", "Нет библиотеки для сравнения.", "No comparison library."))
        elif res["match"]:
            # Жазбаның өзі кітапханада бар (Shazam сияқты таныдық). Пайыз — сол әннің өзін есептемей, басқа әндермен.
            name = res["match"]["name"]
            others = [s for s in res["suspects"] if s.get("p_copy") is not None]
            from src.plagiarism import nearest
            other = others[0] if others else nearest(res)
            st.metric(t("Басқа әндерден плагиат ықтималдығы", "Вероятность плагиата с других песен",
                        "Plagiarism probability vs other songs"), "—" if other is None else fmt_p(other["p_copy"]))
            st.badge(t(f"Кітапханада бар: {name}", f"Есть в библиотеке: {name}", f"In the library: {name}"),
                     icon=":material/library_music:", color="blue")
            if others:
                st.badge(t(f"Күдікті: {others[0]['name']}", f"Подозрение: {others[0]['name']}",
                           f"Suspected: {others[0]['name']}"), icon=":material/warning:", color="orange")
            st.caption(t(f"Жүктелген файл — кітапханадағы «{name}» әнінің өзі (не толық көшірмесі). Пайыз сол әннің "
                         f"өзін есептемей, қалған {res['library_size'] - 1} әнмен салыстырып шығарылды.",
                         f"Загруженный файл — сама песня «{name}» из библиотеки (или её полная копия). Процент посчитан "
                         f"без неё, по остальным {res['library_size'] - 1} песням.",
                         f"The upload is the library song “{name}” itself (or a full copy). The percentage excludes it "
                         f"and compares against the other {res['library_size'] - 1} songs."))
        elif res["suspects"]:
            s0 = res["suspects"][0]
            st.metric(t("Плагиат ықтималдығы", "Вероятность плагиата", "Plagiarism probability"),
                      fmt_p(s0['p_copy']) if s0.get("p_copy") is not None
                      else t("Күдікті", "Подозрение", "Suspected"))
            st.badge(s0["name"], icon=":material/warning:", color="orange")
        else:
            from src.plagiarism import nearest
            nb = nearest(res)
            if nb is not None:
                st.metric(t("Плагиат ықтималдығы", "Вероятность плагиата", "Plagiarism probability"), fmt_p(nb["p_copy"]))
                st.badge(t("Түпнұсқа", "Оригинал", "Original"), icon=":material/verified:", color="green")
                st.caption(t(f"Кітапханадағы {res['library_size']} әннің ешқайсысына ұқсамайды. Ең жақыны — "
                             f"«{nb['name']}», бірақ көшірме болу ықтималдығы тек {fmt_p(nb['p_copy'])}.",
                             f"Не похоже ни на одну из {res['library_size']} песен библиотеки. Ближайшая — "
                             f"«{nb['name']}», но вероятность копии лишь {fmt_p(nb['p_copy'])}.",
                             f"Not similar to any of the {res['library_size']} library songs. The closest is "
                             f"“{nb['name']}”, but the copy probability is only {fmt_p(nb['p_copy'])}."))
            else:
                st.metric(t("Түпнұсқалық", "Оригинальность", "Originality"),
                          t("Ұқсас ән жоқ", "Похожих песен нет", "No similar song"))
                st.caption(t(f"Кітапханадағы {res['library_size']} әннің ешқайсысына ұқсамайды.",
                             f"Не похоже ни на одну из {res['library_size']} песен библиотеки.",
                             f"Not similar to any of the {res['library_size']} library songs."))
    with b:
        p = res.get("ai")
        st.metric(t("ЖИ ықтималдығы", "Вероятность ИИ", "AI probability"), "—" if p is None else fmt_p(p))
        if p is None:
            st.caption(t("ЖИ детекторы әлі оқытылмаған.", "Детектор ИИ ещё не обучен.", "The AI detector is not trained yet."))
        elif p >= 0.5:
            st.badge(t("ЖИ жасаған болуы мүмкін", "Возможно, создано ИИ", "Possibly made by AI"),
                     icon=":material/smart_toy:", color="red")
        else:
            st.badge(t("Адам жазғанға ұқсайды", "Похоже на работу человека", "Looks human-made"),
                     icon=":material/person:", color="green")


def warning_box(title: str, notes: list[str]) -> None:
    """Әдіс пен шектеулер туралы ескертулер — жиналмалы бір блокта, негізгі нәтижеден бөлек."""
    with st.expander(title, icon=":material/info:"):
        st.markdown("\n".join(f"- {n}" for n in notes))


def check_tab(res: dict | None) -> None:
    """«Плагиат және ЖИ» қойындысы: толық қорытынды және әуені ұқсас әндер кестесі."""
    if res is None:
        st.info(t("Тректі қайта талдаңыз.", "Проанализируйте трек ещё раз.", "Analyse the track again."))
        return
    if res.get("no_library"):
        st.warning(t("Салыстыру кітапханасы әлі жасалмаған. Әкімші оны мына командамен жасайды: "
                     "`python -m src.matching build`",
                     "Библиотека для сравнения ещё не создана. Администратор создаёт её командой "
                     "`python -m src.matching build`",
                     "The comparison library has not been built yet. An admin builds it with "
                     "`python -m src.matching build`"))
    else:
        m = res["match"]
        if m:
            st.info(t(f"**Бұл ән кітапханада бар: «{m['name']}».** Жүктелген жазба осы әннің {mmss(m['offset_sec'])} "
                      f"секундынан басталатын бөлігімен бірдей ({m['hits']} сәйкес белгі) — яғни сол әннің өзі не "
                      "толық көшірмесі. Төменде ол кітапхананың басқа әндерімен салыстырылды.",
                      f"**Эта песня есть в библиотеке: «{m['name']}».** Запись совпадает с фрагментом этой песни, "
                      f"начиная с {mmss(m['offset_sec'])} ({m['hits']} совпадающих меток) — то есть это сама песня "
                      "или её полная копия. Ниже она сравнена с остальными песнями библиотеки.",
                      f"**This song is in the library: “{m['name']}”.** The upload matches it from "
                      f"{mmss(m['offset_sec'])} onwards ({m['hits']} matching landmarks), so it is the song itself or a "
                      "full copy. Below it is compared with the other library songs."), icon=":material/library_music:")
            dups = [d["name"] for d in res.get("matches", [])[1:]]
            if dups:
                st.caption(t("Кітапханада осы жазба басқа атпен де бар: ", "В библиотеке эта же запись есть и под "
                             "другим именем: ", "The library also holds this recording as: ")
                           + ", ".join(f"«{d}»" for d in dups))
        else:
            st.info(t("Кітапханадағы әндердің ешқайсысымен бірдей жазба табылмады.",
                      "Совпадающей записи в библиотеке не найдено.",
                      "No identical recording was found in the library."))
        if res["suspects"]:
            for s in res["suspects"]:
                tr = s["transpose"]
                key_note = "" if tr == 0 else t(f", {abs(tr)} жартытон {'жоғары' if tr > 0 else 'төмен'}",
                                                f", на {abs(tr)} полутона {'выше' if tr > 0 else 'ниже'}",
                                                f", {abs(tr)} semitone(s) {'higher' if tr > 0 else 'lower'}")
                pc = s.get("p_copy")
                prob = "" if pc is None else t(f" Көшірме болу ықтималдығы — **{fmt_p(pc)}**.",
                                               f" Вероятность копии — **{fmt_p(pc)}**.",
                                               f" Probability of a copy: **{fmt_p(pc)}**.")
                frac = s.get("copied_fraction")
                share = "" if not frac else t(f" Жүктелген тректің **{frac:.0%}**-ының әуені осы әнмен сәйкес.",
                                              f" С этой песней совпадает мелодия **{frac:.0%}** загруженного трека.",
                                              f" **{frac:.0%}** of the uploaded track matches this song's melody.")
                st.warning(t(f"**Плагиатқа күдікті: «{s['name']}».** Жүктелген тректің "
                             f"{mmss(s['query_sec'])}–{mmss(s['query_sec'] + s['span_sec'])} бөлігінің әуені осы әннің "
                             f"{mmss(s['ref_sec'])}–{mmss(s['ref_sec'] + s['span_sec'])} бөлігіне сәйкес{key_note}.",
                             f"**Подозрение на плагиат: «{s['name']}».** Мелодия фрагмента "
                             f"{mmss(s['query_sec'])}–{mmss(s['query_sec'] + s['span_sec'])} совпадает с фрагментом "
                             f"{mmss(s['ref_sec'])}–{mmss(s['ref_sec'] + s['span_sec'])} этой песни{key_note}.",
                             f"**Possible plagiarism: “{s['name']}”.** The melody at "
                             f"{mmss(s['query_sec'])}–{mmss(s['query_sec'] + s['span_sec'])} matches "
                             f"{mmss(s['ref_sec'])}–{mmss(s['ref_sec'] + s['span_sec'])} of this song{key_note}.")
                           + prob + share)
                parts = [c for c in s.get("copied") or [] if c["dur_sec"] >= 8]
                if len(parts) > 1:
                    st.caption(t("Сәйкес бөліктер: ", "Совпадающие фрагменты: ", "Matching parts: ") + " · ".join(
                        f"{mmss(c['query_sec'])}–{mmss(c['query_sec'] + c['dur_sec'])} → "
                        f"{mmss(c['ref_sec'])}–{mmss(c['ref_sec'] + c['dur_sec'])}" for c in parts))
        elif not m:
            st.info(t("Әуені ұқсас ән табылмады.", "Песен с похожей мелодией не найдено.",
                      "No song with a similar melody was found."))
        else:
            st.success(t("**Басқа әндердің ешқайсысына ұқсамайды** — бұл әннің әуені кітапханадағы басқа әндерден "
                         "көшірілмеген.", "**Не похоже ни на одну другую песню** — мелодия не скопирована с других "
                         "песен библиотеки.", "**Not similar to any other song** — the melody is not copied from other "
                         "library songs."))
    if res["ai"] is None:
        st.caption(t("ЖИ детекторы әлі оқытылмаған: оған ЖИ жасаған және адам жазған әндердің деректері керек.",
                     "Детектор ИИ ещё не обучен: нужны данные с песнями ИИ и людей.",
                     "The AI detector is not trained yet: it needs songs made by AI and by people."))
    else:
        p = res["ai"]
        (st.error if p >= 0.5 else st.success)(
            t(f"**{'ЖИ жасаған болуы мүмкін' if p >= 0.5 else 'Адам жазған музыкаға ұқсайды'}** "
              f"(ЖИ ықтималдығы {fmt_p(p)}).",
              f"**{'Возможно, создано ИИ' if p >= 0.5 else 'Похоже на музыку, написанную человеком'}** "
              f"(вероятность ИИ {fmt_p(p)}).",
              f"**{'Possibly made by AI' if p >= 0.5 else 'Looks like human-made music'}** "
              f"(AI probability {fmt_p(p)})."))
        det = res.get("ai_detail") or {}
        if det.get("tta_flag"):
            q = det["tta_p"]
            st.warning(t(f"Жылдамдығы қалпына келтірілген нұсқа ретінде тексергенде ЖИ ықтималдығы {fmt_p(q)}. "
                         "Бұл жылдамдатылған (не баяулатылған) ЖИ әні болуы мүмкін.",
                         f"При проверке с восстановленной скоростью вероятность ИИ {fmt_p(q)}. Возможно, это "
                         "ускоренная (или замедленная) песня ИИ.",
                         f"Checked with the speed restored, the AI probability is {fmt_p(q)}. This may be a sped-up "
                         "(or slowed-down) AI song."), icon=":material/speed:",
                       title=t("Жылдамдық тексеруі", "Проверка скорости", "Speed check"))
        if len(det.get("seg") or []) > 1:
            show(fig_ai_timeline(np.array(det["seg"])))
            st.caption(t("Әр 3 секундтық бөліктің ЖИ ықтималдығы: бордо бағандар — ЖИ-ге ұқсайтын бөліктер.",
                         "Вероятность ИИ для каждого 3-секундного фрагмента: бордовые столбцы — фрагменты, похожие на ИИ.",
                         "AI probability of each 3-second piece: wine-coloured bars are the pieces that look AI-made."))
        rob = MODEL_AI / "robustness.json"
        robust = ai_clf() is not None and "wave_augment" in ai_clf().meta and rob.exists()
        ens = _json(ROOT / "models_ai_transfer" / "ensemble.json") if det.get("ensemble") else None
        if ens:
            tt = {d: v["accuracy"] for d, v in ens["test"].items()}
            worst_d, worst = min(tt.items(), key=lambda x: x[1])
            w = det.get("w", ens["w_speccnn"])
            note = t(f"Детектор — екі модельдің бірігуі: {w:.0%} SpecCNN (нөлден оқытылған) + {1 - w:.0%} EfficientAT "
                     f"(AudioSet-те алдын ала оқытылған; салмақ validation-да таңдалған). Осы тректе: SpecCNN "
                     f"{fmt_p(det['p_speccnn'])}, EfficientAT {fmt_p(det['p_eff'])}. Тестте шу, MP3/AAC, жиілік кесу, "
                     f"тон, жылдамдық және жаңғырықта дәлдігі кемінде {worst:.0%} (ең әлсізі — {worst_d}), таза "
                     f"дыбыста {tt['clean']:.1%}.",
                     f"Детектор — объединение двух моделей: {w:.0%} SpecCNN (с нуля) + {1 - w:.0%} EfficientAT "
                     f"(предобучена на AudioSet; вес выбран на валидации). Для этого трека: SpecCNN {fmt_p(det['p_speccnn'])}, "
                     f"EfficientAT {fmt_p(det['p_eff'])}. На тесте с шумом, MP3/AAC, срезом частот, тоном, скоростью и "
                     f"реверберацией точность не ниже {worst:.0%} (слабее всего — {worst_d}), на чистом звуке {tt['clean']:.1%}.",
                     f"The detector combines two models: {w:.0%} SpecCNN (from scratch) + {1 - w:.0%} EfficientAT "
                     f"(pre-trained on AudioSet; weight chosen on validation). For this track: SpecCNN {fmt_p(det['p_speccnn'])}, "
                     f"EfficientAT {fmt_p(det['p_eff'])}. On test noise, MP3/AAC, low-pass, pitch, speed and reverb its "
                     f"accuracy is at least {worst:.0%} (weakest: {worst_d}); {tt['clean']:.1%} on clean audio.")
        elif robust:
            r = json.loads(rob.read_text(encoding="utf-8"))["results"]
            worst_d, worst = min(((d, v["cnn"]["accuracy"]) for d, v in r.items()), key=lambda x: x[1])
            note = t(f"Детектор шу, MP3/AAC, жиілік кесу, тон мен жылдамдық өзгерген дыбыста да оқытылған: "
                     f"тестте осындай бұзылуларда дәлдігі кемінде {worst:.0%} (ең әлсізі — {worst_d})."
                     + (" Ықтималдық калибрленген." if det.get("calibrated") else ""),
                     f"Детектор обучен и на искажённом звуке (шум, MP3/AAC, срез частот, тон и скорость): "
                     f"на тесте с такими искажениями точность не ниже {worst:.0%} (слабее всего — {worst_d})."
                     + (" Вероятность откалибрована." if det.get("calibrated") else ""),
                     f"The detector was also trained on distorted audio (noise, MP3/AAC, low-pass, pitch and speed): "
                     f"on such test distortions its accuracy is at least {worst:.0%} (weakest: {worst_d})."
                     + (" The probability is calibrated." if det.get("calibrated") else ""))
        else:
            # models_ai_noaug/robustness.json: шу, mp3 64 кбит/с, тон не жылдамдық өзгергенде дәлдік ≈ 50 %
            note = t("ЖИ детекторы тек сапалы, өңделмеген файлда сенімді. Төмен сапалы mp3, микрофон жазбасы, "
                     "тоны не жылдамдығы өзгертілген нұсқа нәтижені бұрмалайды.",
                     "Детектор ИИ надёжен только на качественном необработанном файле. Низкокачественный mp3, запись "
                     "с микрофона, изменённые тон или скорость искажают результат.",
                     "The AI detector is reliable only on a clean, unprocessed file. A low-quality mp3, a microphone "
                     "recording, or a changed pitch or speed distorts the result.")
        notes = [note]
        if det.get("tta_p") is not None:
            notes.append(t(f"Жылдамдық тексеруі (test-time augmentation): трек жылдамдығы қалпына келтіріліп қайта "
                           f"тексеріледі — осы тректе {fmt_p(det['tta_p'])}. Ол негізгі ықтималдықты өзгертпейді: тестте "
                           "жылдамдатылған ЖИ әндерін 58 → 65 %-ға жақсы ұстады, бірақ таза файлда дәлдікті 100 → 98 %-ға "
                           "түсірді, сондықтан тек ескерту береді.",
                           f"Проверка скорости (test-time augmentation): трек перепроверяется с восстановленной скоростью — "
                           f"здесь {fmt_p(det['tta_p'])}. Основную вероятность она не меняет: на тесте ускоренные песни ИИ "
                           "ловятся лучше (58 → 65 %), но на чистых файлах точность падает (100 → 98 %), поэтому только "
                           "предупреждение.",
                           f"Speed check (test-time augmentation): the track is re-checked with its speed restored — "
                           f"{fmt_p(det['tta_p'])} here. It does not change the main probability: on the test it catches "
                           "sped-up AI songs better (58 → 65 %) but lowers clean-file accuracy (100 → 98 %), so it only "
                           "warns."))
        warning_box(t("Ескерту: ЖИ детекторы туралы", "Примечание: о детекторе ИИ", "Note: about the AI detector"),
                    notes + [t("Детектор Suno мен Udio жасаған әндерде (SONICS) оқытылған; басқа генераторлардың әндерінде "
                             "дәлдігі тексерілмеген.",
                             "Детектор обучен на песнях Suno и Udio (SONICS); на песнях других генераторов точность не "
                             "проверялась.",
                             "The detector was trained on Suno and Udio songs (SONICS); its accuracy on other generators "
                             "has not been tested.")])
    if res.get("no_library"):
        return

    st.markdown(f"**{t('Әуені ең ұқсас әндер', 'Самые похожие по мелодии', 'Closest melodies')}**")
    thr = matching.MELODY_THRESHOLD
    score_c = t("Ұқсастық (Qmax)", "Сходство (Qmax)", "Similarity (Qmax)")
    prob_c = t("Көшірме ықтималдығы", "Вероятность копии", "Copy probability")
    frac_c = t("Сәйкес бөлік", "Совпадающая часть", "Matching share")
    has_p = any(s.get("p_copy") is not None for s in res["similar"])
    st.dataframe([{t("Ән", "Песня", "Song"): s["name"],
                   **({prob_c: s.get("p_copy")} if has_p else {}),
                   # бөтен әндерде де кейде ұзын ортақ аккорд тізбегі болады (docs/ablation.md), сондықтан
                   # «сәйкес бөлік» тек күдікті әнге көрсетіледі
                   **({frac_c: s["copied_fraction"] if s in res["suspects"] else None}
                      if "copied_fraction" in s else {}),
                   score_c: s["score"],
                   t("Сәйкес ұзақтық", "Длина совпадения", "Matched length"): f"{s['span_sec']:.0f} " + t('с', 'с', 's'),
                   t("Бұл тректе", "В этом треке", "In this track"):
                       f"{mmss(s['query_sec'])}–{mmss(s['query_sec'] + s['span_sec'])}",
                   t("Сол әнде", "В той песне", "In that song"):
                       f"{mmss(s['ref_sec'])}–{mmss(s['ref_sec'] + s['span_sec'])}"} for s in res["similar"]],
                 hide_index=True,
                 column_config={prob_c: st.column_config.ProgressColumn(
                     prob_c, format="percent", min_value=0, max_value=1,
                     help=t("VerifierNet пен Qmax бойынша калибрленген ықтималдық: 50 %-дан жоғары болса — плагиатқа күдікті.",
                            "Откалиброванная вероятность по VerifierNet и Qmax: выше 50 % — подозрение на плагиат.",
                            "Calibrated probability from VerifierNet and Qmax: above 50 % means possible plagiarism.")),
                     frac_c: st.column_config.ProgressColumn(
                     frac_c, format="percent", min_value=0, max_value=1,
                     help=t("Жүктелген тректің қанша бөлігінің әуені осы әнмен кемінде ≈ 9 секунд қатар сәйкес.",
                            "Какая доля загруженного трека совпадает с этой песней по мелодии (отрезки от ≈ 9 секунд).",
                            "Share of the uploaded track whose melody matches this song for at least ≈ 9 seconds in a row.")),
                     score_c: st.column_config.ProgressColumn(
                     score_c, format="%.0f", min_value=0, max_value=max(60.0, thr * 2),
                     help=t(f"{thr:.0f}-ден жоғары болса — плагиатқа күдікті (≈ 11 секунд қатар келген ұқсас әуен).",
                            f"Выше {thr:.0f} — подозрение на плагиат (≈ 11 секунд подряд похожей мелодии).",
                            f"Above {thr:.0f} means possible plagiarism (≈ 11 seconds of matching melody in a row)."))})
    notes = [t(f"Кітапханада {res['library_size']} ән бар. «Табылмады» тек осы кітапханада ұқсас ән жоқ дегенді білдіреді. "
               "Бұл — техникалық ұқсастық бағасы, плагиат туралы заңдық қорытынды емес.",
               f"В библиотеке {res['library_size']} песен. «Не найдено» означает только, что в этой библиотеке нет "
               "похожей песни. Это техническая оценка сходства, а не юридическое заключение о плагиате.",
               f"The library has {res['library_size']} songs. “Not found” only means there is no similar song in this "
               "library. This is a technical similarity score, not a legal finding of plagiarism.")]
    if res.get("method") == "hybrid":
        notes.append(t(f"Іздеу әдісі — гибрид: нейрондық желі (CNN) әуені ең жақын {matching.NET_SHORTLIST} әнді, "
                       f"классикалық chroma әдісі тағы {matching.SHORTLIST} әнді іріктейді; Qmax соларды секундтарымен тексереді.",
                       f"Метод поиска — гибрид: нейросеть (CNN) отбирает {matching.NET_SHORTLIST} самых близких по мелодии "
                       f"песен, классический chroma-метод — ещё {matching.SHORTLIST}; Qmax проверяет их с точностью до секунд.",
                       f"Search method — hybrid: a neural network (CNN) shortlists the {matching.NET_SHORTLIST} closest "
                       f"melodies and the classical chroma method {matching.SHORTLIST} more; Qmax verifies them to the second."))
    else:
        notes.append(t("Іздеу әдісі — классикалық: chroma белгілері және Qmax.",
                       "Метод поиска — классический: признаки chroma и Qmax.",
                       "Search method — classical: chroma features and Qmax."))
    if res.get("calibrated") == "verifier":
        notes.append(t("Соңғы шешім: VerifierNet (екі әннің ұқсастық матрицасына қарайтын CNN) мен Qmax "
                       "validation деректерінде калибрленген ықтималдыққа біріктіріледі.",
                       "Итоговое решение: VerifierNet (CNN по матрице сходства двух песен) и Qmax объединяются в "
                       "вероятность, откалиброванную на валидационных данных.",
                       "Final decision: VerifierNet (a CNN over the two songs' similarity matrix) and Qmax are combined "
                       "into a probability calibrated on validation data."))
    elif res.get("calibrated") == "qmax":
        notes.append(t("Ықтималдық Qmax-тан калибрлеу арқылы алынған.", "Вероятность получена калибровкой Qmax.",
                       "The probability is calibrated from Qmax."))
    warning_box(t("Ескерту: плагиат тексеруі туралы", "Примечание: о проверке на плагиат", "Note: about the plagiarism check"),
                notes)


# ═════════════════════════ Квиз ═════════════════════════
QUIZ_TITLES = {"instr": ("Аспап", "Инструмент", "Instrument"), "class": ("Класс", "Класс", "Class"),
               "genre": ("Жанр", "Жанр", "Genre")}


def _score(key):
    return st.session_state.setdefault(f"score_{key}", {"me": 0, "n": 0})


def _record(kind: str, question: str, answer: str) -> None:
    ok = answer == question
    sc = _score(kind)
    sc["me"] += int(ok)
    sc["n"] += 1
    user = current_user()
    storage.add_quiz_answer(USER_DB, user["username"], user["display_name"], kind, ok,
                            question=question, answer=answer)


def quiz_item(kind: str, key: str | None) -> str:
    """Квиз сұрағының (немесе жауабының) атауы ағымдағы тілде."""
    if not key:
        return "—"
    if kind == "instr":
        return quiz_instr(key)[0] if key in QUIZ_INSTRUMENTS else key
    return cname(key)


def score_panel():
    """Осы сессиядағы есеп: әр бөлімде неше сұраққа дұрыс жауап бердіңіз."""
    with MetricRow(len(QUIZ_TITLES)) as row:
        for key, title in QUIZ_TITLES.items():
            s = st.session_state.get(f"score_{key}") or {"me": 0, "n": 0}
            row.metric(t(*title) + " · " + t("осы сессия", "эта сессия", "this session"),
                       f"{s['me']} / {s['n']}" if s["n"] else "—",
                       t(f"{s['me'] / s['n']:.0%} дұрыс", f"{s['me'] / s['n']:.0%} верно",
                         f"{s['me'] / s['n']:.0%} correct") if s["n"] else t("әзірге жауап жоқ", "ответов пока нет",
                                                                            "no answers yet"),
                       delta_color="off", delta_arrow="off", border=True)


def quiz_buttons(key: str, answered: bool, guess) -> tuple[bool, bool]:
    with st.container(horizontal=True):
        check = st.button(t("Тексеру", "Проверить", "Check"), type="primary", disabled=answered or guess is None,
                          key=f"check_{key}")
        nxt = st.button(t("Келесі сұрақ", "Следующий вопрос", "Next question"), key=f"next_{key}")
    return check, nxt


def quiz_instrument():
    if not QUIZ_INSTR.exists():
        st.warning(t("Аспап үлгілері табылмады (assets/quiz/instrument).", "Не найдены образцы инструментов.",
                     "Instrument samples are missing."))
        return
    files = sorted(QUIZ_INSTR.glob("*/*.ogg"))
    insts = sorted({f.parent.name for f in files if f.parent.name in QUIZ_INSTRUMENTS})
    ss = st.session_state
    hard = st.toggle(t("Қиын деңгей: барлық аспаптың ішінен таңдау", "Сложный уровень: выбор из всех инструментов",
                       "Hard mode: choose from all instruments"), key="instr_hard")

    def new_q():
        f = random.choice([f for f in files if f.parent.name in insts])
        true = f.parent.name
        opts = random.sample([i for i in insts if i != true], 3) + [true]
        random.shuffle(opts)
        ss.qi = {"file": str(f), "true": true, "opts": opts, "answered": False}

    if "qi" not in ss:
        new_q()
    q = ss.qi
    y, sr = librosa.load(q["file"], sr=22050, mono=True)
    with st.container(key="card_quiz_instr"):
        eyebrow("Сұрақ", "Вопрос", "Question")
        st.markdown(t("Тыңдаңыз да, қай аспап екенін табыңыз.", "Послушайте и угадайте инструмент.",
                      "Listen and name the instrument."))
        st.audio(wav_bytes(y, sr), format="audio/wav")
        opts = insts if hard else q["opts"]
        guess = st.pills(t("Жауабыңыз", "Ваш ответ", "Your answer"), opts,
                         format_func=lambda i: quiz_instr(i)[0], disabled=q["answered"],
                         key=f"gi_{q['file']}_{hard}")
    check, nxt = quiz_buttons("instr", q["answered"], guess)
    if check:
        q.update(answered=True, guess=guess)
        _record("instr", q["true"], guess)
        st.rerun()
    if nxt:
        new_q()
        st.rerun()
    if q["answered"]:
        name, group, _, desc = quiz_instr(q["true"])
        ok = q["guess"] == q["true"]
        (st.success if ok else st.error)(t(f"{verdict(ok)}. Бұл — **{name}** ({group}).",
                                           f"{verdict(ok)}. Это **{name}** ({group}).",
                                           f"{verdict(ok)}. It's the **{name}** ({group})."))
        st.markdown(desc)
        y16 = librosa.resample(y, orig_sr=sr, target_sr=SR)
        show(fig_spec(log_mel(y16, SpecConfig()), SpecConfig(), "mel",
                      title=t(f"{name}: log-mel спектрограмма", f"{name}: log-mel спектрограмма",
                              f"{name}: log-mel spectrogram"), h=2.6))
    st.caption(t("Дыбыстар: Philharmonia Orchestra үлгілері (18 аспап, 135 нота).",
                 "Звуки: сэмплы Philharmonia Orchestra (18 инструментов, 135 нот).",
                 "Sounds: Philharmonia Orchestra samples (18 instruments, 135 notes)."))


def quiz_class():
    c = class_clf()
    if c is None:
        st.warning(t("Класс моделі жоқ.", "Модели классов нет.", "There is no class model."))
        return
    ss = st.session_state

    def new_q():
        ss.qc = {"cls": random.choice(c.classes), "seed": random.randint(0, 10**6), "answered": False}

    if "qc" not in ss:
        new_q()
    q = ss.qc
    y = synth_clip(q["cls"], np.random.default_rng(q["seed"] + 500_000))
    s = c.spec(y)
    hard = st.toggle(t("Қиын деңгей: дыбыссыз, тек спектрограмма бойынша", "Сложный уровень: без звука, только по спектрограмме",
                       "Hard mode: no sound, spectrogram only"), key="class_hard")
    with st.container(key="card_quiz_class"):
        eyebrow("Сұрақ", "Вопрос", "Question")
        show(fig_spec(s, c.cfg, "mel", None, t("Бұл қай класс?", "Какой это класс?", "Which class is it?"), h=2.6))
        if not hard:
            st.audio(wav_bytes(y), format="audio/wav")
        guess = st.pills(t("Жауабыңыз", "Ваш ответ", "Your answer"), c.classes,
                         disabled=q["answered"], format_func=cname, key=f"gc_{q['seed']}")
    check, nxt = quiz_buttons("class", q["answered"], guess)
    if check:
        q.update(answered=True, guess=guess)
        _record("class", q["cls"], guess)
        st.rerun()
    if nxt:
        new_q()
        st.rerun()
    if q["answered"]:
        ok = q["guess"] == q["cls"]
        (st.success if ok else st.error)(
            t(f"{verdict(ok)}. Дұрыс жауап: **{cname(q['cls'])}**.",
              f"{verdict(ok)}. Правильный ответ: **{cname(q['cls'])}**.",
              f"{verdict(ok)}. The answer is **{cname(q['cls'])}**."))
        st.markdown(cgroup_info(q["cls"]))
    st.caption(t("Дыбыстарды синтезатор жасайды, сондықтан әр сұрақ жаңа болады.",
                 "Звуки генерирует синтезатор, поэтому каждый вопрос новый.",
                 "The sounds come from a synthesiser, so every question is new."))


def quiz_genre():
    g = genre_clf()
    if g is None or not QUIZ_GENRE.exists():
        st.warning(t("Жанр моделі немесе жанр үзінділері (assets/quiz/genre) жоқ.",
                     "Нет модели жанров или фрагментов (assets/quiz/genre).",
                     "The genre model or the clips (assets/quiz/genre) are missing."))
        return
    files = sorted(QUIZ_GENRE.glob("*/*.ogg"))
    ss = st.session_state

    def new_q():
        f = random.choice(files)
        ss.qg = {"file": str(f), "cls": f.parent.name, "answered": False}

    if "qg" not in ss:
        new_q()
    q = ss.qg
    y = load_audio(q["file"], sr=SR, clip_len=9 * SR)
    hard = st.toggle(t("Қиын деңгей: дыбыссыз, тек спектрограмма бойынша", "Сложный уровень: без звука, только по спектрограмме",
                       "Hard mode: no sound, spectrogram only"), key="genre_hard")
    with st.container(key="card_quiz_genre"):
        eyebrow("Сұрақ", "Вопрос", "Question")
        show(fig_spec(log_mel(y, g.cfg), g.cfg, "mel", None, t("Бұл қандай жанр?", "Какой это жанр?",
                                                                "Which genre is it?"), h=2.6))
        if not hard:
            st.audio(wav_bytes(y), format="audio/wav")
        guess = st.pills(t("Жауабыңыз", "Ваш ответ", "Your answer"), g.classes,
                         disabled=q["answered"], format_func=cname, key=f"gg_{q['file']}")
    check, nxt = quiz_buttons("genre", q["answered"], guess)
    if check:
        q.update(answered=True, guess=guess)
        _record("genre", q["cls"], guess)
        st.rerun()
    if nxt:
        new_q()
        st.rerun()
    if q["answered"]:
        ok = q["guess"] == q["cls"]
        (st.success if ok else st.error)(
            t(f"{verdict(ok)}. Дұрыс жауап: **{cname(q['cls'])}**.",
              f"{verdict(ok)}. Правильный ответ: **{cname(q['cls'])}**.",
              f"{verdict(ok)}. The answer is **{cname(q['cls'])}**."))
        st.markdown(cinfo(q["cls"]))
    st.caption(t("Үзінділер GTZAN жинағынан алынған: 10 жанр, әрқайсысы 9 секунд.",
                 "Фрагменты взяты из набора GTZAN: 10 жанров, по 9 секунд.",
                 "Clips come from the GTZAN dataset: 10 genres, 9 seconds each."))


def leaderboard_tab():
    kinds = ["all", "instr", "class", "genre"]
    kind = st.segmented_control(t("Бөлім", "Раздел", "Section"), kinds, required=True, default="all",
                                format_func=lambda k: t("Барлығы", "Все", "All") if k == "all" else t(*QUIZ_TITLES[k]),
                                key="lb_kind")
    rows = storage.leaderboard(USER_DB, None if kind == "all" else kind, limit=None)
    if not rows:
        st.info(t("Әзірге ешкім жауап берген жоқ. Бірінші болыңыз!", "Пока никто не отвечал. Будьте первым!",
                  "Nobody has answered yet. Be the first!"))
        return
    me = current_user()["username"]
    mine = next((r for r in rows if r["username"] == me), None)
    with MetricRow(3) as row:
        row.metric(t("Сіздің орныңыз", "Ваше место", "Your place"),
                   f"{mine['rank']} / {len(rows)}" if mine else "—",
                   None if mine else t("әкімші кестеге кірмейді", "админ не участвует", "admins are not ranked")
                   if current_user()["role"] == "admin" else t("әзірге жауап жоқ", "ответов пока нет", "no answers yet"),
                   delta_color="off", delta_arrow="off")
        row.metric(t("Сіздің дұрыс жауаптарыңыз", "Ваши верные ответы", "Your correct answers"),
                   f"{mine['correct']} / {mine['answered']}" if mine else "—",
                   t(f"дәлдік {mine['accuracy']:.0%}", f"точность {mine['accuracy']:.0%}",
                     f"accuracy {mine['accuracy']:.0%}") if mine else None, delta_color="off", delta_arrow="off")
        if mine and mine["rank"] > 1:
            above = rows[mine["rank"] - 2]
            need = above["correct"] - mine["correct"] + 1
            row.metric(t("Келесі орынға дейін", "До следующего места", "To the next place"),
                       t(f"{need} дұрыс жауап", f"{need} верн. ответ.", f"{need} correct"),
                       t(f"{above['rank']}-орын: {above['display_name']}", f"{above['rank']} место: "
                         f"{above['display_name']}", f"place {above['rank']}: {above['display_name']}"),
                       delta_color="off", delta_arrow="off")
        else:
            leader = rows[0]
            row.metric(t("Көшбасшы", "Лидер", "Leader"),
                       t("Сіз!", "Вы!", "You!") if mine else leader["display_name"],
                       t(f"{leader['correct']} дұрыс жауап", f"{leader['correct']} верных ответов",
                         f"{leader['correct']} correct answers"), delta_color="off", delta_arrow="off")
    place_col, name_col = t("Орын", "Место", "Place"), t("Аты", "Имя", "Name")
    ans_col, ok_col = t("Жауап берді", "Ответов", "Answered"), t("Дұрыс", "Верных", "Correct")
    acc_col = t("Дәлдік", "Точность", "Accuracy")
    shown = rows[:20] + ([mine] if mine and mine["rank"] > 20 else [])  # өз орныңыз әрқашан көрінеді
    st.dataframe(
        [{place_col: r["rank"],
          name_col: r["display_name"] + (t(" (сіз)", " (вы)", " (you)") if r["username"] == me else ""),
          ok_col: r["correct"], ans_col: r["answered"], acc_col: r["accuracy"]} for r in shown],
        column_config={place_col: st.column_config.NumberColumn(place_col, width="small"),
                       acc_col: st.column_config.ProgressColumn(acc_col, format="percent", min_value=0, max_value=1)},
        hide_index=True)
    st.caption(t("Орын дұрыс жауаптар санымен анықталады. Саны тең болса, дәлдігі жоғары адам алда тұрады.",
                 "Место определяется числом верных ответов. При равенстве выше тот, у кого точнее ответы.",
                 "Places are decided by the number of correct answers; ties go to the higher accuracy."))


def page_quiz():
    st.header(t("Квиз", "Квиз", "Quiz"))
    st.caption(t("Аспапты, дыбыс класын және жанрды құлақпен (немесе спектрограммаға қарап) табыңыз. "
                 "Әр дұрыс жауап «Рекордтар» кестесіндегі орныңызды көтереді.",
                 "Угадывайте инструмент, класс звука и жанр на слух (или по спектрограмме). "
                 "Каждый верный ответ поднимает вас в таблице «Рекорды».",
                 "Guess the instrument, the sound class and the genre by ear (or from the spectrogram). "
                 "Every correct answer moves you up the leaderboard."))
    score_panel()
    t1, t2, t3, t4 = st.tabs([t(*QUIZ_TITLES["instr"]), t(*QUIZ_TITLES["class"]), t(*QUIZ_TITLES["genre"]),
                              t("Рекордтар", "Рекорды", "Leaderboard")])
    with t1:
        quiz_instrument()
    with t2:
        quiz_class()
    with t3:
        quiz_genre()
    with t4:
        leaderboard_tab()


# ═════════════════════════ Спектрограмма зертханасы ═════════════════════════
def page_lab():
    st.header(t("Спектрограмма зертханасы", "Лаборатория спектрограмм", "Spectrogram lab"))
    st.caption(t("Параметрлерді өзгертіп, уақыт пен жиілік бойынша айқындық қалай өзгеретінін бақылаңыз.",
                 "Меняйте параметры и смотрите, как меняется чёткость по времени и частоте.",
                 "Change the parameters and watch how time and frequency resolution trade off."))
    labels = {"example": t("Мысал трек", "Пример", "Example track"),
              "instr": t("Аспап дыбысы", "Звук инструмента", "Instrument sound"),
              "demo": t("Синтезатор", "Синтезатор", "Synthesiser"),
              "upload": t("Файл жүктеу", "Загрузить файл", "Upload a file")}
    opts = (["example"] if examples() else []) + ["instr", "demo", "upload"]
    controls, result = st.columns([1, 2], gap="large")
    with controls.container(key="card_lab_controls"):
        eyebrow("Аудио", "Аудио", "Audio")
        src = st.segmented_control(t("Аудио көзі", "Источник аудио", "Audio source"), opts, format_func=labels.get,
                                   default=opts[0], required=True, key="lab_src")
        if src == "example":
            path, _ = example_picker("lab_ex")
            y = load_audio(path, sr=SR)
        elif src == "instr":
            insts = sorted(p.name for p in QUIZ_INSTR.iterdir() if p.is_dir()) if QUIZ_INSTR.exists() else []
            if not insts:
                st.info(t("Аспап үлгілері жоқ.", "Нет образцов инструментов.", "No instrument samples."))
                return
            inst = st.selectbox(t("Аспап", "Инструмент", "Instrument"), insts,
                                format_func=lambda i: quiz_instr(i)[0] if i in QUIZ_INSTRUMENTS else i)
            y = load_audio(sorted((QUIZ_INSTR / inst).glob("*.ogg"))[0], sr=SR)
        elif src == "demo":
            cls = st.selectbox(t("Класс", "Класс", "Class"), DEMO_CLASSES, index=2, format_func=cname)
            y = synth_clip(cls, np.random.default_rng(7))
        else:
            up = st.file_uploader(t(f"Аудио, {MAX_UPLOAD_MB} МБ-қа дейін", f"Аудио, до {MAX_UPLOAD_MB} МБ",
                                    f"Audio, up to {MAX_UPLOAD_MB} MB"), type=AUDIO_TYPES)
            if not up:
                return
            try:
                y = fix_length(load_uploaded_audio(up, sr=SR, duration_sec=CLIP_LEN / SR))
            except ValueError as e:
                st.error(t("Файлды оқу мүмкін болмады: ", "Не удалось прочитать файл: ", "Could not read the file: ")
                         + error_text(e))
                return
        st.audio(wav_bytes(y), format="audio/wav")
        st.divider()
        eyebrow("Параметрлер", "Параметры", "Parameters")
        n_fft = st.select_slider(t("n_fft (терезе өлшемі)", "n_fft (размер окна)", "n_fft (window size)"),
                                 [256, 512, 1024, 2048, 4096], 1024)
        hop = st.select_slider(t("hop_length (қадам)", "hop_length (шаг)", "hop_length (step)"),
                               [64, 128, 256, 512, 1024], 256)
        n_mels = st.select_slider("n_mels", [32, 64, 96, 128], 64)
        fmax = st.slider(t("fmax, Гц", "fmax, Гц", "fmax, Hz"), 2000, 8000, 8000, 500)
    cfg = SpecConfig(n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmax=float(fmax))
    win_ms, res_hz, hop_ms, frames = 1000 * n_fft / SR, SR / n_fft, 1000 * hop / SR, 1 + CLIP_LEN // hop
    with result:
        with MetricRow(4) as row:
            row.metric(t("Терезе", "Окно", "Window"), f"{win_ms:.0f} " + t("мс", "мс", "ms"), border=True)
            row.metric(t("Жиілік қадамы", "Шаг по частоте", "Freq. step"), f"{res_hz:.1f} " + t("Гц", "Гц", "Hz"),
                       border=True)
            row.metric(t("Кадр қадамы", "Шаг кадра", "Hop"), f"{hop_ms:.0f} " + t("мс", "мс", "ms"), border=True)
            row.metric(t("Кадрлар", "Кадров", "Frames"), frames, border=True)
        show(fig_spec(log_mel(y, cfg), cfg, "mel", title=t("Log-mel спектрограмма", "Log-mel спектрограмма",
                                                           "Log-mel spectrogram"), h=3.2, w=9))
        show(fig_spec(stft_db(y, cfg), cfg, "hz", title=t("STFT (сызықтық жиілік)", "STFT (линейная частота)",
                                                          "STFT (linear frequency)"), h=2.6, w=9))
        show(fig_wave(y, SR, h=1.3, w=9))
    st.markdown(t(
        f"Терезе ұзақтығы **{win_ms:.0f} мс**, жиілік ажыратымдылығы **{res_hz:.1f} Гц**, кадр қадамы **{hop_ms:.0f} мс**, "
        f"кадр саны **{frames}**.\n\n"
        "`n_fft` үлкейген сайын жиілік дәлірек көрінеді, бірақ уақыт бойынша сурет «жағылады»: барабан соққылары бұлдырайды. "
        "Кішірейсе — керісінше. Бұл *уақыт пен жиілік арасындағы белгісіздік* принципі. "
        "Біздің модель **n_fft=1024, hop=256, n_mels=64** параметрлерін қолданады, яғни кірісі **64 × 188** өлшемді сурет.",
        f"Длина окна **{win_ms:.0f} мс**, разрешение по частоте **{res_hz:.1f} Гц**, шаг кадра **{hop_ms:.0f} мс**, "
        f"кадров **{frames}**.\n\n"
        "Чем больше `n_fft`, тем точнее частота, но картинка «размазывается» по времени: удары барабана расплываются. "
        "Чем меньше — тем наоборот. Это *принцип неопределённости время–частота*. "
        "Наша модель использует **n_fft=1024, hop=256, n_mels=64**, то есть на вход идёт изображение **64 × 188**.",
        f"Window length **{win_ms:.0f} ms**, frequency resolution **{res_hz:.1f} Hz**, hop **{hop_ms:.0f} ms**, "
        f"**{frames}** frames.\n\n"
        "A larger `n_fft` sharpens frequency but smears time: drum hits blur. A smaller one does the opposite. "
        "This is the *time–frequency uncertainty* principle. "
        "Our model uses **n_fft=1024, hop=256, n_mels=64**, so its input is a **64 × 188** image."))


# ═════════════════════════ Талдау тарихы ═════════════════════════
def history_rows(items: list[dict], with_user: bool = False) -> list[dict]:
    rows = []
    for r in items:
        row = {}
        if with_user:
            row[t("Пайдаланушы", "Пользователь", "User")] = r["username"]
        row |= {
            t("Күні", "Дата", "Date"): r["created_at"],
            t("Файл", "Файл", "File"): r["filename"],
            t("Бөлік, с", "Фрагмент, с", "Part, s"): f"{r['start_sec']:.0f}–{r['end_sec']:.0f}",
            t("Жанр", "Жанр", "Genre"): cname(r["genre"]) if r["genre"] else "",
            t("Сенімділік", "Уверенность", "Confidence"): r["genre_conf"],
            t("Дыбыс класы", "Класс звука", "Sound class"): cname(r["sound_class"]) if r["sound_class"] else "",
            t("Аспаптар", "Инструменты", "Instruments"): ", ".join(iname(x) for x in r["instruments"]),
            # бұл екі баған кейін қосылды: бұрынғы талдауларда бос
            t("Түпнұсқалық", "Оригинальность", "Originality"):
                originality_text(r["plagiarism"]) if r.get("plagiarism") else "",
            t("ЖИ ықтималдығы", "Вероятность ИИ", "AI probability"): r.get("ai_prob"),
        }
        rows.append(row)
    return rows


def genre_chart(counts: dict[str, int]) -> None:
    genre, n = t("Жанр", "Жанр", "Genre"), t("Талдау саны", "Количество", "Count")
    data = pd.DataFrame({genre: [cname(g) for g in counts], n: list(counts.values())})
    st.bar_chart(data, x=genre, y=n, horizontal=True, sort=f"-{n}",
                 alt=t("Талдаулардың жанрлар бойынша бөлінуі", "Распределение анализов по жанрам",
                       "Analyses by genre"))


def rows_csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def comparison_rows(items: list[dict], with_user: bool = False) -> list[dict]:
    rows = []
    for r in items:
        row = {t("Пайдаланушы", "Пользователь", "User"): r["username"]} if with_user else {}
        row |= {
            t("Күні", "Дата", "Date"): r["created_at"],
            t("A трегі", "Трек A", "Track A"): r["file_a"],
            t("A жанры", "Жанр A", "Genre A"): cname(r["genre_a"]) if r["genre_a"] else "",
            t("B трегі", "Трек B", "Track B"): r["file_b"],
            t("B жанры", "Жанр B", "Genre B"): cname(r["genre_b"]) if r["genre_b"] else "",
            t("Ұқсастық", "Сходство", "Similarity"): r["similarity"],
        }
        rows.append(row)
    return rows


def comparisons_table(rows: list[dict]) -> None:
    sim = t("Ұқсастық", "Сходство", "Similarity")
    st.dataframe(rows, hide_index=True, column_config={
        sim: st.column_config.ProgressColumn(sim, format="%.2f", min_value=0, max_value=1)})


def analyses_table(rows: list[dict]) -> None:
    conf = t("Сенімділік", "Уверенность", "Confidence")
    ai = t("ЖИ ықтималдығы", "Вероятность ИИ", "AI probability")
    st.dataframe(rows, hide_index=True, column_config={
        conf: st.column_config.ProgressColumn(conf, format="percent", min_value=0, max_value=1),
        ai: st.column_config.ProgressColumn(ai, format="percent", min_value=0, max_value=1)})


def recent_cards(items: list[dict], comps: list[dict]) -> None:
    """Соңғы үш әрекет: күні, түрі, нәтижесі және сол жолдың CSV-ін жүктеу."""
    recent = sorted([("a", r) for r in items] + [("c", r) for r in comps],
                    key=lambda x: x[1]["created_at"], reverse=True)[:3]
    st.subheader(t("Соңғы әрекеттер", "Последние действия", "Recent activity"))
    for i, (col, (kind, r)) in enumerate(zip(st.columns(3), recent)):
        with col.container(key=f"card_recent{i}", height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                if kind == "a":
                    st.badge(t("Талдау", "Анализ", "Analysis"), icon=":material/graphic_eq:", color="primary")
                else:
                    st.badge(t("Салыстыру", "Сравнение", "Comparison"), icon=":material/compare_arrows:",
                             color="orange")
                st.caption(r["created_at"][:16])
            if kind == "a":
                st.markdown(f"**{md_escape(r['filename'])}**")
                if r["genre"]:
                    st.progress(float(r["genre_conf"] or 0), text=cname(r["genre"]) + (
                        f" · {r['genre_conf']:.0%}" if r["genre_conf"] is not None else ""))
                row = history_rows([r])
            else:
                st.markdown(f"**{md_escape(r['file_a'])}** · **{md_escape(r['file_b'])}**")
                st.progress(float(min(max(r["similarity"] or 0, 0), 1)),
                            text=t("Ұқсастық", "Сходство", "Similarity") + f" {r['similarity']:.2f}")
                row = comparison_rows([r])
            st.download_button("CSV", rows_csv(row), file_name=f"musicnet_{kind}_{r['created_at'][:10]}.csv",
                               mime="text/csv", on_click="ignore", icon=":material/download:", type="tertiary",
                               key=f"dl_recent{i}")


def page_history():
    user = current_user()
    st.header(t("Талдау тарихы", "История анализов", "Analysis history"))
    items = storage.list_analyses(USER_DB, user["username"])
    comps = storage.list_comparisons(USER_DB, user["username"])
    if not items and not comps:
        st.info(t("Әзірге тарих бос. Бір тректі талдап немесе екі тректі салыстырып көріңіз.",
                  "История пока пуста. Проанализируйте трек или сравните два трека.",
                  "Your history is empty. Analyse a track or compare two tracks."))
        with st.container(horizontal=True):
            st.page_link(PAGES["analyze"], icon=":material/arrow_forward:")
            st.page_link(PAGES["compare"], icon=":material/arrow_forward:")
        return
    genres = [r["genre"] for r in items if r["genre"]]
    latest = max([r["created_at"] for r in items + comps])
    with MetricRow(4 if genres else 3) as row:
        row.metric(t("Талдаулар", "Анализов", "Analyses"), len(items), border=True)
        row.metric(t("Салыстырулар", "Сравнений", "Comparisons"), len(comps), border=True)
        if genres:
            fav = max(set(genres), key=genres.count)
            row.metric(t("Жиі кездесетін жанр", "Самый частый жанр", "Most frequent genre"), cname(fav), border=True)
        row.metric(t("Соңғы әрекет", "Последнее действие", "Latest activity"), latest[:10], border=True)

    recent_cards(items, comps)
    tab_a, tab_c = st.tabs([t(f"Талдаулар ({len(items)})", f"Анализы ({len(items)})", f"Analyses ({len(items)})"),
                            t(f"Салыстырулар ({len(comps)})", f"Сравнения ({len(comps)})",
                              f"Comparisons ({len(comps)})")])
    with tab_a:
        if items:
            rows = history_rows(items)
            analyses_table(rows)
            if len(set(genres)) > 1:
                genre_chart({g: genres.count(g) for g in set(genres)})
            st.download_button(t("CSV ретінде жүктеу", "Скачать CSV", "Download CSV"), rows_csv(rows),
                               file_name="musicnet_analyses.csv", mime="text/csv", on_click="ignore", key="dl_hist_a")
        else:
            st.caption(t("Әзірге талдау жоқ.", "Анализов пока нет.", "No analyses yet."))
    with tab_c:
        if comps:
            rows = comparison_rows(comps)
            comparisons_table(rows)
            st.download_button(t("CSV ретінде жүктеу", "Скачать CSV", "Download CSV"), rows_csv(rows),
                               file_name="musicnet_comparisons.csv", mime="text/csv", on_click="ignore",
                               key="dl_hist_c")
        else:
            st.caption(t("Әзірге салыстыру жоқ.", "Сравнений пока нет.", "No comparisons yet."))

    with st.popover(t("Тарихты тазалау", "Очистить историю", "Clear history"), icon=":material/delete:"):
        st.markdown(t("Барлық талдау мен салыстыру өшіріледі. Жалғастырасыз ба?",
                      "Все анализы и сравнения будут удалены. Продолжить?",
                      "All analyses and comparisons will be deleted. Continue?"))
        if st.button(t("Иә, өшіру", "Да, удалить", "Yes, delete"), type="primary"):
            storage.clear_analyses(USER_DB, user["username"])
            st.rerun()


# ═════════════════════════ Баптаулар ═════════════════════════
def settings_profile(user: dict) -> None:
    has_photo = storage.get_avatar(USER_DB, user["username"]) is not None
    with st.container(border=True):
        st.markdown(f"**{t('Профиль суреті', 'Фото профиля', 'Profile photo')}**")
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            show_avatar(user, size=96)
            with st.form("avatar_form", border=False, clear_on_submit=True):
                photo = st.file_uploader(t("PNG, JPG немесе WebP, 5 МБ-қа дейін. Сурет шаршы етіп ортасынан кесіледі.",
                                           "PNG, JPG или WebP, до 5 МБ. Фото обрезается до квадрата по центру.",
                                           "PNG, JPG or WebP, up to 5 MB. The photo is cropped to a centred square."),
                                         type=["png", "jpg", "jpeg", "webp"], max_upload_size=5)
                with st.container(horizontal=True):
                    save = st.form_submit_button(t("Суретті сақтау", "Сохранить фото", "Save photo"), type="primary")
                    remove = has_photo and st.form_submit_button(t("Суретті өшіру", "Удалить фото", "Remove photo"))
            if save:
                if photo is None:
                    st.warning(t("Алдымен суретті таңдаңыз.", "Сначала выберите фото.", "Choose a photo first."))
                else:
                    try:
                        storage.set_avatar(USER_DB, user["username"], prepare_avatar(photo.getvalue()))
                    except ValueError as exc:
                        st.error(error_text(exc))
                    else:
                        st.session_state["settings_flash"] = t("Профиль суреті сақталды.", "Фото профиля сохранено.",
                                                               "Profile photo saved.")
                        st.rerun()
            if remove:
                storage.delete_avatar(USER_DB, user["username"])
                st.session_state["settings_flash"] = t("Профиль суреті өшірілді.", "Фото профиля удалено.",
                                                       "Profile photo removed.")
                st.rerun()

    if user["role"] == "admin":
        st.caption(t("Әкімші аккаунтының деректері жүйе деңгейінде басқарылады.",
                     "Данные учётной записи администратора управляются на уровне системы.",
                     "Administrator account details are managed at the system level."))
        return

    current_email = get_email(user["username"], USER_DB) or ""
    if not current_email:
        st.warning(t("Аккаунтыңызға email байланбаған. Құпиясөзді ұмытқан жағдайда қалпына келтіру коды "
                     "email-ге жіберіледі, сондықтан оны төмендегі «Профиль» формасында енгізіңіз.",
                     "К аккаунту не привязан email. Если вы забудете пароль, код восстановления придёт на email, "
                     "поэтому укажите его в форме профиля ниже.",
                     "No email is linked to your account. If you forget your password, the reset code is sent "
                     "by email, so please add it in the profile form below."))
    a, b = st.columns(2, gap="large")
    with a:
        with st.form("profile_form", border=True):
            eyebrow("Жеке деректер", "Личные данные", "Personal details")
            new_name = st.text_input(t("Аты-жөні", "Имя и фамилия", "Full name"), value=user["display_name"])
            new_email = st.text_input("Email", value=current_email,
                                      help=t("Құпиясөзді ұмытсаңыз, қалпына келтіру коды осы мекенжайға келеді.",
                                             "Если забудете пароль, код восстановления придёт на этот адрес.",
                                             "If you forget your password, the reset code is sent here."))
            if st.form_submit_button(t("Сақтау", "Сохранить", "Save"), type="primary"):
                try:
                    name = update_display_name(user["username"], new_name, USER_DB)
                    set_email(user["username"], new_email, USER_DB)
                except ValueError as exc:
                    st.error(error_text(exc))
                else:
                    user["display_name"] = name
                    st.session_state["settings_flash"] = t("Профиль сақталды.", "Профиль сохранён.", "Profile saved.")
                    st.rerun()
    with b:
        with st.form("password_form", border=True, clear_on_submit=True):
            eyebrow("Қауіпсіздік", "Безопасность", "Security")
            old = st.text_input(t("Қазіргі құпиясөз", "Текущий пароль", "Current password"), type="password")
            new = st.text_input(t("Жаңа құпиясөз (кемінде 8 таңба)", "Новый пароль (минимум 8 символов)",
                                  "New password (at least 8 characters)"), type="password")
            again = st.text_input(t("Жаңа құпиясөзді қайталаңыз", "Повторите новый пароль", "Repeat the new password"),
                                  type="password")
            if st.form_submit_button(t("Құпиясөзді өзгерту", "Сменить пароль", "Change password")):
                if new != again:
                    st.error(t("Құпиясөздер сәйкес емес.", "Пароли не совпадают.", "Passwords do not match."))
                else:
                    try:
                        change_password(user["username"], old, new, USER_DB)
                    except TooManyAttempts as exc:
                        st.error(lock_message(exc.seconds, "password"))
                    except WrongSecret as exc:
                        st.error(error_text(exc) + " " + attempts_left(exc.left))
                    except ValueError as exc:
                        st.error(error_text(exc))
                    else:
                        st.success(t("Құпиясөз өзгертілді.", "Пароль изменён.", "Password changed."))


def achievement_list(n_analyses: int, n_comparisons: int, qs: dict) -> list[tuple[str, bool, str]]:
    """(атауы, ашылды ма, қалай ашылады)."""
    return [
        (t("Алғашқы талдау", "Первый анализ", "First analysis"), n_analyses >= 1,
         t("Бір тректі талдаңыз.", "Проанализируйте один трек.", "Analyse one track.")),
        (t("Зерттеуші", "Исследователь", "Explorer"), n_analyses >= 10,
         t("10 тректі талдаңыз.", "Проанализируйте 10 треков.", "Analyse 10 tracks.")),
        (t("Салыстырушы", "Сравнивающий", "Comparer"), n_comparisons >= 1,
         t("Екі тректі салыстырыңыз.", "Сравните два трека.", "Compare two tracks.")),
        (t("Жақсы құлақ", "Хороший слух", "Good ear"), qs["correct"] >= 10,
         t("Квизде 10 дұрыс жауап беріңіз.", "Дайте 10 верных ответов в квизе.", "Get 10 quiz answers right.")),
        (t("Үш бөлім", "Три раздела", "All three"), len(qs["per_kind"]) == 3,
         t("Квиздің үш бөлімінде де жауап беріңіз.", "Ответьте во всех трёх разделах квиза.",
           "Answer in all three quiz sections.")),
        (t("Тұрақты қатысушы", "Постоянный участник", "Regular"), qs["sessions"] >= 5,
         t("Квизден 5 рет өтіңіз.", "Пройдите квиз 5 раз.", "Take the quiz 5 times.")),
        (t("Сарапшы", "Эксперт", "Expert"), qs["correct"] >= 50,
         t("Квизде 50 дұрыс жауап беріңіз.", "Дайте 50 верных ответов в квизе.", "Get 50 quiz answers right.")),
        (t("Көшбасшы", "Лидер", "Leader"), qs["rank"] == 1,
         t("Рекордтар кестесінде бірінші орынға шығыңыз.", "Займите первое место в таблице рекордов.",
           "Reach first place on the leaderboard.")),
    ]


def settings_achievements(user: dict) -> None:
    qs = storage.user_quiz_stats(USER_DB, user["username"])
    n_an = len(storage.list_analyses(USER_DB, user["username"]))
    n_cmp = len(storage.list_comparisons(USER_DB, user["username"]))
    with MetricRow(4) as row:
        row.metric(t("Квиздегі орны", "Место в квизе", "Quiz rank"),
                  f"{qs['rank']} / {qs['players']}" if qs["rank"] else "—", border=True,
                  help=t("Рекордтар кестесі бойынша: алдымен дұрыс жауаптар саны, сосын дәлдік.",
                         "По таблице рекордов: сначала число верных ответов, затем точность.",
                         "By the leaderboard: correct answers first, then accuracy."))
        row.metric(t("Квиз дәлдігі", "Точность в квизе", "Quiz accuracy"),
                  f"{qs['accuracy']:.0%}" if qs["accuracy"] is not None else "—", border=True)
        row.metric(t("Дұрыс жауаптар", "Верных ответов", "Correct answers"), f"{qs['correct']} / {qs['answered']}",
                  border=True)
        row.metric(t("Квизден өтті", "Квиз пройден", "Quiz taken"),
                  t(f"{qs['sessions']} рет", f"{qs['sessions']} раз", f"{qs['sessions']} time{'' if qs['sessions'] == 1 else 's'}"), border=True,
                  help=quiz_session_help())
    if qs["per_kind"]:
        acc = t("Дәлдік", "Точность", "Accuracy")
        st.dataframe([{t("Бөлім", "Раздел", "Section"): t(*QUIZ_TITLES[k]),
                       t("Жауаптар", "Ответов", "Answers"): v["answered"],
                       t("Дұрыс", "Верных", "Correct"): v["correct"], acc: v["correct"] / v["answered"]}
                      for k, v in qs["per_kind"].items()], hide_index=True,
                     column_config={acc: st.column_config.ProgressColumn(acc, format="percent", min_value=0,
                                                                         max_value=1)})

    items = achievement_list(n_an, n_cmp, qs)
    done = sum(ok for _, ok, _ in items)
    st.markdown(f"**{t('Белгілер', 'Значки', 'Badges')}** · "
                + t(f"{len(items)}-нің {done}-і ашылды", f"открыто {done} из {len(items)}",
                    f"{done} of {len(items)} unlocked"))
    with st.container(horizontal=True, gap="small"):
        for name, ok, how in items:
            st.badge(name, icon=":material/check_circle:" if ok else ":material/lock:",
                     color="primary" if ok else "gray", help=how)


def settings_analysis(user: dict) -> None:
    prefs = storage.get_prefs(USER_DB, user["username"])
    st.caption(t("«Музыканы талдау» беті осы мәндермен ашылады. Талдау кезінде оларды бір рет қана өзгертуге болады.",
                 "Страница «Анализ музыки» открывается с этими значениями. Во время анализа их можно поменять разово.",
                 "The “Analyse music” page opens with these values. You can still change them for a single analysis."))
    with st.form("prefs_form", border=True):
        mark = st.toggle(t("Соққыларды белгілеу әдепкіде қосулы", "Отмечать удары по умолчанию",
                           "Mark hits by default"), value=prefs["mark_hits"])
        src = st.segmented_control(
            t("Аудио көзі", "Источник аудио", "Audio source"), ["upload", "example"], default=prefs["audio_source"],
            required=True, format_func=lambda k: t("Файл жүктеу", "Загрузить файл", "Upload a file") if k == "upload"
            else t("Мысал трек", "Пример", "Example track"))
        part = st.segmented_control(
            t("Тректің бөлігін талдағанда әдепкі ұзақтығы", "Длина фрагмента по умолчанию",
              "Default length when analysing a part"), [15, 30, 60], default=prefs["part_len"], required=True,
            format_func=lambda v: f"{v} {t('с', 'с', 's')}")
        if st.form_submit_button(t("Сақтау", "Сохранить", "Save"), type="primary"):
            storage.set_prefs(USER_DB, user["username"], {"mark_hits": bool(mark), "audio_source": src,
                                                          "part_len": int(part)})
            for key in ("an_src", "an_drums"):  # жаңа мәндер талдау бетінде бірден қолданылсын
                st.session_state.pop(key, None)
            st.session_state["settings_flash"] = t("Талдау баптаулары сақталды.", "Настройки анализа сохранены.",
                                                   "Analysis settings saved.")
            st.rerun()


def my_data_zip(user: dict) -> bytes:
    """Пайдаланушының барлық деректері бір ZIP файлда: профиль, талдаулар, салыстырулар, квиз, сурет."""
    name = user["username"]
    profile = storage.get_user(USER_DB, name) or {"username": name, "display_name": user["display_name"]}
    profile |= {"role": user["role"], "analysis_settings": storage.get_prefs(USER_DB, name),
                "exported_at": datetime.now().isoformat(timespec="seconds")}
    quiz = [{t("Күні", "Дата", "Date"): q["created_at"], t("Бөлім", "Раздел", "Section"): t(*QUIZ_TITLES[q["kind"]]),
             t("Сұрақ", "Вопрос", "Question"): quiz_item(q["kind"], q["question"]),
             t("Сіздің жауабыңыз", "Ваш ответ", "Your answer"): quiz_item(q["kind"], q["answer"]),
             t("Нәтиже", "Результат", "Result"): verdict(bool(q["correct"]))}
            for q in storage.list_quiz_answers(USER_DB, name)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("profile.json", json.dumps(profile, ensure_ascii=False, indent=2))
        z.writestr("analyses.csv", rows_csv(history_rows(storage.list_analyses(USER_DB, name))))
        z.writestr("comparisons.csv", rows_csv(comparison_rows(storage.list_comparisons(USER_DB, name))))
        z.writestr("quiz_answers.csv", rows_csv(quiz))
        photo = storage.get_avatar(USER_DB, name)
        if photo:
            z.writestr("avatar.jpg", photo)
    return buf.getvalue()


def settings_data(user: dict) -> None:
    st.markdown(t("Барлық деректеріңіз бір ZIP файлда: профиль, талдау тарихы, салыстырулар, квиз жауаптары "
                  "және профиль суреті. Кестелер Excel-де ашылатын CSV форматында.",
                  "Все ваши данные в одном ZIP-файле: профиль, история анализов, сравнения, ответы в квизе "
                  "и фото профиля. Таблицы — в формате CSV, открываются в Excel.",
                  "All your data in one ZIP file: profile, analysis history, comparisons, quiz answers "
                  "and profile photo. Tables are CSV files that open in Excel."))
    cur = lang()

    def build() -> bytes:  # батырма басылғанда жеке ағында жасалады
        with use_lang(cur):
            return my_data_zip(user)

    st.download_button(t("Деректерімді жүктеу", "Скачать мои данные", "Download my data"), build,
                       file_name=f"musicnet_{user['username']}_{datetime.now():%Y%m%d}.zip",
                       mime="application/zip", type="primary", icon=":material/download:", on_click="ignore")


def settings_account(user: dict) -> None:
    if user["role"] == "admin":  # қойынды әкімшіге көрсетілмейді; бұл тек қосымша сақтық
        return
    st.markdown(t("Аккаунт өшірілгенде профиль, сурет, талдау тарихы, салыстырулар және квиз нәтижелері біржола "
                  "жойылады. Қажет болса, алдымен «Деректер» қойындысынан деректеріңізді жүктеп алыңыз.",
                  "При удалении аккаунта профиль, фото, история анализов, сравнения и результаты квиза удаляются "
                  "навсегда. Если нужно, сначала скачайте данные на вкладке «Данные».",
                  "Deleting the account permanently removes your profile, photo, analysis history, comparisons "
                  "and quiz results. Download your data from the “Data” tab first if you need it."))
    with st.form("delete_account_form", border=True, clear_on_submit=True):
        password = st.text_input(t("Растау үшін құпиясөзіңізді енгізіңіз", "Введите пароль для подтверждения",
                                   "Enter your password to confirm"), type="password")
        sure = st.checkbox(t("Иә, аккаунтымды біржола өшіргім келеді", "Да, я хочу удалить аккаунт навсегда",
                             "Yes, delete my account permanently"))
        go = st.form_submit_button(t("Аккаунтты өшіру", "Удалить аккаунт", "Delete account"),
                                   icon=":material/delete_forever:")
    if go:
        if not sure:
            st.error(t("Өшіруді құсбелгімен растаңыз.", "Подтвердите удаление галочкой.",
                       "Tick the box to confirm."))
        elif authenticate_user(user["username"], password, USER_DB) is None:
            st.error(t("Құпиясөз дұрыс емес.", "Неверный пароль.", "Wrong password."))
        else:
            storage.delete_user(USER_DB, user["username"])
            keep = lang()
            st.session_state.clear()
            st.session_state["lang"] = keep
            st.session_state["login_flash"] = t("Аккаунтыңыз және барлық деректеріңіз өшірілді.",
                                                "Ваш аккаунт и все данные удалены.",
                                                "Your account and all your data have been deleted.")
            st.rerun()


def page_settings():
    user = current_user()
    st.header(t("Баптаулар", "Настройки", "Settings"))
    flash = st.session_state.pop("settings_flash", None)
    if flash:
        st.success(flash)
    with st.container(key="card_profile_head", horizontal=True, vertical_alignment="center", gap="medium"):
        show_avatar(user, size=88)
        with st.container(gap="xxsmall"):
            st.subheader(md_escape(user["display_name"]))
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.badge(role_name(user), color="primary" if user["role"] == "admin" else "gray")
                st.caption(f"{t('Логин', 'Логин', 'Username')}: `{user['username']}`")
        with st.container(width="content"):
            language_picker("_lang_settings", width="content")

    sections = [(t("Профиль", "Профиль", "Profile"), settings_profile),
                (t("Жетістіктер", "Достижения", "Achievements"), settings_achievements),
                (t("Талдау", "Анализ", "Analysis"), settings_analysis),
                (t("Деректер", "Данные", "Data"), settings_data)]
    if user["role"] != "admin":  # әкімші аккаунты жүйе деңгейінде басқарылады, оны сайттан өшіруге болмайды
        sections.append((t("Аккаунт", "Аккаунт", "Account"), settings_account))
    for tab, (_, section) in zip(st.tabs([title for title, _ in sections]), sections):
        with tab:
            section(user)


# ═════════════════════════ Модельді оқыту (әкімші) ═════════════════════════
def available_models() -> dict[str, dict]:
    """Салыстыруға болатын модельдер: ағымдағы екі модель және models_runs/ ішіндегі әр оқыту."""
    out = {}
    for label, d in ((t("Жанр моделі (қазіргі)", "Модель жанров (текущая)", "Genre model (current)"), MODEL_GENRE),
                     (t("Класс моделі (қазіргі)", "Модель классов (текущая)", "Class model (current)"), MODEL_CLASS)):
        if (d / "meta.json").exists():
            out[label] = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir(), reverse=True):
            if (d / "meta.json").exists():
                out[d.name] = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return out


def compare_models_section():
    st.subheader(t("Модель нұсқаларын салыстыру", "Сравнение версий модели", "Compare model versions"))
    st.caption(t("Әр оқыту нәтижесі `models_runs/` папкасына сақталады. Мысалы, бір деректерді аугментациямен және "
                 "аугментациясыз оқытып, нәтижелерін осы жерде қатар қоюға болады.",
                 "Результат каждого обучения сохраняется в `models_runs/`. Например, можно обучить на одних данных "
                 "с аугментацией и без неё и сравнить здесь.",
                 "Every training run is saved to `models_runs/`. For example, train on the same data with and "
                 "without augmentation and compare the results here."))
    models = available_models()
    if not models:
        st.info(t("Салыстыратын модель жоқ.", "Нет моделей для сравнения.", "No models to compare."))
        return
    chosen = st.multiselect(t("Нұсқалар", "Версии", "Versions"), list(models), default=list(models)[:3],
                            key="cmp_models")
    if not chosen:
        return
    yes, no = t("иә", "да", "yes"), t("жоқ", "нет", "no")
    table = []
    for name in chosen:
        m = models[name]
        tm = test_metrics(m) or (None, None, None)
        table.append({
            t("Нұсқа", "Версия", "Version"): name,
            t("Деректер", "Данные", "Data"): Path(m.get("data_dir", "")).name,
            t("Аугментация", "Аугментация", "Augmentation"): yes if m.get("augment") else no,
            t("Эпоха", "Эпох", "Epochs"): m.get("epochs_run"),
            "LR": m.get("lr"),
            t("Параметрлер", "Параметры", "Parameters"): m.get("params"),
            "Test acc": tm[0], "Test macro-F1": tm[1], t("Test acc (3 с)", "Test acc (3 с)", "Test acc (3 s)"): tm[2],
            t("Оқыту, мин", "Обучение, мин", "Training, min"): round(m.get("train_time_sec", 0) / 60, 1),
        })
    st.dataframe(table, hide_index=True, column_config={
        "Test acc": st.column_config.ProgressColumn("Test acc", format="percent", min_value=0, max_value=1),
        "Test macro-F1": st.column_config.NumberColumn("Test macro-F1", format="%.3f")})
    curves = {n: models[n]["history"] for n in chosen if models[n].get("history")}
    if curves:
        show(fig_runs_curves(curves, "val_f1"))
        st.caption(t("Валидациялық macro-F1 эпохалар бойынша.", "Валидационный macro-F1 по эпохам.",
                     "Validation macro-F1 per epoch."))
    same = {tuple(models[n].get("classes", [])) for n in chosen}
    if len(same) == 1 and all(models[n].get("test") for n in chosen):
        classes = models[chosen[0]]["classes"]
        st.dataframe([{t("Класс", "Класс", "Class"): cname(c),
                       **{n: round(models[n]["test"]["track"]["per_class"][c]["f1"], 3) for n in chosen}}
                      for c in classes], hide_index=True)
        st.caption(t("Әр класс бойынша F1 (трек деңгейі, test бөлігі).", "F1 по классам (уровень трека, тест).",
                     "Per-class F1 (track level, test split)."))


def page_train():
    st.header(t("Модельді оқыту", "Обучение модели", "Train the model"))
    DATA_ROOT.mkdir(exist_ok=True)
    # library — салыстыру кітапханасы (класс папкалары жоқ), оқытуға арналмаған
    existing = sorted(p.name for p in DATA_ROOT.iterdir()
                      if p.is_dir() and p.name != "library" and not p.name.startswith("."))
    c1, c2 = st.columns(2, vertical_alignment="bottom")
    with c1:
        if st.button(t("Синтетикалық демо-деректер жасау (5 класс × 100)", "Создать демо-данные (5 классов × 100)",
                       "Generate demo data (5 classes × 100)")):
            with st.spinner(t("Синтездеу…", "Синтез…", "Synthesising…")):
                make_demo_dataset(DATA_ROOT / "demo", per_class=100)
            st.success(t("Дайын: data/demo", "Готово: data/demo", "Done: data/demo"))
            existing = sorted(set(existing + ["demo"]))
    if not existing:
        st.info(t("data/ ішінде жинақ жоқ. Демо-деректер жасаңыз немесе GTZAN-ды data/gtzan деп салыңыз.",
                  "В data/ нет наборов. Создайте демо-данные или положите GTZAN в data/gtzan.",
                  "There are no datasets in data/. Generate demo data or put GTZAN at data/gtzan."))
    else:
        folder = c2.selectbox(t("Деректер папкасы", "Папка с данными", "Data folder"), existing,
                              index=existing.index("gtzan") if "gtzan" in existing else 0)
        target = {"demo": MODEL_CLASS, "ai_detect": MODEL_AI}.get(folder, MODEL_GENRE)
        st.caption(t(f"Нәтиже `{target.name}/` папкасына және `models_runs/` ішіне көшірме ретінде сақталады.",
                     f"Результат сохранится в `{target.name}/` и копией в `models_runs/`.",
                     f"The result goes to `{target.name}/`, with a copy in `models_runs/`."))
        c3, c4, c5, c6 = st.columns(4, vertical_alignment="bottom")
        epochs = c3.slider(t("Эпоха (ең көбі)", "Эпох (максимум)", "Epochs (max)"), 3, 60, 25 if folder != "demo" else 10)
        lr = c4.select_slider("Learning rate", [5e-4, 1e-3, 2e-3, 5e-3], 2e-3)
        batch = c5.select_slider("Batch", [16, 32, 64], 32)
        aug = c6.checkbox(t("Аугментация (SpecAugment)", "Аугментация (SpecAugment)", "Augmentation (SpecAugment)"), True)
        st.caption(t("Ерте тоқтату: валидациялық macro-F1 8 эпоха бойы жақсармаса, оқыту тоқтайды. "
                     "Ноутбукта GTZAN спектрограммаларын алғаш есептеу ~2–5 мин, бір эпоха ~1–3 мин алады.",
                     "Ранняя остановка: если валидационный macro-F1 не растёт 8 эпох, обучение останавливается. "
                     "На ноутбуке первый расчёт спектрограмм GTZAN занимает ~2–5 мин, эпоха ~1–3 мин.",
                     "Early stopping: training stops if validation macro-F1 doesn't improve for 8 epochs. "
                     "On a laptop the first GTZAN spectrogram pass takes ~2–5 min and an epoch ~1–3 min."))
        if st.button(t("Оқытуды бастау", "Начать обучение", "Start training"), type="primary"):
            bar, chart, info_box = st.progress(0.0), st.empty(), st.empty()
            hist = []
            status = st.status(t("Деректер дайындалуда…", "Подготовка данных…", "Preparing data…"))
            try:
                for r in train_iter(str(DATA_ROOT / folder), str(target), epochs, lr, batch, aug,
                                    log=lambda s: status.write(s), runs_dir=str(RUNS_DIR)):
                    if r["stage"] == "loaded":
                        status.update(label=t("Деректер дайын", "Данные готовы", "Data ready"), state="complete")
                        info_box.info(t("Тректер", "Треки", "Tracks") + f" train/val/test: {r['tracks']['train']}/"
                                      f"{r['tracks']['val']}/{r['tracks']['test']} · "
                                      + t("сегменттер", "сегменты", "segments")
                                      + f": {r['n_train']}/{r['n_val']}/{r['n_test']} · "
                                      + t("оқылмаған файлдар", "непрочитанные файлы", "unreadable files")
                                      + f": {len(r['bad'])}")
                    elif r["stage"] == "epoch":
                        hist.append(r)
                        bar.progress(r["epoch"] / r["total_epochs"],
                                     text=t("Эпоха", "Эпоха", "Epoch") + f" {r['epoch']}/{r['total_epochs']}")
                        chart.line_chart({"train_loss": [h["train_loss"] for h in hist],
                                          "val_loss": [h["val_loss"] for h in hist],
                                          "val_macro_F1": [h["val_f1"] for h in hist]})
                    elif r["stage"] == "early_stop":
                        st.info(t(f"Ерте тоқтату: {r['epoch']}-эпохада.", f"Ранняя остановка на {r['epoch']}-й эпохе.",
                                  f"Early stop at epoch {r['epoch']}."))
                    elif r["stage"] == "done":
                        te = r["test"]
                        st.success(t(f"Дайын. Test: трек дәлдігі {te['track']['accuracy']:.1%}, "
                                     f"3 с үзінді дәлдігі {te['segment']['accuracy']:.1%}.",
                                     f"Готово. Test: точность по трекам {te['track']['accuracy']:.1%}, "
                                     f"по 3-секундным фрагментам {te['segment']['accuracy']:.1%}.",
                                     f"Done. Test: track accuracy {te['track']['accuracy']:.1%}, "
                                     f"3-second piece accuracy {te['segment']['accuracy']:.1%}."))
                _load_clf.clear()
                clip_library.clear()
            except ValueError as e:
                st.error(error_text(e))

    st.divider()
    st.subheader(t("Қазіргі модельдердің нәтижелері", "Результаты текущих моделей", "Current model results"))
    which = st.segmented_control(t("Модель", "Модель", "Model"), ["genre", "class"], default="genre", required=True,
                                 format_func=lambda k: t("Жанр моделі", "Модель жанров", "Genre model") if k == "genre"
                                 else t("Класс моделі", "Модель классов", "Class model"), key="train_which")
    c = genre_clf() if which == "genre" else class_clf()
    if c:
        m = c.meta
        tm = test_metrics(m)
        with MetricRow(4 if tm else 1) as row:
            if tm:
                row.metric(t("Test дәлдігі (трек)", "Test точность (трек)", "Test accuracy (track)"), f"{tm[0]:.1%}",
                          border=True)
                row.metric("Test macro-F1", f"{tm[1]:.3f}", border=True)
                row.metric(t("Test дәлдігі (3 с)", "Test точность (3 с)", "Test accuracy (3 s)"), f"{tm[2]:.1%}",
                          border=True)
            row.metric(t("Параметрлер", "Параметры", "Parameters"), f"{m['params']:,}".replace(",", " "), border=True)
        if m.get("history"):
            show(fig_curves(m["history"]))
        if m.get("test"):
            level = st.segmented_control(t("Шатасу матрицасы", "Матрица ошибок", "Confusion matrix"),
                                         ["track", "segment"], default="track", required=True,
                                         format_func=lambda s: t("Трек деңгейі", "Уровень трека", "Track level")
                                         if s == "track" else t("Сегмент (3 с)", "Сегмент (3 с)", "Segment (3 s)"),
                                         key="cm_level")
            x, z = st.columns(2)
            with x:
                show(fig_confusion(m["test"][level]["confusion"], m["classes"], t("Test бөлігі", "Тестовая часть",
                                                                                  "Test split")))
            with z:
                per = m["test"][level]["per_class"]
                st.dataframe([{t("Класс", "Класс", "Class"): cname(cl), "Precision": round(v["precision"], 3),
                               "Recall": round(v["recall"], 3), "F1": round(v["f1"], 3),
                               t("Саны", "Кол-во", "Count"): v["support"]} for cl, v in per.items()], hide_index=True)
    st.divider()
    compare_models_section()
    st.divider()
    st.page_link(PAGES["research"], label=t("Зерттеу нәтижелері: архитектуралар, ЖИ, плагиат, калибрлеу →",
                                            "Результаты исследования: архитектуры, ИИ, плагиат, калибровка →",
                                            "Research results: architectures, AI, plagiarism, calibration →"),
                 icon=":material/science:")


def arch_results() -> dict | None:
    p = RESULTS_DIR / "arch_compare.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def arch_research():
    """Төрт архитектураны бірдей test тректерінде салыстыру (python -m src.arch_compare)."""
    r = arch_results()
    if r is None:
        return
    st.markdown("**" + t("Терең оқыту архитектураларын салыстыру (GTZAN жанры)",
                         "Сравнение архитектур глубокого обучения (жанры GTZAN)",
                         "Deep learning architectures compared (GTZAN genres)") + "**")
    pct = lambda v: st.column_config.ProgressColumn(v, format="percent", min_value=0, max_value=1)
    acc, ms = t("Test дәлдігі (трек)", "Точность на тесте (трек)", "Test accuracy (track)"), \
        t("мс / 30 с трек", "мс / трек 30 с", "ms / 30 s track")
    rows = []
    for k, v in r["models"].items():
        mc = v.get("mcnemar_vs_speccnn")
        rows.append({t("Архитектура", "Архитектура", "Architecture"): v["name"],
                     t("Түрі", "Тип", "Type"): t(*v["family"]), acc: v["test_track_acc"],
                     "macro-F1": round(v["test_macro_f1"], 3),
                     t("Параметр", "Параметры", "Params"): f"{v['params'] / 1e6:.2f} M",
                     ms: round(v["sec_per_track"] * 1000),
                     t("↔ SpecCNN (McNemar p)", "↔ SpecCNN (McNemar p)", "↔ SpecCNN (McNemar p)"):
                         "—" if mc is None else f"{mc['only_this']}/{mc['only_base']} · " + ("p<0.001" if mc['p'] < 0.001 else f"p={mc['p']:.3f}")})
    st.dataframe(rows, hide_index=True, column_config={acc: pct(acc)})
    pr = r.get("probe")
    st.caption(t(f"Бірдей {r['n_test']} test трегі (алғашқы {r['max_sec']:.0f} с). McNemar: «тек осы модель дұрыс / "
                 f"тек SpecCNN дұрыс» тректер саны."
                 + (f" EfficientAT қатырылған (frozen) + LogReg: {pr['mean']:.1%} ± {pr['std']:.1%} ({pr['seeds']} бөлу)." if pr else ""),
                 f"Одни и те же {r['n_test']} тестовых треков (первые {r['max_sec']:.0f} с). McNemar: число треков "
                 "«верно только эта модель / верно только SpecCNN»."
                 + (f" EfficientAT замороженная + LogReg: {pr['mean']:.1%} ± {pr['std']:.1%} ({pr['seeds']} разбиений)." if pr else ""),
                 f"The same {r['n_test']} test tracks (first {r['max_sec']:.0f} s). McNemar: tracks “only this model right / "
                 "only SpecCNN right”."
                 + (f" EfficientAT frozen + LogReg: {pr['mean']:.1%} ± {pr['std']:.1%} ({pr['seeds']} splits)." if pr else "")))
    a, b = st.columns(2)
    for col, f, cap in ((a, "arch_curves.png", t("Валидациядағы трек дәлдігі эпохалар бойынша",
                                                "Точность по трекам на валидации по эпохам",
                                                "Validation track accuracy per epoch")),
                        (b, "arch_confusion.png", t("Шатасу матрицалары (test)", "Матрицы ошибок (тест)",
                                                    "Confusion matrices (test)"))):
        if (RESULTS_DIR / f).exists():
            col.image(str(RESULTS_DIR / f), caption=cap)


def arch_diagram() -> None:
    from src.plots import fig_arch_diagram
    genres = t("10 жанр", "10 жанров", "10 genres")
    log_mel_in = "log-mel\n64 × 188 (3 " + t("с", "с", "s") + ")"
    show(fig_arch_diagram([
        ("SpecCNN", t("CNN, нөлден · 0,58 M", "CNN, с нуля · 0,58 M", "CNN, from scratch · 0.58 M"),
         [log_mel_in, "4 × [Conv 3×3\n+ BN + ReLU] ×2\n+ MaxPool", "Global\nAvg Pool", "Dropout\n+ FC"], genres),
        ("CRNN", t("CNN + GRU (RNN) · 0,42 M", "CNN + GRU (RNN) · 0,42 M", "CNN + GRU (RNN) · 0.42 M"),
         [log_mel_in, "3 × ConvBlock\n+ MaxPool", t("жиілік бойынша\nорташа → 47 қадам", "среднее по частоте\n→ 47 шагов",
                                                  "mean over frequency\n→ 47 steps"), "BiGRU\n2 × 96", "mean ‖ max\n+ FC"], genres),
        ("Transformer", t("Self-attention (AST) · 0,56 M", "Self-attention (AST) · 0,56 M", "Self-attention (AST) · 0.56 M"),
         [log_mel_in, t("16 × 8 патч\n→ 92 токен\n+ CLS + позиция", "патчи 16 × 8\n→ 92 токена\n+ CLS + позиция",
                        "16 × 8 patches\n→ 92 tokens\n+ CLS + position"),
          t("4 × Encoder\n4 бас, d = 128", "4 × Encoder\n4 головы, d = 128", "4 × Encoder\n4 heads, d = 128"),
          "CLS → LayerNorm\n+ FC"], genres),
        ("EfficientAT", t("MobileNetV3 · AudioSet · 4,9 M", "MobileNetV3 · AudioSet · 4,9 M", "MobileNetV3 · AudioSet · 4.9 M"),
         ["mel 128\n10 " + t("с", "с", "s") + " (32 " + t("кГц", "кГц", "kHz") + ")",
          t("MobileNetV3 (mn10)\nAudioSet-те алдын\nала оқытылған", "MobileNetV3 (mn10)\nпредобучена\nна AudioSet",
            "MobileNetV3 (mn10)\npre-trained\non AudioSet"),
          t("960 өлшемді\nвектор", "вектор\n960", "960-dim\nvector"), "Dropout + FC\n(fine-tune)"], genres)]))
    st.caption(t("Алғашқы үшеуі бірдей кіріс алып, GTZAN-да нөлден оқытылды; параметр саны шамалас. EfficientAT AudioSet-тің "
                 "≈ 2 млн үзіндісінде алдын ала оқытылып, GTZAN-ға бейімделді (transfer learning).",
                 "Первые три получают одинаковый вход и обучены на GTZAN с нуля; число параметров сопоставимо. EfficientAT "
                 "предобучена на ≈ 2 млн фрагментов AudioSet и дообучена на GTZAN (перенос обучения).",
                 "The first three take the same input and were trained from scratch on GTZAN with similar parameter counts. "
                 "EfficientAT was pre-trained on ≈ 2 M AudioSet clips and fine-tuned on GTZAN (transfer learning)."))


def _pct_col(v):
    return st.column_config.ProgressColumn(v, format="percent", min_value=0, max_value=1)


def ablation_results() -> dict | None:
    p = RESULTS_DIR / "ablation.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def research_ai(a: dict) -> None:
    """ЖИ детекторы: толқындық аугментация, Grad-CAM, TTA, трансферлік оқыту."""
    pct = _pct_col
    if "ai_robustness" in a:
        st.markdown("**" + t("ЖИ детекторы: толқындық аугментацияға дейін және кейін",
                             "Детектор ИИ: до и после волновой аугментации",
                             "AI detector: before and after waveform augmentation") + "**")
        rows = a["ai_robustness"]
        show(fig_robustness({r["distortion"]: {"LogReg": r["logreg_acc"] or 0.0, "SpecCNN": r["noaug_acc"],
                                               "SpecCNN + aug": r["aug_acc"]} for r in rows},
                            [r["distortion"] for r in rows if r["unseen"]]))
        c_old, c_new = t("Аугментациясыз", "Без аугментации", "No augmentation"), t("Аугментациямен", "С аугментацией",
                                                                                    "With augmentation")
        st.dataframe([{t("Бұзылу", "Искажение", "Distortion"): r["distortion"] + (" *" if r["unseen"] else ""),
                       "LogReg": r["logreg_acc"], c_old: r["noaug_acc"], c_new: r["aug_acc"],
                       "AUC": f"{r['noaug_auc']:.3f} → {r['aug_auc']:.3f}"} for r in rows], hide_index=True,
                     column_config={"LogReg": pct("LogReg"), c_old: pct(c_old), c_new: pct(c_new)})
        st.caption(t("274 тест трегі, трек деңгейіндегі дәлдік. * — оқыту кезінде мүлде болмаған бұзылу.",
                     "274 тестовых трека, точность по трекам. * — искажение, которого не было при обучении.",
                     "274 test tracks, track-level accuracy. * — a distortion never seen in training."))
    if "gradcam" in a:
        st.markdown("**" + t("Grad-CAM: модель қай жиіліктерге қарайды", "Grad-CAM: на какие частоты смотрит модель",
                             "Grad-CAM: which frequencies the model looks at") + "**")
        cam = json.loads((RESULTS_DIR / "gradcam_ai.json").read_text(encoding="utf-8"))
        show(fig_cam_profile(cam["mel_hz"], {d: v["ai"]["profile"] for d, v in cam["models"].items()}, cam["high_hz"]))
        st.caption(t(f"«ЖИ» шешіміне әсер еткен аймақтардың жиілік бойынша үлесі (тест ЖИ тректері). Сұр аймақ — 4 кГц-тен "
                     f"жоғары; біркелкі назар бұл аймаққа {a['gradcam_uniform']:.0%} береді. ",
                     f"Доля областей, повлиявших на ответ «ИИ», по частоте (тестовые треки ИИ). Серая зона — выше 4 кГц; "
                     f"равномерное внимание даёт ей {a['gradcam_uniform']:.0%}. ",
                     f"Share of the regions behind the “AI” answer by frequency (test AI tracks). Grey zone: above 4 kHz; "
                     f"uniform attention gives it {a['gradcam_uniform']:.0%}. ")
                   + " · ".join(f"{d}: {v['ai']:.0%}" for d, v in a["gradcam"].items()))
    research_ai_extra()


def research_ai_extra() -> None:
    """Жылдамдық TTA (models_ai/tta.json) және EfficientAT трансферлік оқыту (results/ai_transfer.json) — бар болса."""
    tta, tr = _json(MODEL_AI / "tta.json"), _json(RESULTS_DIR / "ai_transfer.json")
    dist = t("Бұзылу", "Искажение", "Distortion")
    if tta:
        ch = tta["chosen"]
        st.markdown("**" + t("Тест кезіндегі аугментация (TTA): трек бірнеше жылдамдықта қайта тексеріледі",
                             "Аугментация на тесте (TTA): трек перепроверяется на нескольких скоростях",
                             "Test-time augmentation (TTA): the track is re-checked at several speeds") + "**")
        c0, c1 = t("TTA-сыз", "Без TTA", "No TTA"), f"TTA · {ch}"
        st.dataframe([{dist: d, c0: tta["test"]["none"][d]["accuracy"], c1: tta["test"][ch][d]["accuracy"],
                       "AUC": f"{tta['test']['none'][d]['roc_auc']:.3f} → {tta['test'][ch][d]['roc_auc']:.3f}"}
                      for d in tta["test"]["none"] if not d.startswith("_")], hide_index=True,
                     column_config={c0: _pct_col(c0), c1: _pct_col(c1)})
        st.caption(t(f"Нұсқа ({ch}) validation тректерінде таңдалды; кестеде — test. Ең әлсіз жерді (жылдамдық) жақсартты, "
                     "бірақ таза дыбыста дәлдікті төмендетті. Сондықтан сайтта негізгі ықтималдықты өзгертпейді — тек "
                     "«жылдамдық тексеруі» ескертуін береді.",
                     f"Вариант ({ch}) выбран на валидационных треках; в таблице — тест. Слабое место (скорость) улучшилось, "
                     "но на чистом звуке точность снизилась. Поэтому на сайте основная вероятность не меняется — только "
                     "предупреждение «проверка скорости».",
                     f"The variant ({ch}) was chosen on validation tracks; the table shows test. It improved the weak spot "
                     "(speed) but lowered clean-audio accuracy, so on the site it does not change the main probability — "
                     "it only raises a “speed check” warning."))
    if tr:
        st.markdown("**" + t("Трансферлік оқыту: EfficientAT (AudioSet) ↔ нөлден оқытылған SpecCNN",
                             "Перенос обучения: EfficientAT (AudioSet) ↔ SpecCNN с нуля",
                             "Transfer learning: EfficientAT (AudioSet) ↔ SpecCNN from scratch") + "**")
        rows, ens_col = [], t("Бірігу", "Объединение", "Ensemble")
        for d, r in tr["test"].items():
            row = {dist: d + (" *" if r["unseen"] else ""), "SpecCNN": r["speccnn_accuracy"]}
            if "speccnn_tta_accuracy" in r:
                row["SpecCNN + TTA"] = r["speccnn_tta_accuracy"]
            row["EfficientAT"] = r["accuracy"]
            if "ensemble_accuracy" in r:
                row[ens_col] = r["ensemble_accuracy"]
            row["AUC"] = f"{r['speccnn_auc']:.3f} → {r['roc_auc']:.3f}"
            rows.append(row)
        st.dataframe(rows, hide_index=True,
                     column_config={k: _pct_col(k) for k in ("SpecCNN", "SpecCNN + TTA", "EfficientAT", ens_col)})
        if tr.get("ensemble"):
            e = tr["ensemble"]
            st.caption(t(f"Бірігу (сайттағы детектор): {e['w_speccnn']:.0%} SpecCNN + {1 - e['w_speccnn']:.0%} EfficientAT, "
                         f"салмақ validation-да таңдалды. Test: орташа {e['test_mean_acc']:.1%}, ең нашар {e['test_min_acc']:.1%}.",
                         f"Объединение (детектор на сайте): {e['w_speccnn']:.0%} SpecCNN + {1 - e['w_speccnn']:.0%} EfficientAT, "
                         f"вес выбран на валидации. Тест: среднее {e['test_mean_acc']:.1%}, худшее {e['test_min_acc']:.1%}.",
                         f"Ensemble (the site's detector): {e['w_speccnn']:.0%} SpecCNN + {1 - e['w_speccnn']:.0%} EfficientAT, "
                         f"weight chosen on validation. Test: mean {e['test_mean_acc']:.1%}, worst {e['test_min_acc']:.1%}."))
        s = tr["selected_on_val"]
        st.caption(t(f"Желі қатырылған, үстінде логистикалық регрессия; аугментация ({'бар' if s['augment'] else 'жоқ'}) мен "
                     f"C = {s['C']} validation-да таңдалды. {tr['n_test']} test трегі, * — оқытуда болмаған бұзылу.",
                     f"Сеть заморожена, сверху логистическая регрессия; аугментация ({'да' if s['augment'] else 'нет'}) и "
                     f"C = {s['C']} выбраны на валидации. {tr['n_test']} тестовых треков, * — искажение не из обучения.",
                     f"Frozen network with logistic regression on top; augmentation ({'yes' if s['augment'] else 'no'}) and "
                     f"C = {s['C']} chosen on validation. {tr['n_test']} test tracks, * — distortion not seen in training."))


def research_plagiarism(a: dict) -> None:
    """Плагиат: іздеу әдістері, Covers80, вокал әуені, «сәйкес бөлік»."""
    pct = _pct_col
    if "plagiarism" in a:
        st.markdown("**" + t("Плагиат: әдістерді салыстыру", "Плагиат: сравнение методов", "Plagiarism: methods compared")
                    + "**")
        st.dataframe([{t("Әдіс", "Метод", "Method"): r["method"], "Top-1": r["top1"], "ROC-AUC": round(r["roc_auc"], 3),
                       "TPR": r["tpr"], "FPR": r["fpr"],
                       t("с/сұраныс", "с/запрос", "s/query"): None if r["sec"] is None else round(r["sec"], 2)}
                      for r in a["plagiarism"]], hide_index=True,
                     column_config={"Top-1": pct("Top-1"), "TPR": pct("TPR"), "FPR": pct("FPR")})
        if "plagiarism_covers" in a:
            st.markdown("**" + t("Шынайы каверлер (Covers80)", "Настоящие каверы (Covers80)", "Real covers (Covers80)")
                        + "**")
            st.dataframe([{t("Әдіс", "Метод", "Method"): r["method"], "Top-1": r["top1"], "ROC-AUC": round(r["roc_auc"], 3),
                           "TPR": r["tpr"], "FPR": r["fpr"]} for r in a["plagiarism_covers"]], hide_index=True,
                         column_config={"Top-1": pct("Top-1"), "TPR": pct("TPR"), "FPR": pct("FPR")})
            st.caption(t(f"{a['covers_info']['pairs']} әннің басқа орындаушы жазған нұсқасы: аранжировка, дауыс, аспаптар "
                         "басқа. Модельдер бұл деректерді көрмеген.",
                         f"{a['covers_info']['pairs']} песен в исполнении других артистов: другие аранжировка, голос, "
                         "инструменты. Модели не видели эти данные.",
                         f"{a['covers_info']['pairs']} songs recorded by other artists: different arrangement, voice and "
                         "instruments. The models never saw this data."))
        for mm in a.get("covers_melody", []):
            st.markdown("**" + t("Covers80: вокал әуені (Demucs + YIN) ↔ chroma", "Covers80: мелодия вокала (Demucs + YIN) ↔ chroma",
                                 "Covers80: vocal melody (Demucs + YIN) ↔ chroma") + "**")
            names = {"chroma_qmax": t("chroma → Qmax (барлық аспап)", "chroma → Qmax (все инструменты)",
                                      "chroma → Qmax (all instruments)"),
                     "melody_qmax": t("вокал әуені → Qmax", "мелодия вокала → Qmax", "vocal melody → Qmax"),
                     "fusion_z": t("бірігу (тең салмақ)", "объединение (равные веса)", "fusion (equal weights)")}
            st.dataframe([{t("Әдіс", "Метод", "Method"): name, "Top-1": mm[k]["top1"], "Top-10": mm[k]["top10"],
                           "MRR": round(mm[k]["mrr"], 3)} for k, name in names.items()], hide_index=True,
                         column_config={"Top-1": pct("Top-1"), "Top-10": pct("Top-10")})
            fc = mm.get("significance", {}).get("fusion_vs_chroma")
            span = (t(f"әр әннің ортасындағы {mm['crop_sec'] / 60:.0f} мин", f"средние {mm['crop_sec'] / 60:.0f} мин каждой песни",
                      f"middle {mm['crop_sec'] / 60:.0f} min of each song") if mm.get("crop_sec")
                    else t("бүкіл трек", "весь трек", "full track"))
            st.caption(t(f"80 кавер ↔ 80 түпнұсқа, {span}. Demucs вокалды бөледі, YIN әуен сызығын алады: аранжировка "
                         "өзгерсе де әуен сақталады."
                         + (f" Бірігу ↔ chroma: McNemar p = {fc['mcnemar_p']:.3f}." if fc else ""),
                         f"80 каверов ↔ 80 оригиналов, {span}. Demucs выделяет вокал, YIN — линию мелодии: аранжировка "
                         "меняется, а мелодия остаётся."
                         + (f" Объединение ↔ chroma: McNemar p = {fc['mcnemar_p']:.3f}." if fc else ""),
                         f"80 covers ↔ 80 originals, {span}. Demucs separates the vocals, YIN extracts the melody line: the "
                         "arrangement changes but the melody stays."
                         + (f" Fusion ↔ chroma: McNemar p = {fc['mcnemar_p']:.3f}." if fc else "")))
        if "copied_fraction" in a:
            c = a["copied_fraction"]
            st.caption(t(f"«Сәйкес бөлік»: нағыз көшірмеде орташа {c['pos_mean']:.0%}, кітапханада жоқ әнде орташа "
                         f"{c['neg_mean']:.0%} (95-перцентиль {c['neg_p95']:.0%}).",
                         f"«Совпадающая часть»: у настоящей копии в среднем {c['pos_mean']:.0%}, у песни не из библиотеки "
                         f"в среднем {c['neg_mean']:.0%} (95-й перцентиль {c['neg_p95']:.0%}).",
                         f"“Matching share”: {c['pos_mean']:.0%} on average for a real copy, {c['neg_mean']:.0%} for a "
                         f"song outside the library (95th percentile {c['neg_p95']:.0%})."))


def research_calibration(a: dict) -> None:
    """Ықтималдықты калибрлеу (Platt): ЖИ детекторы мен плагиат."""
    if "ai_calibration" in a or "plag_calibration" in a:
        st.markdown("**" + t("Ықтималдықты калибрлеу", "Калибровка вероятностей", "Probability calibration") + "**")
        x, z = st.columns(2)
        if "ai_calibration" in a:
            c = a["ai_calibration"]
            with x:
                show(fig_reliability({"softmax": c["raw"], "Platt": c["cal"]}, t("ЖИ детекторы", "Детектор ИИ",
                                                                                   "AI detector")))
        if "plag_calibration" in a:
            curves = {}
            for split, c in a["plag_calibration"].items():
                tag = "test" if split == "test" else "Covers80"
                curves[f"Qmax · {tag}"], curves[f"Verifier · {tag}"] = c["qmax"], c["verifier"]
            with z:
                show(fig_reliability(curves, t("Плагиат", "Плагиат", "Plagiarism")))
        st.caption(t("Диагональ — мінсіз калибрлеу: модель 70 % десе, шынымен 70 %. ECE — диагональдан орташа ауытқу "
                     "(аз болған сайын жақсы). Калибрлеу validation бөлігінде оқытылды, графиктер — test бөлігі.",
                     "Диагональ — идеальная калибровка: модель говорит 70 % — и это действительно 70 %. ECE — среднее "
                     "отклонение от диагонали (чем меньше, тем лучше). Калибровка обучена на валидации, графики — тест.",
                     "The diagonal is perfect calibration: when the model says 70 %, it is right 70 % of the time. ECE is "
                     "the mean gap from the diagonal (lower is better). Fitted on validation, plotted on test."))


# ═════════════════════════ Мәтінмен іздеу (CLAP) ═════════════════════════
def page_search():
    from src.clap_search import PRESETS, search
    st.header(t("Мәтінмен іздеу", "Поиск по описанию", "Search by description"))
    st.caption(t("Әннің атауын білмесеңіз, оны сипаттаңыз. CLAP моделі дыбыс пен мәтінді бір кеңістікке түсіреді: "
                 "сипаттамаға ең жақын әндер кітапханадан табылады. Модель ағылшынша оқытылған, сондықтан қазақша не "
                 "орысша сұраныс музыкалық сөздік арқылы ағылшыншаға аударылады. Орындаушының атын жазсаңыз — оның "
                 "әндері және дыбысы соларға ұқсас басқа әндер шығады.",
                 "Не знаете название — опишите песню. Модель CLAP переводит звук и текст в одно пространство и находит "
                 "в библиотеке самые близкие к описанию песни. Модель обучена на английском, поэтому запрос на казахском "
                 "или русском переводится музыкальным словарём. Напишите имя исполнителя — появятся его песни и "
                 "похожие на них по звучанию.",
                 "Don't know the title? Describe the song. The CLAP model maps audio and text into one space and finds "
                 "the library songs closest to your description. It was trained in English, so Kazakh or Russian "
                 "queries are translated with a music dictionary. Type an artist name to get their songs and "
                 "similar-sounding ones."))
    clap, index = clap_model(), clap_index()
    if clap is None or index is None:
        st.info(t("Іздеу индексі әлі жасалмаған: `python -m src.clap_search build`.",
                  "Поисковый индекс ещё не создан: `python -m src.clap_search build`.",
                  "The search index has not been built yet: `python -m src.clap_search build`.")
                + ("  \n" + st.session_state.get("clap_error", "") if clap is None else ""))
        return
    labels = {i: t(*lab) for i, (lab, _) in enumerate(PRESETS)}
    with st.container(key="card_search"):
        pick = st.pills(t("Дайын сұраныстар", "Готовые запросы", "Ready-made queries"), list(labels),
                        format_func=labels.get, key="srch_pick")
        free = st.text_input(t("Не өз сипаттамаңыз, не орындаушы аты (қазақша, орысша не ағылшынша)",
                               "Или своё описание, или имя исполнителя (по-казахски, по-русски или по-английски)",
                               "Or your own description, or an artist name (Kazakh, Russian or English)"),
                             placeholder=t("мысалы: домбырамен айтылған мұңды баяу ән", "например: грустная песня с гитарой",
                                           "e.g. slow dreamy song with female vocals and piano"), key="srch_text")
    query = PRESETS[pick][1] if pick is not None and not free.strip() else ""
    name_hits, described = [], True
    if free.strip():
        from src.kk_query import COVERAGE, coverage, has_cyrillic, is_description, smart_translate, translate
        from src.name_search import find_by_name
        name_hits = find_by_name(index, free)
        described = is_description(free)
        if name_hits and not described:                  # орындаушы не ән атауы: «ninety one», «Бритни Спирс»
            search_by_name(index, free, name_hits)
            return
        if has_cyrillic(free):
            # сөздік сөйлемнің көп бөлігін танымаса ғана NLLB жүктеледі (≈ 1 ГБ жад, бірінші рет ≈ 30–60 с)
            need_nmt = coverage(translate(free)) < COVERAGE
            nmt = nllb_translator() if need_nmt else None
            with st.spinner(t("Аударылуда (NLLB)…", "Перевод (NLLB)…", "Translating (NLLB)…")) if nmt else nullcontext():
                tr = smart_translate(free, nmt)
            if not tr["prompt"]:
                st.warning(t("Сөздер танылмады. Музыкалық сөздермен (мұңды, баяу, домбыра, әйел дауысы, рок…) "
                             "не орындаушының атымен жазып көріңіз.",
                             "Слова не распознаны. Попробуйте музыкальные слова (грустная, медленная, гитара, рок…) "
                             "или имя исполнителя.",
                             "No words recognised. Try music words (sad, slow, dombra, female vocals, rock…) "
                             "or an artist name."))
                return
            query = tr["prompt"]
            how = (t("NLLB нейрондық аудармасы арқылы", "нейросетевым переводом NLLB", "with NLLB neural translation")
                   if tr["method"] == "nllb" else t("музыкалық сөздік арқылы", "музыкальным словарём", "with the music dictionary"))
            st.caption(t(f"Іздеу сұранысы ({how} аударылды): ", f"Запрос (переведён {how}): ", f"Query (translated {how}): ")
                       + f"*{query}*"
                       + (t(" · сөздікте жоқ сөздер: ", " · нет в словаре: ", " · not in the dictionary: ")
                          + ", ".join(tr["unknown"]) if tr["unknown"] and tr["method"] == "dictionary" else "")
                       + (t(" · NLLB түсіріп тастаған сөздер сөздіктен қосылды: ", " · слова, пропущенные NLLB, добавлены "
                            "из словаря: ", " · words NLLB dropped were added from the dictionary: ")
                          + ", ".join(tr["restored"]) if tr.get("restored") else ""))
        else:
            query = free.strip()
    if not query:
        return
    hits = search(index, clap.text([query])[0], k=6)
    st.markdown("**" + t(f"«{query}» — ең жақын {len(hits)} ән", f"«{query}» — {len(hits)} самых близких песен",
                         f"“{query}” — the {len(hits)} closest songs") + "**")
    for name, path, score in hits:
        song_card(name, path, score, lo=-0.1, hi=0.6)
    st.caption(t(f"Ұқсастық — дыбыс пен мәтін векторларының косинусы (CLAP-та әдетте 0,1–0,5). Кітапханада "
                 f"{len(index['names'])} ән бар; модель жалпы сипаттамаларды (көңіл-күй, аспап, темп) жақсы табады, "
                 "ал орындаушыны атымен іздеу үшін оның атын жазыңыз.",
                 f"Сходство — косинус векторов звука и текста (в CLAP обычно 0,1–0,5). В библиотеке "
                 f"{len(index['names'])} песен; модель хорошо находит общие описания (настроение, инструмент, темп), а "
                 "чтобы найти исполнителя, напишите его имя.",
                 f"Similarity is the cosine of the audio and text vectors (usually 0.1–0.5 in CLAP). The library has "
                 f"{len(index['names'])} songs; the model handles general descriptions (mood, instrument, tempo) well; "
                 "to find an artist, type their name."))
    if name_hits:                                         # «love», «happy» — әрі сипаттама, әрі ән атауы
        with st.expander(t(f"Атауында «{free.strip()}» бар әндер ({len(name_hits)})",
                           f"Песни с «{free.strip()}» в названии ({len(name_hits)})",
                           f"Songs with “{free.strip()}” in the title ({len(name_hits)})")):
            for i, _ in name_hits:
                st.markdown("- " + md_escape(song_title(index["names"][i])))


def song_title(stem: str) -> str:
    from src.name_search import display_name
    return display_name(stem)


def song_card(name: str, path: str, score: float, lo: float, hi: float, audio: bool = True) -> None:
    """Кітапхана әнінің карточкасы: атауы, ұқсастық жолағы және ойнатқыш."""
    with st.container(border=True):
        a, b = st.columns([3, 1], vertical_alignment="center")
        a.markdown(f"**{md_escape(song_title(name))}**")
        b.progress(float(min(max((score - lo) / (hi - lo), 0.0), 1.0)),
                   text=t(f"ұқсастық {score:.2f}", f"сходство {score:.2f}", f"similarity {score:.2f}"))
        if audio and Path(path).exists():
            st.audio(path)


def search_by_name(index: dict, query: str, hits: list[tuple[int, float]], show: int = 6) -> None:
    """Орындаушы не ән атауы бойынша табылған әндер + CLAP дыбыс векторлары бойынша оларға ұқсас басқа әндер."""
    from src.name_search import similar_to
    names, paths = index["names"], index["paths"]
    st.markdown("**" + t(f"«{query}» — атауы бойынша табылды: {len(hits)} ән",
                         f"«{query}» — найдено по названию: {len(hits)}",
                         f"“{query}” — found by name: {len(hits)}") + "**")
    for i, _ in hits[:show]:
        with st.container(border=True):
            st.markdown(f"**{md_escape(song_title(names[i]))}**")
            if Path(paths[i]).exists():
                st.audio(paths[i])
    if len(hits) > show:
        st.caption(t("Тағы: ", "Ещё: ", "More: ") + "; ".join(md_escape(song_title(names[i])) for i, _ in hits[show:]))
    sim = similar_to(index, [i for i, _ in hits], k=6)
    st.markdown("**" + t("Дыбысы ұқсас басқа әндер", "Похожие по звучанию песни", "Similar-sounding songs") + "**")
    st.caption(t("Табылған әндердің CLAP дыбыс векторлары орташаланып, оған ең жақын басқа әндер ұсынылады. Модель "
                 "атауға емес, дыбысқа қарайды: көңіл-күйі, аспаптары, вокалы, темпі ұқсас әндер шығады.",
                 "Звуковые векторы CLAP найденных песен усредняются, и предлагаются ближайшие к ним другие песни. "
                 "Модель смотрит на звук, а не на название: похожи настроение, инструменты, вокал, темп.",
                 "The CLAP audio vectors of the found songs are averaged and the nearest other songs are suggested. "
                 "The model looks at the sound, not the title: similar mood, instruments, vocals and tempo."))
    for i, score in sim:
        song_card(names[i], paths[i], score, lo=0.7, hi=1.0)


# ═════════════════════════ Зерттеу нәтижелері (барлығына ашық) ═════════════════════════
def research_metrics(a: dict | None, r: dict | None) -> None:
    """Беттің басындағы төрт негізгі сан: жанр, ЖИ (ең нашар бұзылу), плагиат (синтетикалық тест), Covers80."""
    cols = st.columns(4)
    if r:
        best = max(r["models"].values(), key=lambda v: v["test_track_acc"])
        cols[0].metric(t("Жанр · үздік архитектура", "Жанр · лучшая архитектура", "Genre · best architecture"),
                       f"{best['test_track_acc']:.1%}", best["name"], delta_color="off")
    rob, ens = _json(MODEL_AI / "robustness.json"), _json(ROOT / "models_ai_transfer" / "ensemble.json")
    if rob or ens:
        if ens:                                   # сайттағы детектор — ансамбль
            acc, label = {d: v["accuracy"] for d, v in ens["test"].items()}, "SpecCNN + EfficientAT"
        else:
            acc, label = {d: v["cnn"]["accuracy"] for d, v in rob["results"].items()}, "SpecCNN"
        worst = min(acc, key=acc.get)
        cols[1].metric(t("ЖИ детекторы · ең нашар бұзылу", "Детектор ИИ · худшее искажение", "AI detector · worst distortion"),
                       f"{acc[worst]:.1%}", f"{worst} · {label}", delta_color="off")
    if a and a.get("plagiarism"):
        best = max(a["plagiarism"], key=lambda x: x["top1"])
        cols[2].metric(t("Плагиат · синтетикалық тест", "Плагиат · синтетический тест", "Plagiarism · synthetic test"),
                       f"{best['top1']:.1%}", "top-1", delta_color="off")
    if a and a.get("covers_melody"):
        mm = a["covers_melody"][0]
        cols[3].metric(t("Шынайы каверлер · Covers80", "Настоящие каверы · Covers80", "Real covers · Covers80"),
                       f"{mm['fusion_z']['top1']:.1%}", t(f"chroma {mm['chroma_qmax']['top1']:.0%}-дан",
                                                          f"было {mm['chroma_qmax']['top1']:.0%} (chroma)",
                                                          f"from {mm['chroma_qmax']['top1']:.0%} (chroma)"), delta_color="off")


def page_research():
    st.header(t("Зерттеу нәтижелері", "Результаты исследования", "Research results"))
    st.caption(t("Сайттағы модельдер қалай таңдалып, қалай тексерілді. Барлық сан — модель оқу кезінде көрмеген test "
                 "бөлігінде; модель мен баптауларды таңдау validation бөлігінде жасалды. Толық есеп: `docs/ablation.md`.",
                 "Как выбирались и проверялись модели сайта. Все числа — на тестовой части, которую модели не видели при "
                 "обучении; выбор моделей и настроек — на валидации. Полный отчёт: `docs/ablation.md`.",
                 "How the site's models were chosen and tested. All numbers are on the test split the models never saw in "
                 "training; models and settings were chosen on validation. Full report: `docs/ablation.md`."))
    a, r = ablation_results(), arch_results()
    if a is None and r is None:
        st.info(t("Нәтиже әлі жоқ: `python -m src.arch_compare`, сосын `python -m src.ablation`.",
                  "Результатов пока нет: `python -m src.arch_compare`, затем `python -m src.ablation`.",
                  "No results yet: `python -m src.arch_compare`, then `python -m src.ablation`."))
        return
    research_metrics(a, r)
    tabs = st.tabs([t("Архитектуралар", "Архитектуры", "Architectures"), t("ЖИ детекторы", "Детектор ИИ", "AI detector"),
                    t("Плагиат", "Плагиат", "Plagiarism"), t("Калибрлеу", "Калибровка", "Calibration")])
    with tabs[0]:
        arch_diagram()
        arch_research()
    if a:
        with tabs[1]:
            research_ai(a)
        with tabs[2]:
            research_plagiarism(a)
        with tabs[3]:
            research_calibration(a)


# ═════════════════════════ Әкімші панелі ═════════════════════════
PERIOD_NAMES = {"today": ("Бүгін", "Сегодня", "Today"), "7d": ("7 күн", "7 дней", "7 days"),
                "30d": ("30 күн", "30 дней", "30 days"), "all": ("Барлығы", "Всё время", "All time")}


@st.fragment(run_every="30s")
def admin_live(period: str) -> None:
    """Панельдің «тірі» бөлігі: әр 30 секунд сайын өздігінен жаңарады, бетті қайта жүктеу керек емес."""
    tot, per, online = storage.totals(USER_DB), storage.period_totals(USER_DB, period), storage.online_users(USER_DB)
    pname = t(*PERIOD_NAMES[period]).lower()
    total = lambda n: t(f"барлығы {n}", f"всего {n}", f"{n} in total")  # noqa: E731
    with MetricRow(3) as row:
        row.metric(t("Қазір сайтта", "Сейчас на сайте", "Online now"), len(online),
                   t(f"соңғы {storage.ONLINE_MINUTES} мин", f"за {storage.ONLINE_MINUTES} мин",
                     f"last {storage.ONLINE_MINUTES} min"), delta_color="off", delta_arrow="off",
                   help=t("Соңғы 10 минутта сайтта бірдеңе істеген адамдар.",
                          "Люди, которые что-то делали на сайте за последние 10 минут.",
                          "People who did something on the site in the last 10 minutes."))
        row.metric(t("Кірулер", "Входы", "Sign-ins"), per["logins"], pname, delta_color="off", delta_arrow="off")
        row.metric(t("Жаңа пайдаланушылар", "Новые пользователи", "New users"), per["users"],
                   total(tot["users"]), delta_color="off", delta_arrow="off")
    with MetricRow(3) as row:
        for label, key in ((t("Талдаулар", "Анализы", "Analyses"), "analyses"),
                           (t("Салыстырулар", "Сравнения", "Comparisons"), "comparisons"),
                           (t("Квиз жауаптары", "Ответы в квизе", "Quiz answers"), "quiz_answers")):
            row.metric(label, per[key], total(tot[key]), delta_color="off", delta_arrow="off")

    if online:
        people = " ".join(
            f":{'primary' if p['role'] == 'admin' else 'green'}-badge[:material/"
            f"{'shield_person' if p['role'] == 'admin' else 'person'}: {md_escape(p['display_name'])} · "
            f"{p['last_seen'][11:16]}]" for p in online)
        st.markdown(f"{t('Қазір сайтта', 'Сейчас на сайте', 'Online now')}: {people}")

    buckets, series = storage.activity_series(USER_DB, period)
    if any(sum(v) for v in series.values()):
        names = {"logins": t("Кірулер", "Входы", "Sign-ins"), "users": t("Тіркелулер", "Регистрации", "Sign-ups"),
                 "analyses": t("Талдаулар", "Анализы", "Analyses"),
                 "comparisons": t("Салыстырулар", "Сравнения", "Comparisons"),
                 "quiz_answers": t("Квиз жауаптары", "Ответы в квизе", "Quiz answers")}
        when = t("Сағат", "Час", "Hour") if period == "today" else t("Күн", "День", "Day")
        what, count = t("Көрсеткіш", "Показатель", "Metric"), t("Саны", "Количество", "Count")
        if period == "today":
            labels = buckets
        else:  # «16.11» түрі; бір жылдан ұзақ кезеңде жылы да жазылады
            fmt = "%d.%m.%y" if len(buckets) > 366 else "%d.%m"
            labels = [datetime.fromisoformat(b).strftime(fmt) for b in buckets]
        data = pd.DataFrame([{when: lab, what: names[k], count: v[i]}
                             for k, v in series.items() for i, lab in enumerate(labels)])
        chart = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=28)).encode(
            x=alt.X(f"{when}:O", sort=labels, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y(f"{count}:Q", axis=alt.Axis(tickMinStep=1, format="d")),
            color=alt.Color(f"{what}:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[when, what, count])
        st.altair_chart(chart, alt=t("Белсенділік уақыт бойынша", "Активность во времени", "Activity over time"))
    else:
        st.caption(t("Бұл кезеңде белсенділік болмады.", "За этот период активности не было.",
                     "No activity in this period."))
    st.caption(t(f"Әр 30 секунд сайын өздігінен жаңарады · соңғы жаңарту {datetime.now():%H:%M:%S}",
                 f"Обновляется автоматически каждые 30 секунд · последнее обновление {datetime.now():%H:%M:%S}",
                 f"Refreshes automatically every 30 seconds · last update {datetime.now():%H:%M:%S}"))


ACTION_NAMES = {"signup": ("Тіркелді", "Регистрация", "Signed up"), "login": ("Жүйеге кірді", "Вход", "Signed in"),
                "analysis": ("Талдау", "Анализ", "Analysis"), "comparison": ("Салыстыру", "Сравнение", "Comparison"),
                "quiz": ("Квиз", "Квиз", "Quiz")}


def quiz_session_help() -> str:
    gap = storage.QUIZ_SESSION_GAP
    return t(f"Арасында {gap} минуттан көп үзіліс жоқ жауаптар квизден бір рет өту деп саналады.",
             f"Ответы без перерыва дольше {gap} минут считаются одним прохождением квиза.",
             f"Answers without a break longer than {gap} minutes count as one go at the quiz.")


def person(name: str, login: str, admin: bool = False) -> str:
    """«Аты (логин)»; аты логинмен бірдей болса, бір рет жазылады."""
    label = name if name.strip().lower() == login.lower() else f"{name} ({login})"
    return label + (" · " + t("әкімші", "админ", "admin") if admin else "")


def attempt_duration(a: dict) -> str:
    if a["answered"] == 1:
        return "—"
    sec = (datetime.fromisoformat(a["ended"]) - datetime.fromisoformat(a["started"])).total_seconds()
    return "< 1 " + t("мин", "мин", "min") if sec < 60 else f"{round(sec / 60)} " + t("мин", "мин", "min")


def with_verdict_colors(rows: list[dict], col: str):
    """«Дұрыс» жасыл, «Қате» қызыл түспен."""
    good = verdict(True)
    return pd.DataFrame(rows).style.map(
        lambda v: f"color: {'#2F6B45' if v == good else '#8C2F39'}; font-weight: 600", subset=[col])


def admin_quiz_tab(period: str) -> None:
    sec_c, user_c, res_c = t("Бөлім", "Раздел", "Section"), t("Пайдаланушы", "Пользователь", "User"), \
        t("Нәтиже", "Результат", "Result")
    q_c, a_c = t("Сұрақ", "Вопрос", "Question"), t("Жауабы", "Ответ", "Answer")
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        kind = st.segmented_control(sec_c, ["all", *QUIZ_TITLES], default="all", required=True, key="adm_quiz_kind",
                                    format_func=lambda k: t("Барлығы", "Все", "All") if k == "all"
                                    else t(*QUIZ_TITLES[k]))
        attempts = storage.quiz_attempts(USER_DB, period, None if kind == "all" else kind)
        people = {a["username"]: person(a["display_name"], a["username"], a["is_admin"]) for a in attempts}
        who = st.selectbox(user_c, ["", *sorted(people, key=str.lower)], key="adm_quiz_user", width=300,
                           format_func=lambda n: t("Барлығы", "Все", "All") if not n else people[n])
    if who:
        attempts = [a for a in attempts if a["username"] == who]
    if not attempts:
        st.caption(t("Бұл кезеңде квиз жауаптары жоқ.", "За этот период ответов в квизе нет.",
                     "No quiz answers in this period."))
        return

    answered, correct = sum(a["answered"] for a in attempts), sum(a["correct"] for a in attempts)
    st.caption(t(f"Өтулер: {len(attempts)} · жауаптар: {answered} · орташа нәтиже: {correct / answered:.0%}",
                 f"Прохождений: {len(attempts)} · ответов: {answered} · средний результат: {correct / answered:.0%}",
                 f"Attempts: {len(attempts)} · answers: {answered} · average score: {correct / answered:.0%}"))
    start_c, dur_c = t("Басталуы", "Начало", "Started"), t("Ұзақтығы", "Длительность", "Duration")
    ok_c, ans_c = t("Дұрыс", "Верных", "Correct"), t("Жауап", "Ответов", "Answers")
    event = st.dataframe(
        [{start_c: a["started"][:16], user_c: people[a["username"]], dur_c: attempt_duration(a),
          sec_c: ", ".join(t(*QUIZ_TITLES[k]) for k in a["kinds"]), ans_c: a["answered"], ok_c: a["correct"],
          res_c: a["correct"] / a["answered"]} for a in attempts],
        hide_index=True, on_select="rerun", selection_mode="single-row", key="adm_quiz_attempts",
        column_config={res_c: st.column_config.ProgressColumn(res_c, format="percent", min_value=0, max_value=1)})
    picked = event.selection.rows
    if picked and picked[0] < len(attempts):
        a = attempts[picked[0]]
        st.markdown(f"**{people[a['username']]}** · {a['started'][:16]}")
        when_c = t("Уақыты", "Время", "Time")
        st.dataframe(with_verdict_colors(
            [{when_c: x["created_at"][11:16], sec_c: t(*QUIZ_TITLES[x["kind"]]),
              q_c: quiz_item(x["kind"], x["question"]), a_c: quiz_item(x["kind"], x["answer"]),
              res_c: verdict(bool(x["correct"]))} for x in a["answers"]], res_c), hide_index=True)
    else:
        st.caption(t("Жауаптарды көру үшін кестеден бір өтуді таңдаңыз.",
                     "Чтобы увидеть ответы, выберите прохождение в таблице.",
                     "Select an attempt in the table to see its answers."))

    answers = sorted((x for a in attempts for x in a["answers"]), key=lambda x: x["created_at"], reverse=True)
    st.download_button(t("CSV ретінде жүктеу", "Скачать CSV", "Download CSV"), rows_csv(
        [{t("Уақыты", "Время", "Time"): x["created_at"], user_c: person(x["display_name"], x["username"]),
          sec_c: t(*QUIZ_TITLES[x["kind"]]), q_c: quiz_item(x["kind"], x["question"]),
          a_c: quiz_item(x["kind"], x["answer"]), res_c: verdict(bool(x["correct"]))} for x in answers]),
        file_name="musicnet_quiz.csv", mime="text/csv", on_click="ignore", key="dl_adm_q")

    st.markdown(f"**{t('Ең қиын сұрақтар', 'Самые трудные вопросы', 'Hardest questions')}**")
    hard = storage.hardest_questions(answers)
    if hard:
        err_c = t("Қате жауаптар үлесі", "Доля ошибок", "Error rate")
        st.dataframe([{sec_c: t(*QUIZ_TITLES[h["kind"]]), q_c: quiz_item(h["kind"], h["question"]),
                       t("Сұралды", "Задан", "Asked"): h["answered"], t("Қате", "Ошибок", "Wrong"): h["wrong"],
                       err_c: h["error_rate"],
                       t("Жиі шатастырады", "Чаще путают с", "Often confused with"):
                           quiz_item(h["kind"], h["confused_with"])} for h in hard],
                     hide_index=True,
                     column_config={err_c: st.column_config.ProgressColumn(err_c, format="percent", min_value=0,
                                                                           max_value=1)})
    else:
        st.caption(t("Әзірге дерек жоқ: сұрақтар осы жаңартудан бастап сақталады.",
                     "Данных пока нет: вопросы сохраняются начиная с этого обновления.",
                     "No data yet: questions are saved from this update onwards."))


def activity_rows(events: list[dict]) -> list[dict]:
    when, what, more = t("Уақыты", "Время", "Time"), t("Әрекет", "Действие", "Action"), t("Толығырақ", "Подробно",
                                                                                           "Details")
    out = []
    for e in events:
        action, detail = t(*ACTION_NAMES[e["action"]]), ""
        if e["action"] == "analysis":
            detail = e["a"] + (f" → {cname(e['b'])}" if e["b"] else "") + (
                f" ({e['c']:.0%})" if e["b"] and e["c"] is not None else "")
        elif e["action"] == "comparison":
            detail = e["a"] + (f" · {t('ұқсастық', 'сходство', 'similarity')} {e['c']:.2f}"
                               if e["c"] is not None else "")
        elif e["action"] == "quiz":
            action += " · " + t(*QUIZ_TITLES[e["a"]])
            detail = verdict(bool(e["c"]))
            if e["b"]:
                asked = quiz_item(e["a"], e["b"])
                detail = (asked if e["c"] else f"{asked} → {quiz_item(e['a'], e['d'])}") + " · " + detail
        out.append({when: e["created_at"], what: action, more: detail})
    return out


def user_activity_panel(u: dict) -> None:
    """Таңдалған пайдаланушы: қысқа есеп және барлық әрекеттерінің журналы (жаңасы басында)."""
    with MetricRow(5) as row:
        row.metric(t("Кірулер", "Входы", "Sign-ins"), u["login_count"])
        row.metric(t("Талдаулар", "Анализы", "Analyses"), u["analyses"])
        row.metric(t("Салыстырулар", "Сравнения", "Comparisons"), u["comparisons"])
        row.metric(t("Квизден өтті", "Квиз пройден", "Quiz taken"),
                   t(f"{u['quiz_sessions']} рет", f"{u['quiz_sessions']} раз", f"{u['quiz_sessions']} time{'' if u['quiz_sessions'] == 1 else 's'}"),
                   help=quiz_session_help())
        row.metric(t("Квиз жауаптары", "Ответы в квизе", "Quiz answers"), f"{u['quiz_correct']} / {u['quiz_answered']}",
                   t("дұрыс / барлығы", "верных / всего", "correct / total"), delta_color="off", delta_arrow="off")
    rows = activity_rows(storage.user_activity(USER_DB, u["username"]))
    st.dataframe(rows, hide_index=True)
    st.download_button(t("CSV ретінде жүктеу", "Скачать CSV", "Download CSV"), rows_csv(rows),
                       file_name=f"musicnet_activity_{u['username']}.csv", mime="text/csv", on_click="ignore",
                       key="dl_adm_user")


def page_admin():
    st.header(t("Әкімші панелі", "Панель администратора", "Admin panel"))
    period = st.segmented_control(t("Кезең", "Период", "Period"), list(PERIOD_NAMES), default="7d", required=True,
                                  format_func=lambda k: t(*PERIOD_NAMES[k]), key="admin_period")
    admin_live(period)

    st.subheader(t("Пайдаланушылар", "Пользователи", "Users"))
    users = storage.list_users(USER_DB)
    if not users:
        st.info(t("Тіркелген пайдаланушы жоқ.", "Зарегистрированных пользователей нет.", "No registered users."))
    else:
        online = {p["username"] for p in storage.online_users(USER_DB)}
        acc, status = t("Квиз дәлдігі", "Точность в квизе", "Quiz accuracy"), t("Күйі", "Статус", "Status")
        taken = t("Квизден өтті, рет", "Квиз пройден, раз", "Quiz taken, times")
        st.dataframe([{status: "● " + t("сайтта", "на сайте", "online") if u["username"] in online else "",
                       t("Логин", "Логин", "Username"): u["username"],
                       t("Аты-жөні", "Имя и фамилия", "Full name"): u["display_name"],
                       "Email": u["email"] or "",
                       t("Соңғы кіру", "Последний вход", "Last sign-in"): u["last_login"] or "",
                       t("Кіру саны", "Входов", "Sign-ins"): u["login_count"],
                       t("Соңғы белсенділік", "Последняя активность", "Last active"): u["last_seen"] or "",
                       t("Тіркелген", "Зарегистрирован", "Joined"): u["created_at"],
                       t("Талдаулар", "Анализы", "Analyses"): u["analyses"],
                       t("Салыстырулар", "Сравнения", "Comparisons"): u["comparisons"],
                       taken: u["quiz_sessions"],
                       t("Квиз: дұрыс / жауап", "Квиз: верных / ответов", "Quiz: correct / answered"):
                           f"{u['quiz_correct']} / {u['quiz_answered']}",
                       acc: u["quiz_acc"]} for u in users], hide_index=True,
                     column_config={acc: st.column_config.ProgressColumn(acc, format="percent", min_value=0,
                                                                         max_value=1),
                                    taken: st.column_config.NumberColumn(taken, help=quiz_session_help())})
        st.caption(t("Кірулер мен белсенділік осы жаңартудан бастап тіркеледі.",
                     "Входы и активность учитываются начиная с этого обновления.",
                     "Sign-ins and activity are recorded from this update onwards."))
        with st.container(horizontal=True, vertical_alignment="bottom"):
            victim = st.selectbox(t("Пайдаланушымен әрекет", "Действие с пользователем", "Manage a user"),
                                  [u["username"] for u in users], index=None,
                                  placeholder=t("Логинді таңдаңыз", "Выберите логин", "Choose a username"))
            with st.popover(t("Уақытша құпиясөз", "Временный пароль", "Temporary password"),
                            icon=":material/key:", disabled=victim is None):
                st.markdown(t(f"**{victim}** үшін жаңа уақытша құпиясөз жасалады, ескісі жарамсыз болады. "
                              "Оны пайдаланушыға беріңіз: ол кіргеннен кейін «Баптаулар» бетінде өзгертеді.",
                              f"Для **{victim}** будет создан временный пароль, старый перестанет действовать. "
                              "Передайте его пользователю: после входа он сменит его на странице «Настройки».",
                              f"A temporary password will be created for **{victim}** and the old one will stop "
                              "working. Give it to the user: they will change it on the “Settings” page."))
                if st.button(t("Жасау", "Создать", "Create"), type="primary", key="temp_pw_btn"):
                    st.session_state["temp_pw"] = (victim, admin_reset_password(victim, USER_DB))
                    st.rerun()
            with st.popover(t("Өшіру", "Удалить", "Delete"), icon=":material/delete:", disabled=victim is None):
                st.markdown(t(f"**{victim}** және оның барлық талдаулары, салыстырулары мен квиз жауаптары өшіріледі.",
                              f"Будут удалены **{victim}** и все его анализы, сравнения и ответы.",
                              f"**{victim}** and all their analyses, comparisons and quiz answers will be deleted."))
                if st.button(t("Иә, өшіру", "Да, удалить", "Yes, delete"), type="primary", key="del_user"):
                    storage.delete_user(USER_DB, victim)
                    st.rerun()
        issued = st.session_state.pop("temp_pw", None)  # бір рет қана көрсетіледі
        if issued:
            st.success(t(f"**{issued[0]}** үшін уақытша құпиясөз жасалды. Оны көшіріп, пайдаланушыға беріңіз:",
                         f"Временный пароль для **{issued[0]}** создан. Скопируйте и передайте пользователю:",
                         f"Temporary password for **{issued[0]}** created. Copy it and give it to the user:"))
            st.code(issued[1], language=None)

        st.subheader(t("Пайдаланушының әрекеттері", "Действия пользователя", "User activity"))
        names = {u["username"]: u["display_name"] for u in users}
        who = st.selectbox(t("Пайдаланушы", "Пользователь", "User"), list(names), index=None,
                           format_func=lambda n: person(names[n], n), key="adm_activity_user",
                           placeholder=t("Кімнің әрекеттерін көреміз?", "Чьи действия показать?",
                                         "Whose activity should we show?"))
        if who:
            user_activity_panel(next(u for u in users if u["username"] == who))

    a, b = st.columns(2, gap="large")
    with a:
        st.subheader(t("Жанрлар бойынша талдаулар", "Анализы по жанрам", "Analyses by genre"))
        counts = storage.genre_counts(USER_DB)
        if counts:
            genre_chart(counts)
        else:
            st.caption(t("Әзірге дерек жоқ.", "Данных пока нет.", "No data yet."))
    with b:
        st.subheader(t("Квиз бөлімдері", "Разделы квиза", "Quiz sections"))
        summary = storage.quiz_summary(USER_DB)
        if summary:
            h = t("Орташа дәлдік", "Средняя точность", "Average accuracy")
            st.dataframe([{t("Бөлім", "Раздел", "Section"): t(*QUIZ_TITLES[s["kind"]]),
                           t("Жауаптар", "Ответов", "Answers"): s["answered"],
                           t("Қатысушылар", "Участники", "Players"): s["players"], h: s["accuracy"]}
                          for s in summary], hide_index=True,
                         column_config={h: st.column_config.ProgressColumn(h, format="percent", min_value=0,
                                                                           max_value=1)})
        else:
            st.caption(t("Әзірге дерек жоқ.", "Данных пока нет.", "No data yet."))

    st.subheader(t("Соңғы әрекеттер", "Последние действия", "Recent activity"))
    tab_a, tab_c, tab_q = st.tabs([t("Талдаулар", "Анализы", "Analyses"), t("Салыстырулар", "Сравнения", "Comparisons"),
                                   t("Квиз", "Квиз", "Quiz")])
    with tab_a:
        recent = storage.list_analyses(USER_DB, None, limit=100)
        if recent:
            rows = history_rows(recent, with_user=True)
            analyses_table(rows)
            st.download_button(t("CSV ретінде жүктеу", "Скачать CSV", "Download CSV"), rows_csv(rows),
                               file_name="musicnet_analyses.csv", mime="text/csv", on_click="ignore", key="dl_adm_a")
        else:
            st.caption(t("Әзірге дерек жоқ.", "Данных пока нет.", "No data yet."))
    with tab_c:
        recent = storage.list_comparisons(USER_DB, None, limit=100)
        if recent:
            rows = comparison_rows(recent, with_user=True)
            comparisons_table(rows)
            st.download_button(t("CSV ретінде жүктеу", "Скачать CSV", "Download CSV"), rows_csv(rows),
                               file_name="musicnet_comparisons.csv", mime="text/csv", on_click="ignore",
                               key="dl_adm_c")
        else:
            st.caption(t("Әзірге дерек жоқ.", "Данных пока нет.", "No data yet."))
    with tab_q:
        admin_quiz_tab(period)


# ═════════════════════════ навигация ═════════════════════════
user = auth_gate()
PAGES = {
    "home": st.Page(page_home, icon=":material/home:", title=t("Басты бет", "Главная", "Home"), url_path="home", default=True),
    "analyze": st.Page(page_analyze, icon=":material/graphic_eq:", title=t("Музыканы талдау", "Анализ музыки", "Analyse music"), url_path="analyze"),
    "compare": st.Page(page_compare, icon=":material/compare_arrows:", title=t("Екі тректі салыстыру", "Сравнение треков", "Compare tracks"),
                       url_path="compare"),
    "search": st.Page(page_search, icon=":material/manage_search:", title=t("Мәтінмен іздеу", "Поиск по описанию",
                                                                           "Search by description"), url_path="search"),
    "quiz": st.Page(page_quiz, icon=":material/quiz:", title=t("Квиз", "Квиз", "Quiz"), url_path="quiz"),
    "lab": st.Page(page_lab, icon=":material/tune:", title=t("Спектрограмма зертханасы", "Лаборатория спектрограмм", "Spectrogram lab"),
                   url_path="lab"),
    "history": st.Page(page_history, icon=":material/history:", title=t("Талдау тарихы", "История анализов", "History"), url_path="history"),
    "research": st.Page(page_research, icon=":material/science:", title=t("Зерттеу нәтижелері", "Результаты исследования",
                                                                         "Research results"), url_path="research"),
    "train": st.Page(page_train, icon=":material/model_training:", title=t("Модельді оқыту", "Обучение модели", "Train the model"), url_path="train"),
    "admin": st.Page(page_admin, icon=":material/admin_panel_settings:", title=t("Әкімші панелі", "Панель администратора", "Admin panel"), url_path="admin"),
    "settings": st.Page(page_settings, icon=":material/settings:", title=t("Баптаулар", "Настройки", "Settings"), url_path="settings"),
}
sections = [(t("Негізгі", "Основное", "Main"), ["home", "analyze", "compare", "search", "quiz", "lab"]),
            (t("Жеке", "Личное", "Personal"), ["history"]),
            (t("Ақпарат", "Информация", "About"), ["research"])]
if user["role"] == "admin":
    sections.append((t("Басқару", "Управление", "Management"), ["train", "admin"]))
# Мәзірді өзіміз саламыз (профиль жоғарыда, баптаулар төменде), сондықтан стандарт навигация жасырын.
page = st.navigation([PAGES[k] for _, keys in sections for k in keys] + [PAGES["settings"]], position="hidden")
sidebar(user, sections, page)
page.run()
