"""Интерфейс тілі: қазақша (негізгі), орысша, ағылшынша.

Мәтіндер кодтың өз ішінде жазылады: t("қазақша", "по-русски", "in English").
Осылай әр сөйлемнің үш нұсқасы бір жерде тұрады және ешқайсысы ұмытылмайды.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import streamlit as st

from . import classes_info as ci

LANGS = {"kk": "Қазақша", "ru": "Русский", "en": "English"}
DEFAULT = "kk"
_forced: ContextVar[str | None] = ContextVar("forced_lang", default=None)


def lang() -> str:
    value = _forced.get()
    if value is None:
        try:
            value = st.session_state.get("lang", DEFAULT)
        except Exception:  # сессиядан тыс (мыс. жүктеу батырмасының жеке ағыны)
            value = DEFAULT
    return value if value in LANGS else DEFAULT


@contextmanager
def use_lang(code: str):
    """Сессияға қол жетпейтін жерде (жеке ағында) тілді анық көрсету үшін."""
    token = _forced.set(code)
    try:
        yield
    finally:
        _forced.reset(token)


def t(kk: str, ru: str, en: str) -> str:
    return {"kk": kk, "ru": ru, "en": en}[lang()]


# ───────── модульдердегі қазақша қате хабарламаларының аудармасы ─────────
_ERRORS = {
    "Логин 3–32 таңбадан тұрып, әріп, сан, нүкте, сызықша не астыңғы сызықты қолдануы керек.": (
        "Логин должен быть длиной 3–32 символа: буквы, цифры, точка, дефис или подчёркивание.",
        "Username must be 3–32 characters: letters, digits, dot, hyphen or underscore."),
    "Бұл логин админге сақталған.": (
        "Этот логин зарезервирован для администратора.", "This username is reserved for the admin."),
    "Құпиясөз 8–128 таңбадан тұруы керек.": (
        "Пароль должен содержать 8–128 символов.", "Password must be 8–128 characters long."),
    "Аты-жөніңізді енгізіңіз (ең көбі 80 таңба).": (
        "Введите имя и фамилию (не более 80 символов).", "Enter your full name (up to 80 characters)."),
    "Бұл логин тіркелген. Басқа логин таңдаңыз.": (
        "Этот логин уже занят. Выберите другой.", "This username is taken. Please choose another one."),
    "Email дұрыс емес.": ("Неверный email.", "Invalid email address."),
    "Email енгізіңіз.": ("Введите email.", "Enter your email address."),
    "Бұл email басқа аккаунтқа тіркелген.": ("Этот email уже привязан к другому аккаунту.",
                                             "This email is already linked to another account."),
    "Код жаңа ғана жіберілді. Бір минуттан кейін қайталаңыз.": (
        "Код только что отправлен. Повторите через минуту.", "A code was just sent. Try again in a minute."),
    "Код жарамсыз немесе мерзімі өтіп кеткен. Жаңа код сұраңыз.": (
        "Код недействителен или истёк. Запросите новый код.", "The code is invalid or has expired. Request a new one."),
    "Код дұрыс емес.": ("Неверный код.", "Wrong code."),
    "Пайдаланушы табылмады.": ("Пользователь не найден.", "User not found."),
    "Қазіргі құпиясөз дұрыс емес.": ("Текущий пароль неверный.", "The current password is wrong."),
    "Сурет 5 МБ-тан аспауы керек.": ("Фото не должно превышать 5 МБ.", "The photo must be under 5 MB."),
    "Сурет тым үлкен.": ("Изображение слишком большое.", "The image is too large."),
    "Файл сурет ретінде оқылмады.": ("Не удалось прочитать файл как изображение.",
                                     "The file could not be read as an image."),
    "Файлда аудио жолы жоқ.": ("В файле нет аудиодорожки.", "The file has no audio stream."),
    "Файлдан аудио оқылмады.": ("Не удалось прочитать аудио из файла.", "Could not read audio from the file."),
    "Кемінде 2 класс және әр класқа кемінде 3 аудиофайл керек.": (
        "Нужно минимум 2 класса и не меньше 3 файлов в каждом.",
        "At least 2 classes with 3 or more audio files each are required."),
}


def error_text(exc: Exception) -> str:
    msg = str(exc)
    if lang() == "kk" or msg not in _ERRORS:
        return msg
    ru, en = _ERRORS[msg]
    return ru if lang() == "ru" else en


# ───────── кластар мен аспаптар: ағымдағы тілде ─────────
def cname(c: str) -> str:
    return ci.class_name(c, lang())


def cinfo(c: str) -> str:
    return ci.class_info(c, lang())


def cgroup_info(c: str) -> str:
    return ci.class_group_info(c, lang())


def iname(label: str) -> str:
    return ci.instrument_name(label, lang())


def igroup(code: str) -> str:
    return ci.instrument_group(code, lang())


def ilevel(code: str) -> str:
    return ci.instrument_level(code, lang())


def quiz_instr(folder: str):
    return ci.quiz_instrument(folder, lang())
