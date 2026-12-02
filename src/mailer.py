"""Email жіберу (құпиясөзді қалпына келтіру коды). SMTP баптаулары .streamlit/secrets.toml ішіндегі [smtp] бөлімінде."""
from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage

REQUIRED = ("host", "username", "password")


def smtp_config(raw) -> dict | None:
    """secrets-тегі [smtp] бөлімін тексереді. Толық бапталмаса None (email арқылы қалпына келтіру өшірулі)."""
    cfg = {k: str(raw.get(k, "")).strip() for k in ("host", "port", "username", "password", "sender")} if raw else {}
    if not all(cfg.get(k) for k in REQUIRED):
        return None
    cfg["port"] = int(cfg["port"] or 587)
    cfg["sender"] = cfg["sender"] or cfg["username"]
    return cfg


def send_mail(cfg: dict, to: str, subject: str, body: str, timeout: float = 20) -> None:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = cfg["sender"], to, subject
    msg.set_content(body)
    context = ssl.create_default_context()
    if cfg["port"] == 465:  # SSL бірден
        with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=timeout, context=context) as server:
            server.login(cfg["username"], cfg["password"])
            server.send_message(msg)
    else:  # 587: STARTTLS
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=timeout) as server:
            server.starttls(context=context)
            server.login(cfg["username"], cfg["password"])
            server.send_message(msg)
