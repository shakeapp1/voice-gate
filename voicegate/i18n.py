"""Messages in English or Hebrew. VOICEGATE_LANG=en|he decides; otherwise the Mac's first preferred language."""
import os
import subprocess


def _lang():
    v = os.environ.get("VOICEGATE_LANG", "").lower()
    if v[:2] in ("he", "en"):
        return v[:2]
    try:
        out = subprocess.run(["defaults", "read", "-g", "AppleLanguages"], capture_output=True, text=True, timeout=2).stdout
        return "he" if out.split('"')[1].lower().startswith("he") else "en"
    except Exception:
        return "en"


LANG = _lang()


def t(en, he):
    return he if LANG == "he" else en
