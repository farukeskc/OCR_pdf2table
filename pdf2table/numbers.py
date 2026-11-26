"""Türkçe finansal sayı biçimlerinin ayrıştırılması.

Örnekler: "1.234.567" -> 1234567, "(12.345)" -> -12345, "42,50" -> 42.5, "-" -> None
"""
from __future__ import annotations

import re

_OCR_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8", "—": "-", "–": "-"})
_NUM_RE = re.compile(r"^\(?-?\d{1,3}(?:[.\s]\d{3})*(?:,\d+)?\)?%?$|^\(?-?\d+(?:[,.]\d+)?\)?%?$")
_DASH_CHARS = set("-—–")


def is_dash(text: str) -> bool:
    """Sıfır/boş anlamındaki tire hücresi: '-', '—', '--', '---' ..."""
    t = text.strip().replace(" ", "")
    return bool(t) and len(t) <= 4 and all(ch in _DASH_CHARS for ch in t)


def looks_numeric(text: str) -> bool:
    t = text.strip().replace(" ", "")
    if not t:
        return False
    if is_dash(t):
        return True
    digits = sum(ch.isdigit() for ch in t)
    return digits >= max(1, int(len(t) * 0.6))


def clean_numeric_text(text: str) -> str:
    """OCR'ın sayılarda yaptığı tipik harf/rakam karışıklıklarını düzeltir."""
    t = text.strip()
    if not t or not looks_numeric(t.translate(_OCR_FIX)):
        return t
    t = t.translate(_OCR_FIX).replace(" ", "")
    t = t.replace("[", "(").replace("{", "(").replace("]", ")").replace("}", ")")
    # Tek taraflı parantezleri tamamla: "(1.234" veya "1.234)" -> "(1.234)"
    if t.startswith("(") ^ t.endswith(")"):
        t = "(" + t.strip("()") + ")"
    return t


def parse_number(text: str) -> float | int | None:
    """Metni sayıya çevirir; sayı değilse None döner."""
    t = clean_numeric_text(text)
    if not t or is_dash(t):
        return None
    if not _NUM_RE.match(t):
        return None
    neg = t.startswith("(") or t.startswith("-")
    t = t.strip("()%").lstrip("-").replace(" ", "")
    if "," not in t and t.count(".") == 1 and len(t.split(".")[1]) != 3:
        val_f = float(t)  # İngilizce ondalık: '2.1', '58.75' ('1.234' Türkçe binlik kabul edilir)
        return -val_f if neg else val_f
    if "," in t:
        t = t.replace(".", "").replace(",", ".")
        val: float | int = float(t)
    else:
        t = t.replace(".", "")
        val = int(t)
    return -val if neg else val


_JUNK = {"—", "–", "-", "_", "|", "o", "O", "Oo", "oO", "(o", "o)", "'", "‘", "’", ".", ",", "~", "°"}


_ALWAYS_JUNK = {"—", "|", "_", "~", "¦", "‘", "’"}


def clean_cell_text(text: str) -> str:
    """Sayısal hücrelerin başında/sonunda kalan çizgi kırıntılarını temizler: '— 10.744.678' -> '10.744.678'."""
    toks = text.split()
    if len(toks) < 2:
        return text.strip()
    while len(toks) > 1 and toks[0] in _ALWAYS_JUNK:
        toks = toks[1:]
    while len(toks) > 1 and toks[-1] in _ALWAYS_JUNK:
        toks = toks[:-1]
    while len(toks) > 1 and toks[0] in _JUNK and looks_numeric("".join(toks[1:])):
        toks = toks[1:]
    while len(toks) > 1 and toks[-1] in _JUNK and looks_numeric("".join(toks[:-1])):
        toks = toks[:-1]
    return " ".join(toks)


def needs_refine(text: str) -> bool:
    """Tek tek yeniden okunmaya değer sayısal aday mı? ('£2', 'l2' gibi kısa bozuk sayılar dahil)"""
    t = text.strip()
    if looks_numeric(t):
        return True
    return 0 < len(t) <= 3 and any(ch.isdigit() for ch in t)


def regroup_thousands(text: str) -> str | None:
    """Binlik ayraçları bozuk tamsayıyı Türkçe biçimde yeniden gruplar: '5412.770' -> '5.412.770'."""
    t = clean_numeric_text(text).replace(" ", "")
    neg = t.startswith("(") and t.endswith(")")
    core = t.strip("()")
    if not core or "," in core or not re.fullmatch(r"[\d.]+", core):
        return None
    digits = core.replace(".", "")
    if not digits.isdigit():
        return None
    grouped = f"{int(digits):,}".replace(",", ".")
    return f"({grouped})" if neg else grouped
