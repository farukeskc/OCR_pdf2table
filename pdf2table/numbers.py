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


_EN_GROUPED = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"
_EN_SURE_RE = re.compile(r"\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?|\d{1,3}(?:,\d{3})+\.\d+")  # '1,234,567', '1,234.50'
_EN_RE = re.compile(_EN_GROUPED + r"|\d+(?:\.\d+)?")


def _core(text: str) -> str:
    return clean_numeric_text(text).strip("()%").lstrip("-").strip("%")


def number_style(texts) -> str:
    """Bir tablodaki sayıların yazımı: 'tr' (1.234.567,89) ya da 'en' (1,234,567.89).

    Tek başına '1,234' iki biçimde de geçerlidir; 'en' için kesin bir örnek ('1,234,567') ya da virgüllü sayıların
    hepsinin üç haneli gruplardan oluşması ve en az üç kez geçmesi aranır.
    """
    cores = [c for c in map(_core, texts) if c and c[0].isdigit()]
    en_sure = sum(bool(_EN_SURE_RE.fullmatch(c)) for c in cores)
    tr_sure = sum(bool(re.fullmatch(r"\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d+,(?:\d{1,2}|\d{4,})", c))
                  for c in cores)
    if en_sure or tr_sure:
        return "en" if en_sure > tr_sure else "tr"
    commas = [c for c in cores if "," in c]
    dots = [c for c in cores if "." in c]
    grouped = [c for c in commas if re.fullmatch(r"[1-9]\d{0,2},\d{3}", c)]
    return "en" if len(grouped) >= 3 and len(grouped) == len(commas) >= 0.5 * len(cores) and len(dots) <= 0.2 * len(commas) else "tr"


def parse_number(text: str, style: str = "tr") -> float | int | None:
    """Metni sayıya çevirir; sayı değilse None döner. style: tablonun yazım biçimi (bkz. number_style)."""
    t = clean_numeric_text(text)
    if not t or is_dash(t):
        return None
    core = _core(text)
    if _EN_SURE_RE.fullmatch(core) or (style == "en" and _EN_RE.fullmatch(core)):
        neg = t.startswith(("(", "-"))
        plain = core.replace(",", "")
        val_en: float | int = float(plain) if "." in plain else int(plain)
        return -val_en if neg else val_en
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


def _swap_separators(text: str) -> str:
    return text.translate(str.maketrans(".,", ",."))


def harmonize_separators(texts: list[str]) -> dict[int, str]:
    """Tablonun genel yazımından sapan tek tük ayracı düzeltir: sıra -> yeni metin.

    Değerlerin tümü virgüllüyken birinin noktalı olması ('%0,85  %0,60  %0.44') ya da tersi. Yalnız çoğunluk
    açıksa (en az 3 örnek ve azınlığın 3 katı) ve aykırı yazım çoğunluğun biçiminde anlamlıysa değiştirilir:
    virgülün ondalık olduğu tabloda '1.234' binlik ayraçlı bir tutardır, dokunulmaz.
    """
    def kind(t: str) -> tuple[str, str] | None:
        c = _core(t)
        m = re.fullmatch(r"(\d+)([.,])(\d+)", c)
        if m:
            grouped = len(m.group(3)) == 3 and len(m.group(1)) <= 3 and m.group(1) != "0"
            return m.group(2), "grup" if grouped else "ondalık"
        for sep in ".,":
            if re.fullmatch(rf"\d{{1,3}}(?:\{sep}\d{{3}}){{2,}}", c):
                return sep, "grup"
        return None

    kinds = {i: k for i, t in enumerate(texts) if (k := kind(t)) is not None}
    # iki ayracı birlikte kullanan sayı ('1.234,56') tablonun biçimini kesin gösterir
    mixed = [c for c in map(_core, texts) if "." in c and "," in c and re.fullmatch(r"[\d.,]+", c)]
    fixed: dict[int, str] = {}
    for form in ("ondalık", "grup"):
        idx = {sep: [i for i, k in kinds.items() if k == (sep, form)] for sep in ".,"}
        major = "," if len(idx[","]) >= len(idx["."]) else "."
        minor = "." if major == "," else ","
        other = "grup" if form == "ondalık" else "ondalık"
        if not idx[minor] or len(idx[major]) < max(3, 3 * len(idx[minor])):
            continue
        if any(k == (minor, other) for k in kinds.values()) and form == "grup":
            continue  # azınlık ayracı tabloda ondalık olarak da kullanılıyor: '1.234' ile '0,123' karışmasın
        if any((c.rfind(",") > c.rfind(".")) == (major == ("," if form == "grup" else ".")) for c in mixed):
            continue
        for i in idx[minor]:
            fixed[i] = _swap_separators(texts[i])
    return fixed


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
