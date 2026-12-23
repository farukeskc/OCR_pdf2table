"""PDF'in gömülü metin katmanından kelime okuma (dijital PDF'ler için OCR'a alternatif)."""
from __future__ import annotations

import re

import pdfplumber

from .models import Word
from .numbers import looks_numeric

_NOTE_REF = re.compile(r"^\(\d+(?:\.[0-9A-Za-zÇĞİÖŞÜçğıöşü]+)+\)$")


BROKEN = "�"  # fontun Unicode eşlemesi eksik glif ('31�12�2025')


def text_layer_words(pdf_path: str, page_no: int, scale: float) -> list[Word] | None:
    """Kullanılabilir metin katmanı varsa kelime öbeklerini piksel koordinatında döndürür, yoksa None.

    Rakamlar arasındaki bozuk ayraçlar onarılır ('1�057�394' → '1.057.394'). Onarılamayan bozuk kelimeler
    '\\ufffd' içerir; pipeline bunları sayfa görüntüsünden OCR ile yeniden okur.
    """
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_no - 1]
        raw = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5, return_chars=True)
        refs = _separator_widths(page.chars) if any(BROKEN in w["text"] for w in raw) else {}
        spaces = [c for c in page.chars if c["text"] == " "]
    if len(raw) < 5:
        return None
    for w in raw:
        if BROKEN in w["text"]:
            w["text"] = repair_digit_separators(w["chars"], refs)
        bold = [bool(_BOLD.search(c.get("fontname") or "")) for c in w["chars"] if c["text"].strip()]
        w["bold"] = (sum(bold) > len(bold) / 2) if bold else None
        w.pop("chars", None)
    text = "".join(w["text"] for w in raw)
    if text.count("(cid:") > 3 or text.count(BROKEN) > 0.02 * len(text):
        return None  # bozuk font kodlaması: OCR kullanılmalı
    # sayfada boşluk karakterleri varsa (çoğu PDF üreticisi): öbek içindeki kelimeler arasında gerçek bir boşluk
    # karakteri bulunur; sütunlar ise yalnız konumlandırmayla ayrılır ('Transfer' | 'varlık değer artışı')
    use_spaces = len(spaces) >= 0.3 * len(raw)

    def word(w: dict) -> Word:
        parts = [word(p) for p in w["parts"]] if len(w.get("parts", ())) > 1 else None
        return Word(w["text"], w["x0"] * scale, w["top"] * scale, w["x1"] * scale, w["bottom"] * scale, 100.0,
                    w.get("bold"), parts)

    return [word(w) for w in join_phrases(raw, spaces if use_spaces else None)]


_BOLD = re.compile(r"bold|black|heavy|semibold|demi", re.IGNORECASE)


def _rel_width(c: dict) -> float:
    return (c["x1"] - c["x0"]) / max(c["size"], 1e-6)


def _separator_widths(chars: list[dict]) -> dict[str, dict[str, float]]:
    """Fontu başına doğru çözülmüş '.' ve ',' karakterlerinin punto başına genişliği."""
    out: dict[str, dict[str, float]] = {}
    for c in chars:
        if c["text"] in ".,":
            out.setdefault(c["fontname"], {}).setdefault(c["text"], _rel_width(c))
    return out


_DATE = re.compile(rf"^\d{{1,2}}{BROKEN}\d{{1,2}}{BROKEN}\d{{4}}$")
_ENUM = re.compile(rf"^\d{{1,3}}{BROKEN}$")  # madde numarası: '1.', '12.'
_GROUPED = re.compile(rf"^[~+]?\(?\d{{1,3}}(?:{BROKEN}\d{{3}})+(?:{BROKEN}\d{{1,2}})?\)?$")  # '~13.000' dahil


def repair_digit_separators(chars: list[dict], refs: dict[str, dict[str, float]]) -> str:
    """Rakamdan sonra gelen bozuk glifi ayraçla değiştirir ('1�057�394' → '1.057.394', '1�' → '1.').

    Önce glif genişliği aynı fontta doğru çözülmüş '.' / ',' ile karşılaştırılır (Vestel raporunda bozuk glif
    0,303 em, fontun '.' karakteri de 0,303 em). Sayfada başvuru yoksa biçimden karar verilir: tarih
    ('31.12.2025') ve binlik gruplu tutar ('1.057.394', son grup 1-2 haneyse ondalık virgül). Karar
    verilemeyen glif bozuk kalır.
    """
    text = [c["text"] for c in chars]
    for k, c in enumerate(chars):
        # rakamdan sonra gelen glif: ara ayraç ('1�057') ya da numara sonu ('1�' → '1.')
        if c["text"] != BROKEN or k == 0 or not chars[k - 1]["text"].isdigit():
            continue
        ref = refs.get(c["fontname"], {})
        if ref:
            best = min(ref, key=lambda s: abs(ref[s] - _rel_width(c)))
            if abs(ref[best] - _rel_width(c)) <= 0.008:
                text[k] = best
    token = "".join(text)
    if BROKEN in token:
        if _DATE.match(token) or _ENUM.match(token):
            token = token.replace(BROKEN, ".")
        elif _GROUPED.match(token):
            parts = token.split(BROKEN)
            last_dec = len(parts[-1].rstrip(")")) <= 2
            token = ".".join(parts[:-1]) + ("," if last_dec else ".") + parts[-1]
    return token


def join_phrases(raw: list[dict], spaces: list[dict] | None = None) -> list[dict]:
    """Aynı satırda kelime aralığıyla (iki yana yaslı metinde biraz daha geniş) ayrılmış kelimeleri öbekler.

    Uzun bir etiketin son kelimeleri yandaki sütunun x aralığına taşabilir ('... Yansıtılan Finansal' →
    Dipnot sütunu). Öbek tek kelime olarak kalınca en çok örtüştüğü sütuna, yani etikete atanır. Sütun
    aralıkları (bu raporlarda ≥ 1,5 harf yüksekliği) kelime aralığından (≤ 0,7) belirgin biçimde geniştir.
    İki sayı hiçbir zaman birleştirilmez; kısa bir sayı ('31', '2026') düz bir kelimeyle yalnız normal kelime
    aralığında birleşir ('31 Mart 2026'). Tutarlar ('243.812') ve dipnot göndermeleri ('(5.III.a)') ayrı kalır.
    spaces verilirse (sayfanın boşluk karakterleri) arada boşluk karakteri olmayan kelimeler birleşmez.
    """
    space_rows: dict[int, list[tuple[float, float]]] = {}
    for c in spaces or []:
        space_rows.setdefault(round(c["top"]), []).append((c["x0"], c["x1"]))

    def has_space(a: dict, b: dict) -> bool:
        tol = 0.2 * (a["bottom"] - a["top"])
        for key in (round(b["top"]) - 1, round(b["top"]), round(b["top"]) + 1):
            if any(x0 >= a["x1"] - tol and x1 <= b["x0"] + tol for x0, x1 in space_rows.get(key, ())):
                return True
        return False

    rows: list[list[dict]] = []
    for w in sorted(raw, key=lambda w: (round(w["top"], 1), w["x0"])):
        h = w["bottom"] - w["top"]
        for row in rows[-3:]:
            r0 = row[-1]
            if abs(r0["top"] - w["top"]) <= 0.3 * h and abs(r0["bottom"] - w["bottom"]) <= 0.3 * h:
                row.append(w)
                break
        else:
            rows.append([w])
    out = []
    for row in rows:
        row.sort(key=lambda w: w["x0"])
        cur = dict(row[0])
        cur["parts"] = [dict(row[0])]
        cur_last = row[0]
        for w in row[1:]:
            h = max(cur["bottom"] - cur["top"], w["bottom"] - w["top"], 1e-6)
            gap = w["x0"] - cur["x1"]
            if -0.2 * h <= gap <= 0.1 * h and (spaces is None or not has_space(cur_last, w)):
                # bitişik glifler aynı sözcüğün parçasıdır; bazı PDF'lerde '29.617.923' → '2' + '9.617.923',
                # '(98.870)' → '(' + '98.870)' diye bölünür. Boşluk eklemeden birleştirilir.
                cur["text"] += w["text"]
                cur["x1"] = max(cur["x1"], w["x1"])
                cur["top"], cur["bottom"] = min(cur["top"], w["top"]), max(cur["bottom"], w["bottom"])
                part = cur["parts"][-1]
                part["text"] += w["text"]
                part["x1"] = max(part["x1"], w["x1"])
                cur_last = w
                continue
            last = cur["text"].split()[-1]
            n1, n2 = looks_numeric(last), looks_numeric(w["text"])
            if n1 or n2:
                # sayı yalnız düz bir kelimeyle birleşir ('31 Mart 2026'); dipnot göndermesiyle ('(5.III.a)') ya da
                # başka bir sayıyla asla
                num, other = (last, w["text"]) if n1 else (w["text"], last)
                short = len(num) <= 4 and not any(ch in num for ch in ".,()")  # '31', '2026', '%35'; '243.812' değil
                limit = 0.45 * h if (not (n1 and n2) and short and other.strip(".,:;%").isalpha()) else -1.0
            else:
                limit = 1.0 * h
            if _NOTE_REF.match(last) or _NOTE_REF.match(w["text"]):
                limit = -1.0  # dipnot göndermesi ('(5.I.c)') kendi sütunundadır
            if spaces is not None and gap > 0.15 * h and not has_space(cur_last, w):
                limit = -1.0  # arada boşluk karakteri yok: ayrı sütun
            if -0.2 * h <= gap <= limit:
                cur["text"] += " " + w["text"]
                cur["x1"] = max(cur["x1"], w["x1"])
                cur["top"], cur["bottom"] = min(cur["top"], w["top"]), max(cur["bottom"], w["bottom"])
                cur["parts"].append(dict(w))
                if cur.get("bold") != w.get("bold"):
                    cur["bold"] = None
            else:
                out.append(cur)
                cur = dict(w)
                cur["parts"] = [dict(w)]
            cur_last = w
        out.append(cur)
    return out
