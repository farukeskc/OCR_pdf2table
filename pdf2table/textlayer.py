"""PDF'in gömülü metin katmanından kelime okuma (dijital PDF'ler için OCR'a alternatif)."""
from __future__ import annotations

import re

import pdfplumber

from .models import Word
from .numbers import looks_numeric

_NOTE_REF = re.compile(r"^\(\d+(?:\.[0-9A-Za-zÇĞİÖŞÜçğıöşü]+)+\)$")


def text_layer_words(pdf_path: str, page_no: int, scale: float) -> list[Word] | None:
    """Kullanılabilir metin katmanı varsa kelime öbeklerini piksel koordinatında döndürür, yoksa None."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_no - 1]
        raw = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5)
    if len(raw) < 5:
        return None
    text = "".join(w["text"] for w in raw)
    if text.count("(cid:") > 3 or sum(ch == "�" for ch in text) > 0.02 * len(text):
        return None  # bozuk font kodlaması: OCR kullanılmalı
    return [Word(w["text"], w["x0"] * scale, w["top"] * scale, w["x1"] * scale, w["bottom"] * scale, 100.0)
            for w in join_phrases(raw)]


def join_phrases(raw: list[dict]) -> list[dict]:
    """Aynı satırda kelime aralığıyla (iki yana yaslı metinde biraz daha geniş) ayrılmış kelimeleri öbekler.

    Uzun bir etiketin son kelimeleri yandaki sütunun x aralığına taşabilir ('... Yansıtılan Finansal' →
    Dipnot sütunu). Öbek tek kelime olarak kalınca en çok örtüştüğü sütuna, yani etikete atanır. Sütun
    aralıkları (bu raporlarda ≥ 1,5 harf yüksekliği) kelime aralığından (≤ 0,7) belirgin biçimde geniştir.
    İki sayı hiçbir zaman birleştirilmez; kısa bir sayı ('31', '2026') düz bir kelimeyle yalnız normal kelime
    aralığında birleşir ('31 Mart 2026'). Tutarlar ('243.812') ve dipnot göndermeleri ('(5.III.a)') ayrı kalır.
    """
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
        for w in row[1:]:
            h = max(cur["bottom"] - cur["top"], w["bottom"] - w["top"], 1e-6)
            gap = w["x0"] - cur["x1"]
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
            if -0.2 * h <= gap <= limit:
                cur["text"] += " " + w["text"]
                cur["x1"] = max(cur["x1"], w["x1"])
                cur["top"], cur["bottom"] = min(cur["top"], w["top"]), max(cur["bottom"], w["bottom"])
            else:
                out.append(cur)
                cur = dict(w)
        out.append(cur)
    return out
