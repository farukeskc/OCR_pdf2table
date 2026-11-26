"""PDF'in gömülü metin katmanından kelime okuma (dijital PDF'ler için OCR'a alternatif)."""
from __future__ import annotations

import pdfplumber

from .models import Word


def text_layer_words(pdf_path: str, page_no: int, scale: float) -> list[Word] | None:
    """Kullanılabilir metin katmanı varsa kelimeleri piksel koordinatında döndürür, yoksa None."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_no - 1]
        raw = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5)
    if len(raw) < 5:
        return None
    text = "".join(w["text"] for w in raw)
    if text.count("(cid:") > 3 or sum(ch == "�" for ch in text) > 0.02 * len(text):
        return None  # bozuk font kodlaması: OCR kullanılmalı
    return [Word(w["text"], w["x0"] * scale, w["top"] * scale, w["x1"] * scale, w["bottom"] * scale, 100.0)
            for w in raw]
