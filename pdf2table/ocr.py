"""Tesseract OCR sarmalayıcı (kelime + koordinat çıktısı)."""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from .models import Word


def check_tesseract(lang: str) -> None:
    if not shutil.which("tesseract"):
        raise RuntimeError(
            "Tesseract bulunamadı. Kurulum: 'apt-get install tesseract-ocr tesseract-ocr-tur' "
            "(macOS: 'brew install tesseract tesseract-lang')."
        )
    have = set(pytesseract.get_languages(config=_base_config()))
    missing = [lg for lg in lang.split("+") if lg not in have]
    if missing:
        raise RuntimeError(f"Tesseract dil paketi eksik: {missing}. Mevcut: {sorted(have)}")


def _default_tessdata() -> str | None:
    """Öncelik: PDF2TABLE_TESSDATA ortam değişkeni, sonra proje içindeki models/tessdata (tessdata_best)."""
    env = os.environ.get("PDF2TABLE_TESSDATA")
    if env:
        return env
    local = Path(__file__).resolve().parents[1] / "models" / "tessdata"
    return str(local) if (local / "tur.traineddata").exists() else None


TESSDATA_DIR: str | None = _default_tessdata()


def set_tessdata_dir(path: str | None) -> None:
    """tessdata_best gibi farklı bir model klasörü kullan."""
    global TESSDATA_DIR
    TESSDATA_DIR = path


def _base_config() -> str:
    # Model klasörü --tessdata-dir yerine TESSDATA_PREFIX ile verilir: pytesseract Windows'ta config'i
    # shlex.split(posix=False) ile böler ve tırnakları yola katar ("...\tessdata"/tur.traineddata hatası);
    # tırnaksız verilirse de boşluk içeren yollar bozulur. Ortam değişkeni alt süreçlere de geçer.
    if TESSDATA_DIR:
        os.environ["TESSDATA_PREFIX"] = TESSDATA_DIR
    return ""


def ocr_words(img: np.ndarray, lang: str = "tur+eng", psm: int = 6, extra: str = "",
              min_conf: float = 0.0) -> list[Word]:
    """Görüntüdeki kelimeleri piksel koordinatlarıyla döndürür."""
    config = f"{_base_config()} --oem 1 --psm {psm} -c preserve_interword_spaces=1 {extra}".strip()
    # Tesseract 32767 pikselden büyük kenarları reddeder ('Image too large'): görüntü küçültülür,
    # koordinatlar asıl ölçeğe geri çevrilir (ör. çok yüksek DPI ya da alışılmadık sayfa boyu)
    k = 1.0
    if max(img.shape[:2]) > TESS_MAX_SIDE:
        k = TESS_MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    d = pytesseract.image_to_data(img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
    words: list[Word] = []
    for i, txt in enumerate(d["text"]):
        txt = (txt or "").strip()
        conf = float(d["conf"][i])
        if not txt or conf < min_conf:
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        if k != 1.0:
            x, y, w, h = (round(v / k) for v in (x, y, w, h))
        words.append(Word(txt, x, y, x + w, y + h, conf))
    return fix_months(words)


_MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")


def fix_months(words: list[Word]) -> list[Word]:
    """Tarih içindeki yanlış okunmuş ay adını düzeltir: '30 Evlül 2026', '30 Eyliil 2026' → '30 Eylül 2026'.

    Kelimenin solunda gün, sağında yıl aranır; iki satırlı başlıkta ('30 Eylül | 30 Eylül' / '2026 | 2025') yılın
    yerinde yandaki sütunun günü bulunabilir. En çok bir harflik farka izin verilir."""
    for a, w, b in zip(words, words[1:], words[2:] + [None]):
        if not re.fullmatch(r"[-–—]?(?:0?[1-9]|[12]\d|3[01])", a.text) or w.text in _MONTHS or not w.text.isalpha():
            continue
        year = b is not None and re.fullmatch(r"(?:19|20)\d\d\W?", b.text) is not None
        if not year and (w.text.lower() == "kısım" or not (b is None or re.fullmatch(r"\d{1,2}|[-–—]", b.text))):
            continue
        for m in _MONTHS:
            want = m.replace("i", "İ").replace("ı", "I").upper() if w.text.isupper() else m
            if len(m) < 5 and not year or w.text == want:
                continue
            ii = w.text.replace("ii", "ü")
            if any(_one_edit(v, want) for v in (w.text, ii, ii.replace("h", "lı"))):
                w.fix = f"Türkçe karakter düzeltildi: {w.text!r} → {want!r}"
                w.text = want
                break
    return words


def _one_edit(a: str, b: str) -> bool:
    return a == b or (len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1)


TESS_MAX_SIDE = 32000  # Tesseract'ın kabul ettiği en büyük kenar 32767 piksel


def ocr_line(img: np.ndarray, lang: str = "tur+eng", whitelist: str | None = None) -> tuple[str, float]:
    """Tek satırlık küçük bir görüntüyü (hücre) okur."""
    extra = f"-c tessedit_char_whitelist={whitelist}" if whitelist else ""
    words = ocr_words(img, lang=lang, psm=7, extra=extra)
    if not words:
        return "", 0.0
    return " ".join(w.text for w in words), float(np.mean([w.conf for w in words]))
