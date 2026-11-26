"""Metin katmanı onarımları ve büyük tablolarda ikinci okuma (Vestel entegre raporunda görülen durumlar)."""
import numpy as np
import pytest

from pdf2table import confidence
from pdf2table.confidence import score_table
from pdf2table.models import Cell, Table, Word
from pdf2table.pipeline import drop_hidden_words
from pdf2table.structure import build_borderless
from pdf2table.textlayer import BROKEN as B
from pdf2table.textlayer import join_phrases, repair_digit_separators


def _chars(s, font="LeagueSpartan-Bold", width=3.03, size=10):
    return [{"text": ch, "fontname": font, "x0": 0, "x1": width if ch == B else 5, "size": size} for ch in s]


def test_broken_separator_repaired_by_glyph_width():
    refs = {"LeagueSpartan-Bold": {".": 0.303, ",": 0.29}}
    assert repair_digit_separators(_chars(f"1{B}057{B}394"), refs) == "1.057.394"
    assert repair_digit_separators(_chars(f"12{B}5", width=2.9), refs) == "12,5"


def test_broken_separator_repaired_by_format_without_reference():
    assert repair_digit_separators(_chars(f"31{B}12{B}2025"), {}) == "31.12.2025"
    assert repair_digit_separators(_chars(f"33{B}545{B}627{B}500"), {}) == "33.545.627.500"
    assert repair_digit_separators(_chars(f"(1{B}234{B}56)"), {}) == "(1.234,56)"
    assert repair_digit_separators(_chars(f"7{B}"), {}) == "7."
    # belirsiz: '99,9' mu '99.9' mu? bozuk kalır, pipeline OCR ile okur
    assert repair_digit_separators(_chars(f"99{B}9"), {}) == f"99{B}9"
    assert repair_digit_separators(_chars(f"A{B}B"), {}) == f"A{B}B"


def test_words_without_space_char_between_are_separate_columns():
    def raw(text, x0, x1):
        return {"text": text, "x0": x0, "x1": x1, "top": 100, "bottom": 106}

    words = [raw("Transfer", 300, 330), raw("varlık", 335, 355), raw("değer", 356.5, 375)]
    spaces = [{"x0": 355, "x1": 356.5, "top": 100}]  # yalnız 'varlık' ile 'değer' arasında boşluk karakteri var
    assert [w["text"] for w in join_phrases(words, spaces)] == ["Transfer", "varlık değer"]
    assert [w["text"] for w in join_phrases(words)] == ["Transfer varlık değer"]  # boşluk bilgisi yoksa eski kural


def test_hidden_text_is_dropped():
    img = np.full((200, 400), 255, np.uint8)
    img[40:60, 20:120] = 0  # görünen kelime
    img[40:60, 200:300] = 255  # beyaz kutuyla örtülü kelimenin yeri: boş
    visible, hidden = Word("1.234", 20, 40, 120, 60), Word("46.078.338", 200, 40, 300, 60)
    for x in range(22, 118, 6):
        img[44:56, x:x + 3] = 255  # harf aralıkları
    assert drop_hidden_words(img, [visible, hidden]) == [visible]


def test_second_reading_is_split_into_batches(monkeypatch):
    calls = []

    def fake_ocr(canvas, lang, psm):
        calls.append(canvas.shape[0])
        assert canvas.shape[0] <= confidence.MAX_CANVAS_H
        return []

    monkeypatch.setattr(confidence, "ocr_words", fake_ocr)
    img = np.full((60 * 400, 300), 255, np.uint8)
    cells = [Cell(i, 0, "100", bbox=(10, 60 * i + 5, 200, 60 * i + 55)) for i in range(400)]
    confidence.second_reading(img, cells, "tur")
    assert len(calls) > 1  # tek görüntü Tesseract sınırını aşardı ('Image too large')
    assert all(c.alt_text == "" for c in cells)


# --------------------------------------------------------------------------- yapı ve kontroller
def _w(text, x, y, bold=False, width=None):
    return Word(text, x, y, x + (width or 6 * len(text)), y + 10, 100.0, bold)


def test_bold_heading_is_not_merged_into_first_item():
    words = [
        _w("1 Ocak", 400, 0, True), _w("31 Aralık", 520, 0, True),
        _w("Maliyet / yeniden değerlenmiş değer çok uzun başlık", 10, 14, True, width=330),
        _w("Arsalar", 10, 28), _w("33.749.381", 400, 28), _w("30.875.996", 520, 28),
        _w("Binalar", 10, 42), _w("22.886.365", 400, 42), _w("23.308.119", 520, 42),
        _w("Taşıtlar uzun etiket", 10, 56), _w("118.668", 400, 56), _w("113.772", 520, 56),
    ]
    cells, nr, nc = build_borderless(words, 600)
    labels = [c.text for c in cells if c.col == 0]
    assert "Arsalar" in labels and any(t.startswith("Maliyet") for t in labels)


def test_numeric_formula_in_label_and_rounding_on_text_layer():
    rows = [
        ["Kalem", "USD", "EUR"],
        ["1. Ticari Alacaklar", "100", "10"],
        ["2a. Parasal Varlıklar", "50", "5"],
        ["4. Dönen Varlıklar (1+2a)", "150", "15"],
        ["7. Diğer", "20", "--"],
        ["9. Toplam Varlıklar (4+7)", "171", "15"],  # USD'de kaynağın kendi yuvarlama farkı (+1)
    ]
    cells = [Cell(i, j, t, conf=100.0, min_conf=100.0, bbox=(0, 0, 1, 1)) for i, r in enumerate(rows)
             for j, t in enumerate(r)]
    for c in cells:
        c.alt_text = c.text
    t = Table(page=1, index=1, kind="borderless", bbox=(0, 0, 1, 1), n_rows=len(rows), n_cols=3, cells=cells)
    score_table(t, spellcheck=False, rounding=1.0)
    res = {c["açıklama"]: c["sonuç"] for c in t.checks}
    assert res["sütun 2: '4. Dönen Varlıklar (1+2a)' = (1+2a)"] == "tuttu"
    assert res["sütun 2: '9. Toplam Varlıklar (4+7)' = (4+7)"] == "tuttu"
    # OCR'da tolerans yok: aynı fark hata sayılır
    for c in t.cells:
        c.flags.clear()
    t.checks.clear()
    score_table(t, spellcheck=False, rounding=0.0)
    res = {c["açıklama"]: c["sonuç"] for c in t.checks}
    assert res["sütun 2: '9. Toplam Varlıklar (4+7)' = (4+7)"] == "TUTMADI"


@pytest.mark.parametrize("first,second,merged", [
    ("Özkaynak Yöntemiyle Değerlenen Yatırımların", "Zararlarından Paylar", True),  # tamlayan eki
    ("ii. B ve C maddeleri kapsamına girmeyen", "lehine vermiş olduğu tutar", True),
    ("Altın", "Gümüş", False),
])
def test_wrapped_label_rules(first, second, merged):
    words = [_w("2025", 420, 0), _w("2024", 520, 0),
             _w("Hasılat", 10, 14), _w("138.249.521", 400, 14), _w("186.831.127", 500, 14),
             _w(first, 10, 28), _w(second, 10, 42), _w("(3.599.263)", 400, 42), _w("(4.601.791)", 500, 42),
             _w("Diğer", 10, 56), _w("1.000", 400, 56), _w("2.000", 500, 56)]
    cells, nr, nc = build_borderless(words, 600)
    labels = [c.text for c in cells if c.col == 0 and c.text]
    assert (f"{first} {second}" in labels) == merged, labels
