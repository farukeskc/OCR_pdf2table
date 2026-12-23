"""Ara dönem konsolide raporlarında görülen yerleşimler: altı çizili üst başlık, gövdede yeniden başlayan başlık,
şirket listeleri, sütuna taşan etiketler ve OCR'ın tam sayfada atladığı yazılar. Tesseract gerektirmez."""
import cv2
import numpy as np

from pdf2table import pipeline
from pdf2table.detect import detect_borderless
from pdf2table.imaging import LineMasks
from pdf2table.models import Word
from pdf2table.ocr import fix_months
from pdf2table.structure import build_borderless

H = 10


def _w(text, x0=None, y=0, x1=None):
    width = 6 * len(text)
    x0 = x1 - width if x1 is not None else x0
    return Word(text, x0, y, x0 + width, y + H, 100.0)


def _row(y, label, values, rights):
    return ([_w(label, 0, y)] if label else []) + [_w(v, y=y, x1=r) for v, r in zip(values, rights) if v]


def _grid(words, width=900, masks=None):
    cells, nr, nc = build_borderless(words, width, masks=masks)
    g = [["" for _ in range(nc)] for _ in range(nr)]
    for c in cells:
        g[c.row][c.col] = c.text
    return g


# --------------------------------------------------------------------------- başlıklar
def test_underlined_group_header_covers_only_columns_above_its_rule():
    # çizgi 400-700 arasında: ucu soldaki 'Primler' sütununa değer ama onu kapsamaz
    rights = [300, 410, 500, 600, 700, 800]
    ws = [_w("Sınıflandırılacak", 500, 0)]
    ws += _row(20, "", ["Sermaye", "Primler", "Çevrim", "Riskten", "Değer", "Toplam"], rights)
    for i, lab in enumerate(["Dönem başı", "Transferler", "Kar payları", "Dönem sonu"]):
        ws += _row(45 + 15 * i, lab, ["1.100", "2.200", "3.300", "4.400", "5.500", "6.600"], rights)
    h = np.zeros((120, 900), np.uint8)
    h[12:14, 400:702] = 255
    head = _grid(ws, masks=LineMasks(h, np.zeros_like(h)))[0]
    assert head == ["", "Sermaye", "Primler", "Sınıflandırılacak Çevrim", "Sınıflandırılacak Riskten",
                    "Sınıflandırılacak Değer", "Toplam"]


def test_header_restarting_inside_body_becomes_header_row():
    rights = [500, 700]
    ws = _row(0, "", ["30 Eylül 2026", "31 Aralık 2025"], rights)
    for i, lab in enumerate(["Satışlar", "Alımlar", "Diğer"]):
        ws += _row(20 + 15 * i, lab, ["1.100", "2.200"], rights)
    ws += _row(75, "", ["30 Eylül 2025", "31 Aralık 2024"], rights)
    for i, lab in enumerate(["Satışlar", "Alımlar", "Diğer"]):
        ws += _row(95 + 15 * i, lab, ["3.100", "4.200"], rights)
    g = _grid(ws)
    assert ["", "30 Eylül 2026", "31 Aralık 2025"] in g and ["", "30 Eylül 2025", "31 Aralık 2024"] in g
    assert len(g) == 8


def test_adjacent_dates_stay_in_their_own_columns():
    rights = [500, 590]
    ws = [_w("30", 422), _w("Eylül", 437), _w("2026", 470), _w("31", 497), _w("Aralık", 512), _w("2025", 552)]
    for i in range(4):
        ws += _row(20 + 15 * i, f"Kalem {i}", ["1.100", "2.200"], rights)
    assert _grid(ws)[0] == ["", "30 Eylül 2026", "31 Aralık 2025"]


def test_section_title_above_header_is_not_part_of_it():
    rights = [500, 700]
    ws = [_w("NOT 10 - STOKLAR", 0, 0)] + _row(20, "", ["30 Eylül 2026", "31 Aralık 2025"], rights)
    for i, lab in enumerate(["İlk madde", "Mamuller", "Ticari mallar"]):
        ws += _row(40 + 15 * i, lab, ["1.100", "2.200"], rights)
    assert _grid(ws)[0] == ["", "30 Eylül 2026", "31 Aralık 2025"]


def test_sentence_case_subheading_is_not_glued_to_next_item():
    rights = [600, 750]
    ws = _row(0, "", ["30 Eylül 2026", "31 Aralık 2025"], rights)
    ws += [_w("Yatırım faaliyetlerinden elde edilen gelirler", 0, 20)]
    ws += _row(34, "Bağlı ortaklık satış karı", ["3.030", "40"], rights)
    ws += [_w("Borçlanma senetleri:", 0, 48)]
    ws += _row(62, "Devlet tahvilleri", ["305", "337"], rights) + _row(76, "Eurobond", ["148", "176"], rights)
    labels = [r[0] for r in _grid(ws)]
    assert labels == ["", "Yatırım faaliyetlerinden elde edilen gelirler", "Bağlı ortaklık satış karı",
                      "Borçlanma senetleri:", "Devlet tahvilleri", "Eurobond"]


def test_label_word_reaching_notes_column_returns_to_label():
    rights = [400, 560, 700]
    ws = _row(0, "", ["Notlar", "30 Eylül 2026", "31 Aralık 2025"], rights)
    items = [("Hasılat", "4"), ("Finansman geliri öncesi faaliyet", "karı"), ("Finansman gelirleri", "23"),
             ("Finansman giderleri", "23"), ("Vergi gideri", "21")]
    for i, (lab, note) in enumerate(items):
        ws += _row(20 + 15 * i, lab, [note, "1.100", "2.200"], rights)
    g = _grid(ws)
    assert g[2] == ["Finansman geliri öncesi faaliyet karı", "", "1.100", "2.200"] and g[3][1] == "23"


# --------------------------------------------------------------------------- tespit
def test_label_reaching_value_columns_does_not_split_table():
    rights = [370, 500, 600, 700]
    ws = []
    for i in range(4):
        ws += _row(15 * i, f"Kalem {i}", ["1.100", "2.200", "3.300", "4.400"], rights)
    # etiket ilk tutar sütununun soluna (340) kadar uzanıyor
    ws.append(Word("Yurt dışındaki işletmeye ilişkin net yatırım riskinden", 0, 60, 345, 70, 100.0))
    ws += _row(75, "ile ilgili gelir/(gider)", ["(176)", "(200)", "(9.772)", "(24.334)"], rights)
    for i in range(3):
        ws += _row(90 + 15 * i, f"Kalem {i}", ["1.100", "2.200", "3.300", "4.400"], rights)
    dets = detect_borderless(ws, (400, 900), [])
    assert len(dets) == 1 and dets[0].bbox[3] >= 130


def test_total_below_gap_is_kept_but_page_number_is_not():
    ws = []
    for i, v in enumerate(["45,14", "18,33", "7,29", "29,24"]):
        ws += _row(15 * i, f"Ortak {i}", [v], [700])
    total = detect_borderless(ws + [_w("100,00", y=75, x1=700)], (400, 900), [])
    page = detect_borderless(ws + [_w("34", y=75, x1=700)], (400, 900), [])
    assert total[0].bbox[3] >= 85 and page[0].bbox[3] < 75


def test_centered_page_number_touching_table_is_excluded():
    ws = []
    for i in range(6):
        ws += _row(280 + 15 * i, f"Ortaklık {i}", ["48,53", "49,98", "100,00"], [350, 460, 700])
    (det,) = detect_borderless(ws + [_w("20", 444, 374)], (400, 900), [])
    assert det.bbox[3] < 374


def test_company_list_without_amounts_is_a_table_but_prose_is_not():
    rows = [("Automecanica S.A.", "Romanya", "Üretim"), ("Cronus Finance", "İrlanda", "Finans"),
            ("Otokar Europe", "Fransa", "Satış"), ("Otokoç Hungary", "Macaristan", "Kiralama"),
            ("Token Services", "Romanya", "Ödeme")]
    ws = [w for i, (a, b, c) in enumerate(rows) for w in (_w(a, 0, 15 * i), _w(b, 400, 15 * i), _w(c, y=15 * i, x1=700))]
    assert len(detect_borderless(ws, (400, 900), [])) == 1
    g = _grid(ws)
    assert len(g) == 5 and g[1] == ["Cronus Finance", "İrlanda", "Finans"]
    prose = [_w(t, x, 15 * i) for i in range(6) for x, t in
             ((0, "ve bağlı ortaklıkların faaliyet"), (300, "gösterdiği ülkelerde yürürlükte"), (600, "olan mevzuata göre belirlenen"))]
    assert detect_borderless(prose, (400, 900), []) == []


# --------------------------------------------------------------------------- OCR onarımları
def test_misread_month_is_fixed_only_inside_a_date():
    def fix(t):
        return " ".join(w.text for w in fix_months([_w(x, 0) for x in t.split()]))

    assert fix("30 Evlül 2026") == "30 Eylül 2026" and fix("30 Eyliil 30 Eyliil") == "30 Eylül 30 Eylül"
    assert fix("31 Arahk 2025") == "31 Aralık 2025" and fix("30 EYLUL 2025") == "30 EYLÜL 2025"
    for same in ("2 Kısım 5", "5 Adet 3", "3 Marka 2025", "Sayın Evlül 2026"):
        assert fix(same) == same


def _digits(text):
    """Tırnaksız fontla basılmış rakamlar ve kelime kutusu."""
    img = np.full((80, 60 * len(text)), 255, np.uint8)
    for i, ch in enumerate(text):
        cv2.putText(img, ch, (10 + 50 * i, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 4)
    ys, xs = np.where(img < 128)
    return img, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def test_seven_read_as_one_is_fixed_from_glyph_shape():
    img, box = _digits("775")
    out = pipeline.fix_one_seven(img, [Word("715", *box, 90.0)])[0]
    assert out.text == "775" and out.fix.startswith("7/1 ayrımı")
    img, box = _digits("115")
    assert pipeline.fix_one_seven(img, [Word("115", *box, 90.0)])[0].text == "115"


def test_words_skipped_by_full_page_ocr_are_read_separately(monkeypatch):
    page = np.full((400, 900), 255, np.uint8)
    cv2.putText(page, "6.295", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 3)
    cv2.putText(page, "5.765", (700, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 3)
    seen = [Word("6.295", 498, 74, 592, 104, 96.0)]

    def fake(sheet, **_):  # tabakadaki tek yazının kutusunu döndürür
        ys, xs = np.where(sheet < 128)
        return [Word("5.765", xs.min(), ys.min(), xs.max(), ys.max(), 95.0)]

    monkeypatch.setattr(pipeline, "ocr_words", fake)
    (w,) = pipeline.recover_missed_words(page, seen, "tur")
    assert w.text == "5.765" and abs(w.x0 - 700) < 8 and abs(w.y1 - 100) < 8
    assert pipeline.recover_missed_words(page, seen + [w], "tur") == []


def test_column_of_dashes_is_recovered():
    page = np.full((400, 900), 255, np.uint8)
    seen = []
    for i in range(4):
        seen.append(Word("5.578", 500, 50 + 50 * i, 590, 80 + 50 * i, 96.0))
        page[66 + 50 * i:70 + 50 * i, 780:792] = 0
    page[300:304, 100:112] = 0  # tutar satırında olmayan leke
    out = pipeline.recover_missed_words(page, seen, "tur")
    assert [w.text for w in out] == ["-"] * 4 and all(abs(w.x1 - 792) <= 1 for w in out)


def test_dash_without_ink_is_dropped_but_tight_boxed_dash_is_kept():
    page = np.full((100, 300), 255, np.uint8)
    page[48:52, 200:212] = 0
    words = [Word("Türkiye", 10, 30, 90, 70, 96.0), Word("—", 110, 26, 125, 74, 86.0), Word("-", 200, 48, 212, 52, 93.0)]
    assert [w.text for w in pipeline._drop_phantom_dashes(page, words)] == ["Türkiye", "-"]


def test_crop_edge_does_not_cut_through_text_lines():
    above, first = Word("Açıklama", 10, 80, 90, 110, 96.0), Word("Tutar", 10, 118, 60, 148, 96.0)
    y0, y1 = pipeline._whole_lines([above, first, Word("Son", 10, 280, 50, 310, 96.0)], 0, 105, 200, 300)
    assert 110 < y0 <= 118 and y1 >= 310
