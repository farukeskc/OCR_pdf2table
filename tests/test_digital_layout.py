"""Dijital (metin katmanlı) banka raporlarında görülen yerleşimler: kodlu bilanço, taşan/kayan etiketler,
seyrek dipnot sütunu, aynı sayfadaki ardışık tablolar. Tesseract gerektirmez."""
from pdf2table.confidence import score_table
from pdf2table.detect import detect_borderless
from pdf2table.models import Cell, Table, Word
from pdf2table.numbers import is_dash, parse_number
from pdf2table.structure import build_borderless
from pdf2table.textlayer import join_phrases

H = 10  # harf yüksekliği (piksel)


def _w(text, x0, y, width=None):
    return Word(text, x0, y, x0 + (width or 6 * len(text)), y + H, 100.0)


def _row(y, *items):
    return [_w(t, x, y) for t, x in items if t]


def _table(rows):
    cells = [Cell(i, j, t, conf=100.0, min_conf=100.0, bbox=(0, 0, 1, 1))
             for i, r in enumerate(rows) for j, t in enumerate(r)]
    for c in cells:
        c.alt_text = c.text
    return Table(page=1, index=1, kind="borderless", bbox=(0, 0, 1, 1), n_rows=len(rows), n_cols=len(rows[0]),
                 cells=cells)


# --------------------------------------------------------------------------- sayılar / metin katmanı
def test_double_dash_is_zero():
    assert is_dash("--") and is_dash("—") and is_dash(" - ") and not is_dash("-5")
    assert parse_number("--") is None


def test_join_phrases_keeps_labels_and_separates_columns():
    def raw(text, x0, x1, top=100):
        return {"text": text, "x0": x0, "x1": x1, "top": top, "bottom": top + 6}

    words = [raw("1.3", 88, 98), raw("Gerçeğe", 107, 132), raw("Uygun", 136, 155), raw("Gelire", 250, 267),
             raw("(5.I.c)", 272, 289), raw("64.033.176", 300, 335), raw("134.628.793", 344, 379)]
    words[3]["x0"] = 159  # iki yana yaslı satır: kelime aralığı ~0,5 harf yüksekliği
    out = [w["text"] for w in join_phrases(words)]
    assert out == ["1.3", "Gerçeğe Uygun Gelire", "(5.I.c)", "64.033.176", "134.628.793"]

    dates = [raw("31", 10, 17), raw("Mart", 18.5, 33), raw("2026", 34.5, 48)]
    assert [w["text"] for w in join_phrases(dates)] == ["31 Mart 2026"]
    # tutar, yanındaki kısa kelimeyle birleşmez ('Dth 243.812' kayması)
    assert [w["text"] for w in join_phrases([raw("Dth", 10, 22), raw("243.812", 23.5, 50)])] == ["Dth", "243.812"]


# --------------------------------------------------------------------------- toplam kontrolleri
def test_hierarchy_check_with_negative_item_and_duplicate_codes():
    rows = [
        ["", "Kalem", "TP", "YP", "Toplam"],
        ["I.", "FİNANSAL VARLIKLAR (Net)", "1.100", "200", "1.300"],
        ["1.1", "Nakit", "1.000", "100", "1.100"],
        ["1.2", "Bankalar", "150", "120", "270"],
        ["1.3", "Beklenen Zarar Karşılıkları (-)", "50", "20", "70"],
        ["II.", "KREDİLER", "500", "--", "500"],
        ["", "VARLIKLAR TOPLAMI", "1.600", "200", "1.800"],
        # ikinci dönem: aynı kodlar yeniden başlar (özkaynak değişim tablosu gibi)
        ["I.", "FİNANSAL VARLIKLAR (Net)", "30", "--", "30"],
        ["1.1", "Nakit", "10", "--", "10"],
        ["1.2", "Bankalar", "20", "--", "20"],
    ]
    t = _table(rows)
    score_table(t, spellcheck=False)
    kinds = {c["tür"] for c in t.checks}
    assert {"kalem toplamı", "satır toplamı"} <= kinds
    assert t.checks and all(c["sonuç"] == "tuttu" for c in t.checks), [c for c in t.checks if c["sonuç"] != "tuttu"]
    # kalem I. = 1.1 + 1.2 - 1.3, her iki dönemde de kendi bloğuyla
    assert sum(1 for c in t.checks if c["açıklama"].endswith("kalem I. = alt kalemlerinin toplamı")) == 3 + 2  # 2. dönemde YP hep tire


def test_formula_in_label_and_wrong_value_detected():
    rows = [
        ["", "Kalem", "Tutar"],
        ["", "A. YÜKÜMLÜLÜKLER (I+II)", "300"],
        ["I.", "GARANTİLER", "100"],
        ["II.", "TAAHHÜTLER", "200"],
        ["", "B. EMANETLER (III)", "50"],
        ["III.", "EMANET KIYMETLER", "50"],
        ["", "BİLANÇO DIŞI HESAPLAR TOPLAMI (A+B)", "999"],
    ]
    t = _table(rows)
    score_table(t, spellcheck=False)
    res = {c["açıklama"]: c["sonuç"] for c in t.checks}
    assert res["sütun 3: 'A. YÜKÜMLÜLÜKLER (I+II)' = (I+II)"] == "tuttu"
    assert res["sütun 3: 'BİLANÇO DIŞI HESAPLAR TOPLAMI (A+B)' = (A+B)"] == "TUTMADI"


def test_weighted_total_column_is_not_checked():
    # NSFR gibi: son sütunun başlığı 'Toplam' ama değerler ağırlıklı; satırların çoğu tutmaz → kontrol yok
    rows = [["", "a", "b", "Ağırlıklı Toplam"], ["x", "100", "200", "150"], ["y", "10", "20", "15"],
            ["z", "40", "60", "50"]]
    t = _table(rows)
    score_table(t, spellcheck=False)
    assert not [c for c in t.checks if c["tür"] == "satır toplamı"]


# --------------------------------------------------------------------------- satır/sütun yapısı
def _balance_words():
    # kod | etiket | dipnot | TP | YP  — etiket ikinci satıra taşıyor, değerler son satırda
    x_code, x_lab, x_note, x_tp, x_yp = 10, 60, 330, 420, 520
    return [
        *_row(0, ("Dipnot", x_note), ("TP", x_tp + 30), ("YP", x_yp + 30)),
        *_row(14, ("1.1", x_code), ("Nakit ve Nakit Benzerleri", x_lab), ("10.000", x_tp), ("5.000", x_yp)),
        # sayfa genişliğini dolduran etiketin ilk satırı; son kelimesi dipnot sütununun x aralığına taşıyor
        _w("Gerçeğe Uygun Değer Farkı Kâr Zarara Yansıtılan Finansal", x_lab, 28, width=330),
        *_row(42, ("1.2", x_code), ("Varlıklar", x_lab), ("(5.I.b)", x_note), ("2.000", x_tp), ("1.000", x_yp)),
        *_row(56, ("VARLIKLAR", x_lab)),  # kısa ara başlık: birleşmemeli
        *_row(70, ("1.3", x_code), ("Krediler", x_lab), ("(5.I.d)", x_note), ("7.000", x_tp), ("3.000", x_yp)),
        *_row(84, ("1.4", x_code), ("Diğer", x_lab), ("--", x_tp + 30), ("100", x_yp + 20)),
    ]


def test_wrapped_label_and_sparse_note_column():
    cells, nr, nc = build_borderless(_balance_words(), 600)
    grid = [["" for _ in range(nc)] for _ in range(nr)]
    for c in cells:
        grid[c.row][c.col] = c.text
    assert nc == 5, grid
    labels = [r[1] for r in grid]
    assert "Gerçeğe Uygun Değer Farkı Kâr Zarara Yansıtılan Finansal Varlıklar" in labels
    row = next(r for r in grid if r[0] == "1.2")
    assert row[2:] == ["(5.I.b)", "2.000", "1.000"]
    assert "VARLIKLAR" in labels  # ara başlık ayrı satır olarak kaldı
    assert next(r for r in grid if r[0] == "1.3")[2:] == ["(5.I.d)", "7.000", "3.000"]


def test_code_column_table_is_not_split_and_titles_are_cut():
    W, Hh = 600, 400
    words = [
        *_row(0, ("b.", 0), ("Parasal finansal araçlara uygulanan faiz oranları", 25)),  # bölüm başlığı (solda)
        *_row(30, ("Kalem", 30), ("TP", 420), ("YP", 520)),
        *_row(44, ("I.", 30), ("FİNANSAL VARLIKLAR", 60), ("1.000", 420), ("2.000", 520)),
        *_row(58, ("1.1", 30), ("Nakit", 60), ("400", 420), ("900", 520)),
        _w("1.1.1 Türev Finansal Varlıkların Gerçeğe Uygun Değer Farkı", 30, 72, width=320),  # tek parçalı satır
        *_row(86, ("Kâr Zarara Yansıtılan", 60), ("600", 420), ("1.100", 520)),
        *_row(100, ("1.2", 30), ("Bankalar", 60), ("600", 420), ("1.100", 520)),
        *_row(150, ("c.", 0), ("Önceki dönem bilgileri", 25)),  # yeni bölüm: tablo burada biter
        *_row(180, ("Kalem", 30), ("TP", 420), ("YP", 520)),
        *_row(194, ("Krediler", 60), ("5", 420), ("6", 520)),
        *_row(208, ("Mevduat", 60), ("7", 420), ("8", 520)),
        *_row(222, ("Diğer", 60), ("9", 420), ("1", 520)),
    ]
    dets = detect_borderless(words, (Hh, W), [])
    assert len(dets) == 2, [d.bbox for d in dets]
    first = dets[0].bbox
    assert first[1] > H and first[3] >= 100 + H - 1  # başlık dışarıda, tek parçalı satırda bölünmedi
