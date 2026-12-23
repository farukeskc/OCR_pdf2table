"""Sütun başlıkları (üst başlık + alt başlıklar, tekrarlanan başlık, Notlar sütunu) ve ayraç tutarlılığı.
Tesseract gerektirmez."""
import numpy as np

from pdf2table.confidence import score_table
from pdf2table.header import inherit_header, is_date_like, is_value
from pdf2table.imaging import LineMasks
from pdf2table.models import Cell, Table, Word
from pdf2table.numbers import harmonize_separators, number_style, parse_number
from pdf2table.structure import build_bordered, build_borderless

H = 10


def _w(text, x0=None, y=0, x1=None, cx=None):
    width = 6 * len(text)
    x0 = x1 - width if x1 is not None else (cx - width / 2 if cx is not None else x0)
    return Word(text, x0, y, x0 + width, y + H, 100.0)


def _grid(words, width=900, masks=None):
    cells, nr, nc = build_borderless(words, width, masks=masks)
    g = [["" for _ in range(nc)] for _ in range(nr)]
    for c in cells:
        g[c.row][c.col] = c.text
    return g, cells


def _body(y, label, values, rights):
    return [_w(label, 0, y)] + [_w(v, y=y, x1=r) for v, r in zip(values, rights)]


def _masks(shape, hlines=(), vlines=()):
    h, v = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    for y, x0, x1 in hlines:
        h[y:y + 2, x0:x1] = 255
    for x, y0, y1 in vlines:
        v[y0:y1, x:x + 2] = 255
    return LineMasks(h, v)


def test_dates_are_headers_not_values():
    assert all(map(is_date_like, ["2025", "(31/03/2026)", "(01/01-31/03/2026)", "31.12.2025", "1 Ocak - 31 Aralık 2025"]))
    assert not any(map(is_date_like, ["1.234", "31 adet", "12,50", "-"]))
    assert is_value("1.234") and is_value("--") and not is_value("2025") and not is_value("3-12 Ay")


# --------------------------------------------------------------------------- üst başlık → alt başlıklar
R6 = [360, 450, 540, 640, 730, 820]


def _group_words():
    ws = [_w("CARİ DÖNEM", y=0, cx=430), _w("ÖNCEKİ DÖNEM", y=0, cx=710),
          _w("VARLIKLAR", 0, 15), _w("(31/03/2026)", y=15, cx=430), _w("(31/12/2025)", y=15, cx=710)]
    ws += [_w(t, y=30, x1=r) for t, r in zip(["TP", "YP", "Toplam"] * 2, R6)]
    for i, lab in enumerate(["Nakit", "Bankalar", "Krediler", "Diğer"]):
        ws += _body(50 + 15 * i, lab, ["1.100", "2.200", "3.300"] * 2, R6)
    return ws


def test_group_header_repeated_over_each_subheader():
    g, _ = _grid(_group_words())
    a, b = "CARİ DÖNEM (31/03/2026)", "ÖNCEKİ DÖNEM (31/12/2025)"
    assert g[0] == ["VARLIKLAR", f"{a} TP", f"{a} YP", f"{a} Toplam", f"{b} TP", f"{b} YP", f"{b} Toplam"]
    assert g[1] == ["Nakit"] + ["1.100", "2.200", "3.300"] * 2


def test_group_header_span_taken_from_rule():
    # ortalanmamış, sola dayalı üst başlık: kapsamı altındaki çizgi belirler; 'Toplam' grubun dışında
    rights = [360, 450, 540]
    ws = [_w("Vadeli", 310, 0)] + [_w(t, y=20, x1=r) for t, r in zip(["Kısa", "Uzun", "Toplam"], rights)]
    for i, lab in enumerate(["Nakit", "Bankalar", "Krediler"]):
        ws += _body(40 + 15 * i, lab, ["1.100", "2.200", "3.300"], rights)
    g, _ = _grid(ws, masks=_masks((120, 900), hlines=[(14, 305, 452)]))
    assert g[0] == ["", "Vadeli Kısa", "Vadeli Uzun", "Toplam"]


def test_multiline_header_of_single_column_is_not_a_group():
    rights = [360, 460, 560]
    ws = [_w("Sermaye", y=0, x1=460), _w("Ödenmiş", y=12, x1=360), _w("Düzeltme", y=12, x1=460),
          _w("Sermaye", y=24, x1=360), _w("Farkları", y=24, x1=460), _w("Toplam", y=24, x1=560)]
    for i, lab in enumerate(["Nakit", "Bankalar", "Krediler"]):
        ws += _body(45 + 15 * i, lab, ["1.100", "2.200", "3.300"], rights)
    g, _ = _grid(ws)
    assert g[0] == ["", "Ödenmiş Sermaye", "Sermaye Düzeltme Farkları", "Toplam"]


def test_bordered_span_repeated_over_subcolumns():
    # 2 satırlık başlık: '2024' ve '2025' ikişer sütunu kapsıyor
    xs, ys = [0, 200, 280, 360, 440, 520], [0, 30, 60, 90, 120]
    v = [(x, 0, 122) for x in (0, 200, 360, 520)] + [(x, 30, 122) for x in (280, 440)]
    masks = _masks((124, 524), hlines=[(0, 0, 522), (30, 200, 522), (60, 0, 522), (90, 0, 522), (120, 0, 522)], vlines=v)
    ws = [_w("Çalışanlar", 10, 25), _w("2024", y=10, cx=280), _w("2025", y=10, cx=440)]
    ws += [_w(t, y=40, cx=c) for t, c in zip(["Kadın", "Erkek"] * 2, (240, 320, 400, 480))]
    for y, lab in ((70, "Beyaz"), (100, "Mavi")):
        ws += [_w(lab, 10, y)] + [_w(t, y=y, cx=c) for t, c in zip(["11", "12", "13", "14"], (240, 320, 400, 480))]
    cells, nr, nc = build_bordered(ws, masks, (124, 524))
    rows = [[c.text for c in cells if c.row == r] for r in range(nr)]
    assert rows == [["Çalışanlar", "2024 Kadın", "2024 Erkek", "2025 Kadın", "2025 Erkek"],
                    ["Beyaz", "11", "12", "13", "14"], ["Mavi", "11", "12", "13", "14"]]
    assert len(xs) == nc + 1 and len(ys) == nr + 2


# --------------------------------------------------------------------------- aynı başlıklı ikinci blok / tablo
def test_header_repeated_for_second_period_block():
    rights = [360, 460]
    ws = [_w("Sermaye", y=0, x1=360), _w("Toplam", y=0, x1=460), _w("ÖNCEKİ DÖNEM", 0, 20)]
    ws += _body(35, "Açılış", ["1.100", "2.200"], rights) + _body(50, "Kapanış", ["1.300", "2.400"], rights)
    ws += [_w("CARİ DÖNEM", 0, 75)]
    ws += _body(90, "Açılış", ["1.500", "2.600"], rights) + _body(105, "Kapanış", ["1.700", "2.800"], rights)
    g, cells = _grid(ws)
    head = ["", "Sermaye", "Toplam"]
    assert [i for i, r in enumerate(g) if r == head] == [0, 4]
    assert g[5][0] == "CARİ DÖNEM"
    assert {c.row for c in cells if c.repeated} == {4}


def _tbl(rows, rights, y0, header):
    cells = []
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            y = y0 + 15 * i
            box = (0, y, 6 * len(t), y + H) if j == 0 else (rights[j - 1] - 6 * len(t), y, rights[j - 1], y + H)
            cells.append(Cell(i, j, t, conf=100.0, bbox=box, header=header and i == 0))
    return Table(1, 1, "borderless", (0, 0, 1, 1), n_rows=len(rows), n_cols=len(rows[0]), cells=cells)


def test_lower_table_inherits_header_only_when_columns_match():
    top = [["", "Cari Dönem", "Önceki Dönem"], ["Nakit", "1.100", "2.200"], ["Banka", "3.300", "4.400"]]
    low = [["Krediler", "5.500", "6.600"], ["Diğer", "7.700", "8.800"]]
    a, b = _tbl(top, [400, 500], 0, True), _tbl(low, [400, 500], 80, False)
    assert inherit_header(b, a, H)
    assert b.grid() == [["", "Cari Dönem", "Önceki Dönem"]] + low
    assert not inherit_header(b, a, H)  # artık kendi başlığı var
    assert not inherit_header(_tbl(low, [460, 700], 80, False), a, H)  # sütunlar hizalı değil
    assert not inherit_header(_tbl(low, [400, 500], 600, False), a, H)  # çok uzakta
    assert not inherit_header(_tbl([r[:2] for r in low], [400], 80, False), a, H)  # sütun sayısı farklı


# --------------------------------------------------------------------------- Notlar sütunu
def test_empty_notes_column_is_kept_separate():
    rights = [420, 520]
    ws = [_w("Ödenmiş", y=0, x1=420), _w("Toplam", y=12, x1=520), _w("Notlar", 300, 12), _w("Sermaye", y=12, x1=420)]
    for i, lab in enumerate(["Açılış", "Transferler", "Kapanış"]):
        ws += _body(30 + 15 * i, lab, ["11.100", "22.200"], rights)
    g, _ = _grid(ws)
    assert g[0] == ["", "Notlar", "Ödenmiş Sermaye", "Toplam"]
    assert g[1] == ["Açılış", "", "11.100", "22.200"]


def test_notes_values_and_long_label_do_not_mix():
    rights = [420, 520]
    ws = [_w("Notlar", 300, 0), _w("2025", y=0, x1=420), _w("2024", y=0, x1=520)]
    ws += _body(20, "Hasılat", ["11.100", "22.200"], rights) + [_w("23", y=20, cx=318)]
    # OCR'da kelimeler ayrı ayrı gelir; etiketin son kelimesi Notlar sütununun altına taşıyor
    x = 0
    for t in "Avans Ödemelerinden Kaynaklanan Uzun Vadeli Nakit".split():
        ws.append(_w(t, x, 35))
        x += 6 * len(t) + 4
    ws += [_w("5.500", y=35, x1=420), _w("6.600", y=35, x1=520)]
    ws += _body(50, "Diğer", ["7.700", "8.800"], rights)
    g, _ = _grid(ws)
    assert g[0] == ["", "Notlar", "2025", "2024"]
    assert g[1] == ["Hasılat", "23", "11.100", "22.200"]
    assert g[2] == ["Avans Ödemelerinden Kaynaklanan Uzun Vadeli Nakit", "", "5.500", "6.600"]


def test_short_body_rows_stay_separate():
    rights = [400, 500]
    ws = [_w("31.03.2026", y=0, x1=400), _w("31.03.2026", y=0, x1=500), _w("Eski", y=12, x1=400), _w("Yeni", y=12, x1=500)]
    ws += _body(30, "Durdurulan faaliyetler dönem net k/z", ["12.364", "--"], rights)
    ws += _body(42, "Net Kâr", ["--", "19.117"], rights)
    g, _ = _grid(ws)
    assert g == [["", "31.03.2026 Eski", "31.03.2026 Yeni"],
                 ["Durdurulan faaliyetler dönem net k/z", "12.364", "--"], ["Net Kâr", "--", "19.117"]]


def test_ocr_label_not_split_and_rule_debris_ignored():
    # OCR: her satırda ilk kelime aynı yerde bitiyor; bazı satırlarda çizgi kırıntısı '—' okunmuş
    rights, ws = [420, 560], [_w("2025", y=0, x1=420), _w("2024", y=0, x1=560)]
    for i, (a, b) in enumerate([("Alınan", "Faizler"), ("Ödenen", "Faizler"), ("Alınan", "Ücretler"), ("Verilen", "Ücretler"),
                                ("Alınan", "Primler"), ("Ödenen", "Primler"), ("Alınan", "Kiralar"), ("Ödenen", "Kiralar")]):
        y = 20 + 15 * i
        ws += [_w(a, y=y, x1=60), _w(b, 66, y), _w("1.100", y=y, x1=420), _w("2.200", y=y, x1=560)]
        if i < 2:
            ws.append(_w("—", 460, y))
    g, _ = _grid(ws)
    assert g[0] == ["", "2025", "2024"]
    assert g[1] == ["Alınan Faizler", "1.100", "2.200"] and all(len(r) == 3 for r in g)


# --------------------------------------------------------------------------- virgül / nokta tutarlılığı
def test_lost_thousands_separator_is_not_a_decimal():
    # faiz sütunu virgüllü ondalık; tutar sütununda bir nokta okunamamış: '18.210447' ondalık değildir
    rows = [["Para birimi", "Faiz (%)", "2023"], ["TL", "42,50", "18.210447"], ["USD", "7,25", "9.874.118"],
            ["Avro", "6,10", "4.033.835"], ["Toplam", "", "32.118.400"]]
    t = Table(1, 1, "borderless", (0, 0, 10, 10), n_rows=5, n_cols=3, cells=
              [Cell(r, c, x, conf=95, min_conf=95) for r, row in enumerate(rows) for c, x in enumerate(row)])
    score_table(t, spellcheck=False)
    assert t.cell_at(1, 2).text == "18.210.447"


def test_background_strip_beside_light_text_is_not_a_rule():
    import cv2
    from pdf2table.imaging import ruling_lines
    g = np.full((400, 1200), 90, np.uint8)
    cv2.rectangle(g, (100, 100), (400, 125), 170, -1)  # koyu zeminde açık renkli yazı satırı
    g[300:303, 100:400] = 55                           # gerçek çizgi
    m = ruling_lines(g)
    assert m.horizontal[126:140, 150:350].any()        # şerit genel maskede var
    assert not m.thin_horizontal[:290].any() and m.thin_horizontal[296:308, 150:350].any()


def test_harmonize_separators():
    h = harmonize_separators
    assert h(["%0,85", "%0,60", "%0.44", "%0,40", "%3"]) == {2: "%0,44"}
    assert h(["1,234", "5,678", "3.456", "12,345"]) == {2: "3,456"}
    assert h(["1.234", "5.678", "3.456", "12,345"]) == {3: "12.345"}
    assert h(["52,77", "47,23", "1,5", "1.234"]) == {}  # ondalık virgül + binlik nokta: tutarlı
    assert h(["1.234", "2.345", "5.678", "0,345"]) == {}
    assert h(["1,5", "2.5"]) == {}  # çoğunluk yok


def test_number_style():
    assert number_style(["1,234", "5,678", "12,345"]) == "en"
    assert number_style(["1.234", "52,77"]) == "tr"
    assert parse_number("1,234,567") == 1234567
    assert parse_number("(1,234)", "en") == -1234 and parse_number("1,234") == 1.234


def test_deviating_separator_fixed_and_reported():
    rows = [["", "2025"], ["a", "10,50"], ["b", "20,25"], ["c", "30.75"], ["d", "40,10"], ["Toplam", "101,60"]]
    t = _tbl(rows, [400], 0, True)
    score_table(t, spellcheck=False)
    c = t.cell_at(3, 1)
    assert c.text == "30,75" and c.ocr_text == "30.75"
    assert any("ayraç tablonun biçimine uyduruldu" in f for f in c.flags)
    assert [k["sonuç"] for k in t.checks] == ["tuttu"]


def test_comma_grouped_table_sums():
    rows = [["", "2025"], ["a", "1,100"], ["b", "2,200"], ["c", "3.300"], ["d", "4,400"], ["Toplam", "11,000"]]
    t = _tbl(rows, [400], 0, True)
    score_table(t, spellcheck=False)
    assert t.number_style == "en" and t.cell_at(3, 1).text == "3,300"
    assert [k["sonuç"] for k in t.checks] == ["tuttu"]
