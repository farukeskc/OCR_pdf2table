from pdf2table.confidence import level, score_table, was_corrected
from pdf2table.models import Cell, Table


def _table(rows, alts=None, conf=95.0, kind="bordered"):
    cells = []
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            c = Cell(i, j, t, conf=conf, min_conf=conf, bbox=(0, 0, 1, 1))
            c.alt_text = (alts or {}).get((i, j), t)
            cells.append(c)
    return Table(page=1, index=1, kind=kind, bbox=(0, 0, 1, 1), n_rows=len(rows), n_cols=len(rows[0]), cells=cells)


def test_percent_decimal_lost_is_corrected_and_reported():
    # Kullanıcının örneği: '2.1%' OCR'da '21%' okunuyor (Tesseract güveni 88)
    rows = [["Cycle", "Stops"], ["a", "29.2%"], ["b", "9.5%"], ["c", "8.5%"], ["d", "21%"]]
    t = _table(rows, alts={(4, 1): "2.1%"})
    t.cell_at(4, 1).min_conf = 88.0
    score_table(t)
    c = t.cell_at(4, 1)
    assert c.text == "2.1%" and c.ocr_text == "21%"
    assert was_corrected(c) and c.score < 90


def test_disagreeing_readings_get_low_score():
    rows = [["Kalem", "2023"], ["A", "1.000"], ["B", "2.000"], ["C", "3.500"]]
    t = _table(rows, alts={(3, 1): "3.600"})
    score_table(t)
    assert level(t.cell_at(3, 1).score) == "düşük"
    assert any("ikinci okuma farklı" in f for f in t.cell_at(3, 1).flags)


def test_total_check_verifies_and_fixes():
    rows = [["Kalem", "2023"], ["A", "1.000"], ["B", "2.500"], ["Toplam", "3.500"]]
    t = _table(rows, conf=70.0)
    score_table(t)
    assert t.checks and t.checks[0]["sonuç"] == "tuttu"
    assert all(t.cell_at(r, 1).score >= 95 for r in (1, 2, 3))
    # OCR hatası: '2.500' -> '2.800'; ikinci okuma doğru → toplam kontrolüyle düzeltilir
    t = _table([["Kalem", "2023"], ["A", "1.000"], ["B", "2.800"], ["Toplam", "3.500"]],
               alts={(2, 1): "2.500"})
    score_table(t)
    assert t.cell_at(2, 1).text == "2.500" and was_corrected(t.cell_at(2, 1))


def test_turkish_character_fix():
    t = _table([["Kalem", "2023"], ["Makine ve techizat", "1.000"], ["Donen varlıklar", "2.000"], ["X", "5"]])
    score_table(t)
    assert t.cell_at(1, 0).text == "Makine ve teçhizat"
    assert t.cell_at(2, 0).text == "Dönen varlıklar"
