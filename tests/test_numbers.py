from pdf2table.numbers import clean_cell_text, looks_numeric, parse_number


def test_parse_turkish_numbers():
    assert parse_number("1.234.567") == 1234567
    assert parse_number("(12.345)") == -12345
    assert parse_number("42,50") == 42.5
    assert parse_number("-") is None
    assert parse_number("Ticari alacaklar") is None
    assert parse_number("1.234,56") == 1234.56


def test_ocr_fixes():
    assert parse_number("1.2O4.559") == 1204559
    assert parse_number("(1.555.144") == -1555144


def test_clean_cell_text():
    assert clean_cell_text("— 10.744.678") == "10.744.678"
    assert clean_cell_text("o (1.544.492)") == "(1.544.492)"
    assert clean_cell_text("Ticari alacaklar") == "Ticari alacaklar"
    assert looks_numeric("(62.489)")
