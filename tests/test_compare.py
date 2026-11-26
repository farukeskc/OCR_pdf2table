"""Kıyas sayfası: ölçüler, hata listesi ve HTML çıktısı (Tesseract gerektirmez)."""
import json

import pytest

from pdf2table.cli import main
from pdf2table.compare import compare, write_html


def _cell(r, c, text, score=95.0, **kw):
    return {"row": r, "col": c, "text": text, "row_span": 1, "col_span": 1, "conf": score, "min_conf": score,
            "bbox": [10 + 50 * c, 10 + 20 * r, 55 + 50 * c, 28 + 20 * r], "ocr_text": text, "alt_text": text,
            "score": score, "flags": [], **kw}


def _meta():
    rows = [["", "2023"], ["Nakit", "1.000"], ["Stok", "2.500"], ["Toplam", "3.500"]]
    cells = [_cell(r, c, v) for r, row in enumerate(rows) for c, v in enumerate(row)]
    cells[5] = _cell(2, 1, "2.600", score=40.0)  # yanlış okunmuş ve işaretli
    rows[2][1] = "2.600"
    t = {"name": "s002_t01", "page": 2, "index": 1, "kind": "bordered", "bbox_px": [0, 0, 120, 100],
         "n_rows": 4, "n_cols": 2, "score": 90.0, "image": None, "rows": rows, "cells": cells,
         "checks": [{"tür": "sütun toplamı", "açıklama": "toplam", "sonuç": "TUTMADI", "hücreler": [[1, 1], [2, 1], [3, 1]]}]}
    extra = dict(t, name="s003_t01", page=3)
    return {"source": "x.pdf", "options": {"engine": "ocr", "dpi": 300}, "pages": [], "tables": [t, extra]}


GT = [{"page": 2, "type": "bordered", "cells": [["", "2023"], ["Nakit", "1.000"], ["Stok", "2.500"], ["Toplam", "3.500"]]},
      {"page": 7, "type": "borderless", "cells": [["a", "b"], ["x", "1"]]}]


def test_metrics_and_errors():
    r = compare(_meta(), GT)
    m = r["metrics"]
    assert (m["found"], m["gt_tables"], m["extra_tables"]) == (1, 2, 1)
    assert m["cells"] == 8 and m["wrong_cells"] == 1 and m["wrong_flagged"] == 1  # 6 eşleşen + 2 kaçırılan
    assert m["cell_accuracy"] == round(5 / 8, 4)
    err, = r["tables"][0]["errors"]
    assert (err["expected"], err["found"], err["row"]) == ("2.500", "2.600", 2)
    assert [g["page"] for g in r["missed"]] == [7]


def test_html_with_and_without_gt(tmp_path):
    out = tmp_path / "k.html"
    m = write_html(_meta(), out, tmp_path, gt=GT, gt_name="gt.json")
    page = out.read_text(encoding="utf-8")
    assert m["wrong_cells"] == 1
    assert "beklenen: 2.500" in page and "Kaçırılan tablolar (1)" in page and "fazla tablo" in page
    assert write_html(_meta(), out, tmp_path) is None
    page = out.read_text(encoding="utf-8")
    assert "beklenen" not in page and "Şüpheli hücre" in page


def test_cli_rejects_bad_gt(tmp_path):
    bad = tmp_path / "gt.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["yok.pdf", "--gt", str(bad)])
