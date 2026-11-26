"""Uçtan uca test: sentetik denetim raporundan tabloları çıkarır ve doğruluğu ölçer."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from evaluate import evaluate  # noqa: E402

from pdf2table import ExtractOptions, extract_tables  # noqa: E402

GT = ROOT / "samples" / "ornek_denetim_raporu_gt.json"


@pytest.fixture(scope="session", autouse=True)
def samples():
    if not GT.exists():
        subprocess.check_call([sys.executable, str(ROOT / "tests" / "make_samples.py")])


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract yok")
def test_scanned_report(tmp_path):
    tables = extract_tables(ROOT / "samples" / "ornek_denetim_raporu_taranmis.pdf", tmp_path,
                            ExtractOptions(workers=2))
    assert [t.page for t in tables] == [2, 3, 4, 4, 5]
    assert [t.kind for t in tables] == ["borderless", "borderless", "bordered", "bordered", "borderless"]
    res = evaluate(str(tmp_path / "ornek_denetim_raporu_taranmis_tablolar.json"), str(GT), verbose=True)
    assert res["found"] == 5 and res["extra_tables"] == 0
    assert res["cell_accuracy"] >= 0.95
    assert res["flagged_cells"] <= 5  # temiz taramada gereksiz uyarı olmamalı
    assert (tmp_path / "images" / "s002_t01.png").exists()
    assert (tmp_path / "ornek_denetim_raporu_taranmis_tablolar.xlsx").exists()


def test_text_layer(tmp_path):
    extract_tables(ROOT / "samples" / "ornek_denetim_raporu_dijital.pdf", tmp_path, ExtractOptions(engine="text"))
    res = evaluate(str(tmp_path / "ornek_denetim_raporu_dijital_tablolar.json"), str(GT), verbose=True)
    assert res["found"] == 5 and res["cell_accuracy"] >= 0.99


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract yok")
def test_confidence_report_on_bad_scan(tmp_path):
    """Kötü taramada: hatalı hücrelerin çoğu güven raporunda olmalı; temiz taramada rapor boş olmalı."""
    extract_tables(ROOT / "samples" / "ornek_denetim_raporu_kotu_tarama.pdf", tmp_path, ExtractOptions(workers=2))
    res = evaluate(str(tmp_path / "ornek_denetim_raporu_kotu_tarama_tablolar.json"), str(GT), verbose=True)
    assert res["found"] == 5
    assert res["wrong_cells"] == 0 or res["flag_recall"] >= 0.6
    assert (tmp_path / "ornek_denetim_raporu_kotu_tarama_guven_raporu.csv").exists()
