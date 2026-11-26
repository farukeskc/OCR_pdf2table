"""Komut satırı arayüzü.

Örnek:
    python -m pdf2table rapor.pdf -o cikti/ --debug
    python -m pdf2table rapor.pdf -o cikti/ --html            # doğruluk kıyas sayfası da üret
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .pipeline import ExtractOptions, extract_tables


def parse_pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(int(a), int(b) + 1))
        elif part:
            pages.append(int(part))
    return sorted(set(pages))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pdf2table", description="PDF içindeki tabloları OCR ile çıkarır.")
    ap.add_argument("pdf", nargs="+", help="Girdi PDF dosya(lar)ı")
    ap.add_argument("-o", "--out", default="cikti", help="Çıktı klasörü (her PDF için alt klasör açılır)")
    ap.add_argument("--pages", help="Sayfalar, ör. '1-5,8'")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--lang", default="tur+eng", help="Tesseract dil(ler)i")
    ap.add_argument("--engine", choices=["ocr", "text", "auto"], default="ocr",
                    help="ocr: her sayfayı OCR'la; text: PDF metin katmanını kullan; auto: varsa metin katmanı")
    ap.add_argument("--tessdata", help="Tesseract model klasörü (ör. tessdata_best). PDF2TABLE_TESSDATA ortam değişkeni de olur")
    ap.add_argument("--workers", type=int, default=1, help="Paralel işlenecek sayfa sayısı")
    ap.add_argument("--min-rows", type=int, default=3, help="Çizgisiz tablo için en az satır sayısı")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--no-refine", action="store_true", help="Sayıların ikinci kez okunmasını kapat")
    ap.add_argument("--no-merge-header", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="Hücrelerin ikinci (bağımsız) okumasını kapat (daha hızlı)")
    ap.add_argument("--no-spellcheck", action="store_true", help="Etiketlerde Türkçe karakter düzeltmesini kapat")
    ap.add_argument("--report-threshold", type=float, default=90.0,
                    help="Güven raporuna girecek hücreler için skor eşiği (vars. 90)")
    ap.add_argument("--html", action=argparse.BooleanOptionalAction, default=None,
                    help="Doğruluk kıyas sayfasını (<ad>_kiyas.html) üret / üretme (--no-html). "
                         "Vars. kapalı; --gt verilirse açık")
    ap.add_argument("--gt", help="Gerçek değerler (GT) JSON dosyası: kıyas sayfasında her hücre bununla karşılaştırılır")
    ap.add_argument("--debug", action="store_true", help="Tespit edilen tabloları sayfa üzerinde çiz")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    html = a.html if a.html is not None else bool(a.gt)
    if a.gt:
        if len(a.pdf) > 1:
            ap.error("--gt tek bir PDF ile kullanılabilir")
        try:
            json.loads(Path(a.gt).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:  # uzun OCR'dan sonra değil, baştan hata ver
            ap.error(f"--gt dosyası okunamadı: {e}")

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(message)s")
    opts = ExtractOptions(dpi=a.dpi, lang=a.lang, engine=a.engine, pages=parse_pages(a.pages),
                          deskew=not a.no_deskew, min_rows=a.min_rows, refine_numbers=not a.no_refine,
                          merge_header=not a.no_merge_header, workers=a.workers, debug=a.debug,
                          tessdata_dir=a.tessdata, verify=not a.no_verify, spellcheck=not a.no_spellcheck,
                          report_threshold=a.report_threshold, html=html, gt_path=a.gt)
    rc = 0
    for pdf in a.pdf:
        p = Path(pdf)
        if not p.exists():
            print(f"Bulunamadı: {pdf}", file=sys.stderr)
            rc = 1
            continue
        out = Path(a.out) / p.stem if len(a.pdf) > 1 else Path(a.out)
        t0 = time.time()

        def prog(r):
            print(f"  sayfa {r.page}: {len(r.tables)} tablo ({r.engine})", flush=True)

        print(f"{p.name} işleniyor...")
        tables = extract_tables(p, out, opts, progress=prog)
        print(f"{p.name}: {len(tables)} tablo, {time.time() - t0:.1f} sn -> {out}/")
        if html:
            print(f"Kıyas sayfası: {out / (p.stem + '_kiyas.html')}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
