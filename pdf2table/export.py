"""Çıktıların yazılması: tablo görüntüleri (PNG), CSV, tek Excel dosyası ve JSON."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .numbers import parse_number

LOW_CONF = PatternFill("solid", fgColor="FFF2CC")


def write_outputs(pdf_path: str, out: Path, results, opts) -> None:
    out.mkdir(parents=True, exist_ok=True)
    img_dir, csv_dir = out / "images", out / "csv"
    img_dir.mkdir(exist_ok=True)
    csv_dir.mkdir(exist_ok=True)
    if opts.debug:
        (out / "debug").mkdir(exist_ok=True)

    stem = Path(pdf_path).stem
    all_tables = []
    for r in results:
        for t, crop in zip(r.tables, r.crops):
            ip = img_dir / f"{t.name}.png"
            cv2.imwrite(str(ip), crop)
            t.image_path = str(ip.relative_to(out))
            with open(csv_dir / f"{t.name}.csv", "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f, delimiter=";").writerows(t.grid())
            all_tables.append(t)
        if opts.debug and r.debug is not None:
            cv2.imwrite(str(out / "debug" / f"sayfa_{r.page:03d}.jpg"), r.debug, [cv2.IMWRITE_JPEG_QUALITY, 70])

    _write_xlsx(out / f"{stem}_tablolar.xlsx", out, all_tables, opts)
    meta = {
        "source": Path(pdf_path).name,
        "options": {k: v for k, v in asdict(opts).items() if k != "pages"},
        "pages": [{"page": r.page, "engine": r.engine, "skew_deg": round(r.skew, 2), "tables": len(r.tables)}
                  for r in results],
        "tables": [{
            "name": t.name, "page": t.page, "index": t.index, "kind": t.kind,
            "bbox_px": list(t.bbox), "bbox_pt": list(t.bbox_pt), "dpi": opts.dpi,
            "n_rows": t.n_rows, "n_cols": t.n_cols, "mean_conf": t.mean_conf, "image": t.image_path,
            "rows": t.grid(),
            "cells": [asdict(c) for c in t.cells],
        } for t in all_tables],
    }
    (out / f"{stem}_tablolar.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def _write_xlsx(path: Path, out: Path, tables, opts) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Özet"
    ws.append(["Tablo", "Sayfa", "Tür", "Satır", "Sütun", "Ort. OCR güveni", "Koordinat (pt) x0,y0,x1,y1", "Görüntü"])
    for c in ws[1]:
        c.font = Font(bold=True)
    for t in tables:
        ws.append([t.name, t.page, "çizgili" if t.kind == "bordered" else "çizgisiz", t.n_rows, t.n_cols,
                   t.mean_conf, ", ".join(f"{v:.0f}" for v in t.bbox_pt), t.image_path])
        ws.cell(ws.max_row, 1).hyperlink = f"#'{t.name}'!A1"
    for i, wdt in enumerate([12, 7, 10, 7, 7, 15, 28, 30], start=1):
        ws.column_dimensions[get_column_letter(i)].width = wdt

    for t in tables:
        sh = wb.create_sheet(t.name)
        for c in t.cells:
            val = c.text
            num = parse_number(val) if c.row > 0 or t.kind == "bordered" else None
            cell = sh.cell(c.row + 1, c.col + 1, num if num is not None and c.col > 0 else val)
            if isinstance(cell.value, (int, float)):
                cell.number_format = "#,##0;(#,##0)" if isinstance(num, int) else "#,##0.00;(#,##0.00)"
            if c.row == 0:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            if c.conf is not None and c.conf < opts.refine_conf:
                cell.fill = LOW_CONF
            if c.row_span > 1 or c.col_span > 1:
                sh.merge_cells(start_row=c.row + 1, start_column=c.col + 1,
                               end_row=c.row + c.row_span, end_column=c.col + c.col_span)
        for j in range(t.n_cols):
            width = max((len(c.text) for c in t.cells if c.col == j and c.col_span == 1), default=8)
            sh.column_dimensions[get_column_letter(j + 1)].width = min(60, max(10, width + 2))
        if t.image_path:
            try:
                img = XLImage(str(out / t.image_path))
                ratio = min(1.0, 700 / img.width)
                img.width, img.height = int(img.width * ratio), int(img.height * ratio)
                sh.add_image(img, f"{get_column_letter(t.n_cols + 2)}1")
            except Exception:
                pass
    wb.save(path)
