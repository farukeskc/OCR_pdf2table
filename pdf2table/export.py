"""Çıktıların yazılması: tablo görüntüleri (PNG), CSV, tek Excel dosyası ve JSON."""
from __future__ import annotations

import csv
import re
import json
from dataclasses import asdict
from pathlib import Path

import cv2
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .confidence import HIGH, MEDIUM, _data_rows, level, was_corrected
from .numbers import parse_number

LOW_FILL = PatternFill("solid", fgColor="F8CBAD")  # düşük güven: kırmızımsı
MID_FILL = PatternFill("solid", fgColor="FFF2CC")  # orta: sarı
HIGH_FILL = PatternFill("solid", fgColor="E2EFDA")  # yüksek/tuttu: yeşil
FIX_FILL = PatternFill("solid", fgColor="DDEBF7")  # otomatik düzeltme: mavi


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

    crop_dir = out / "supheli_hucreler"
    for r in results:
        if r.cell_crops:
            crop_dir.mkdir(exist_ok=True)
            for name, im in r.cell_crops.items():
                if im.size:
                    cv2.imwrite(str(crop_dir / f"{name}.png"), im)
    report = report_rows(all_tables, opts.report_threshold)
    _write_report_csv(out / f"{stem}_guven_raporu.csv", report)
    _write_xlsx(out / f"{stem}_tablolar.xlsx", out, all_tables, opts, report, crop_dir)
    meta = {
        "source": Path(pdf_path).name,
        "options": {k: v for k, v in asdict(opts).items() if k != "pages"},
        "pages": [{"page": r.page, "engine": r.engine, "skew_deg": round(r.skew, 2), "tables": len(r.tables)}
                  for r in results],
        "tables": [{
            "name": t.name, "page": t.page, "index": t.index, "kind": t.kind,
            "bbox_px": list(t.bbox), "bbox_pt": list(t.bbox_pt), "dpi": opts.dpi,
            "n_rows": t.n_rows, "n_cols": t.n_cols, "number_style": t.number_style, "mean_conf": t.mean_conf, "score": t.score,
            "image": t.image_path, "checks": t.checks,
            "rows": t.grid(),
            "cells": [asdict(c) for c in t.cells],
        } for t in all_tables],
        "confidence_report": [{k: v for k, v in r.items() if not k.startswith("_")} for r in report],
    }
    (out / f"{stem}_tablolar.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if opts.html:
        from .compare import write_html
        gt = json.loads(Path(opts.gt_path).read_text(encoding="utf-8")) if opts.gt_path else None
        write_html(meta, out / f"{stem}_kiyas.html", out, gt=gt,
                   gt_name=Path(opts.gt_path).name if opts.gt_path else None, threshold=opts.report_threshold)


def _header_text(t, col: int) -> str:
    """Sütun başlığı: ilk veri satırından önceki tüm başlık satırlarının birleşimi."""
    data = _data_rows(t)
    first = data[0] if data else 1
    parts = []
    for r in range(max(1, first)):
        h = t.cell_at(r, col)
        if h is not None and h.text and h.text not in parts:
            parts.append(h.text)
    return " / ".join(parts)


def _row_label(t, row: int) -> str:
    c = t.cell_at(row, 0)
    return c.text if c is not None else ""


def report_rows(tables, threshold: float):
    """Güven raporu satırları: eşik altındaki ve otomatik düzeltilmiş tüm hücreler, en düşük skordan başlayarak."""
    rows = []
    for t in tables:
        for c in t.cells:
            corrected = was_corrected(c)
            if c.repeated or c.score is None or (c.score >= threshold and not corrected):
                continue
            rows.append({
                "tablo": t.name, "sayfa": t.page, "satır": c.row + 1, "sütun": c.col + 1,
                "satır_etiketi": _row_label(t, c.row) if c.col > 0 else "",
                "sütun_başlığı": _header_text(t, c.col) if c.row > 0 else "",
                "okunan": c.text, "ham_ocr": c.ocr_text if corrected else "",
                "alternatif_okuma": c.alt_text if c.alt_text not in (None, c.text)
                and not (corrected and c.alt_text == c.ocr_text) else "",
                "düzeltildi": "evet" if corrected else "",
                "ocr_güveni": c.min_conf, "skor": c.score, "seviye": level(c.score),
                "nedenler": "; ".join(c.flags), "bbox_px": list(c.bbox) if c.bbox else None,
                "_crop": f"{t.name}_r{c.row + 1}_c{c.col + 1}",
            })
    # Önce düşük skorlular, sonra otomatik düzeltmeler
    rows.sort(key=lambda r: (r["skor"] >= threshold, r["skor"], r["tablo"], r["satır"], r["sütun"]))
    return rows


def _write_report_csv(path: Path, rows) -> None:
    cols = ["tablo", "sayfa", "satır", "sütun", "satır_etiketi", "sütun_başlığı", "okunan", "düzeltildi",
            "ham_ocr", "alternatif_okuma", "ocr_güveni", "skor", "seviye", "nedenler"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])


def _write_xlsx(path: Path, out: Path, tables, opts, report, crop_dir) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Özet"
    ws.append(["Tablo", "Sayfa", "Tür", "Satır", "Sütun", "Ort. OCR güveni", "Ort. güven skoru",
               "Düşük (<70)", "Orta (70-90)", "Toplam kontrolü (tuttu/tutmadı)",
               "Koordinat (pt) x0,y0,x1,y1", "Görüntü"])
    for c in ws[1]:
        c.font = Font(bold=True)
    for t in tables:
        lv = [level(c.score) for c in t.cells if c.score is not None]
        ok = sum(1 for k in t.checks if k["sonuç"] == "tuttu")
        bad = sum(1 for k in t.checks if k["sonuç"] == "TUTMADI")
        ws.append([t.name, t.page, "çizgili" if t.kind == "bordered" else "çizgisiz", t.n_rows, t.n_cols,
                   t.mean_conf, t.score, lv.count("düşük"), lv.count("orta"),
                   f"{ok}/{bad}" if t.checks else "-",
                   ", ".join(f"{v:.0f}" for v in t.bbox_pt), t.image_path])
        ws.cell(ws.max_row, 1).hyperlink = f"#'{t.name}'!A1"
        ws.cell(ws.max_row, 1).font = Font(color="0563C1", underline="single")
        if t.score is not None:
            ws.cell(ws.max_row, 7).fill = _fill_for(t.score)
    for i, wdt in enumerate([12, 7, 10, 7, 7, 15, 15, 11, 12, 18, 26, 26], start=1):
        ws.column_dimensions[get_column_letter(i)].width = wdt
    ws.append([])
    ws.append(["Renkler:", "kırmızı = düşük güven (<70)", "", "sarı = orta (70-90)", "",
               "mavi = otomatik düzeltildi", "", "Ayrıntılar 'Güven Raporu' sayfasında (hücre yorumlarında da)"])

    _write_report_sheet(wb, report, crop_dir, opts)
    _write_checks_sheet(wb, tables)

    for t in tables:
        sh = wb.create_sheet(t.name)
        for c in t.cells:
            val = c.text
            num = parse_number(val, t.number_style) if not c.header and (c.row > 0 or t.kind == "bordered") else None
            cell = sh.cell(c.row + 1, c.col + 1, num if num is not None and c.col > 0 else val)
            if isinstance(cell.value, (int, float)):
                if isinstance(num, int):
                    cell.number_format = "#,##0;(#,##0)"
                else:
                    dec = len(re.split(r"[.,]", val.strip("()%"))[-1]) if re.search(r"[.,]", val) else 2
                    cell.number_format = "#,##0." + "0" * max(1, dec) + ";(#,##0." + "0" * max(1, dec) + ")"
                if val.strip().endswith("%"):
                    cell.value = num / 100
                    cell.number_format = "0." + "0" * max(1, dec) + "%"
            if c.row == 0 or c.header:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            if c.score is not None and c.score < HIGH:
                cell.fill = _fill_for(c.score)
                cell.comment = Comment(_comment_text(c), "pdf2table", width=320, height=140)
            elif was_corrected(c):
                cell.fill = FIX_FILL
                cell.comment = Comment(_comment_text(c), "pdf2table", width=320, height=140)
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


def _fill_for(score: float):
    return LOW_FILL if score < MEDIUM else (MID_FILL if score < HIGH else HIGH_FILL)


def _comment_text(c) -> str:
    parts = [f"Güven skoru: {c.score:.0f} ({level(c.score)})"]
    if c.min_conf is not None:
        parts.append(f"OCR güveni: {c.min_conf:.0f}")
    if was_corrected(c) and c.ocr_text and c.ocr_text != c.text:
        parts.append(f"Ham OCR: {c.ocr_text}")
    if c.alt_text and c.alt_text != c.text:
        parts.append(f"İkinci okuma: {c.alt_text}")
    parts += [f"• {f}" for f in c.flags]
    return "\n".join(parts)


def _write_report_sheet(wb, report, crop_dir, opts) -> None:
    sh = wb.create_sheet("Güven Raporu", 1)
    n_low = sum(1 for r in report if r["skor"] < opts.report_threshold)
    n_fix = sum(1 for r in report if r["düzeltildi"])
    sh.append([f"Güven skoru {opts.report_threshold:.0f} altındaki {n_low} hücre ve otomatik düzeltilen {n_fix} hücre "
               "— en şüpheliden başlayarak. Skor = OCR güveni + ikinci okuma + sütun biçimi + toplam kontrolü "
               "+ Türkçe yazım kontrolü."])
    sh["A1"].font = Font(bold=True)
    head = ["Tablo", "Sayfa", "Satır", "Sütun", "Satır etiketi", "Sütun başlığı", "Çıktıdaki değer",
            "Düzeltildi mi", "Ham OCR", "Alternatif okuma", "OCR güveni", "Güven skoru", "Seviye", "Nedenler",
            "Hücre görüntüsü"]
    sh.append(head)
    for c in sh[2]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="D9E1F2")
    for r in report:
        sh.append([r["tablo"], r["sayfa"], r["satır"], r["sütun"], r["satır_etiketi"], r["sütun_başlığı"],
                   r["okunan"], r["düzeltildi"], r["ham_ocr"], r["alternatif_okuma"], r["ocr_güveni"], r["skor"],
                   r["seviye"], r["nedenler"]])
        i = sh.max_row
        sh.cell(i, 1).hyperlink = f"#'{r['tablo']}'!{get_column_letter(r['sütun'])}{r['satır']}"
        sh.cell(i, 1).font = Font(color="0563C1", underline="single")
        sh.cell(i, 12).fill = _fill_for(r["skor"])
        if r["düzeltildi"]:
            sh.cell(i, 8).fill = FIX_FILL
        sh.cell(i, 14).alignment = Alignment(wrap_text=True, vertical="top")
        crop = crop_dir / f"{r['_crop']}.png"
        if crop.exists():
            try:
                img = XLImage(str(crop))
                ratio = min(1.0, 220 / max(1, img.width), 40 / max(1, img.height))
                img.width, img.height = int(img.width * ratio), int(img.height * ratio)
                sh.add_image(img, f"O{i}")
                sh.row_dimensions[i].height = max(32, img.height * 0.78)
            except Exception:
                pass
    for i, wdt in enumerate([11, 7, 6, 6, 30, 24, 16, 9, 16, 16, 9, 10, 8, 60, 32], start=1):
        sh.column_dimensions[get_column_letter(i)].width = wdt
    sh.freeze_panes = "A3"


def _write_checks_sheet(wb, tables) -> None:
    sh = wb.create_sheet("Toplam Kontrolleri", 2)
    sh.append(["Tablo", "Sayfa", "Kontrol türü", "Açıklama", "Sonuç"])
    for c in sh[1]:
        c.font = Font(bold=True)
    for t in tables:
        for k in t.checks:
            sh.append([t.name, t.page, k["tür"], k["açıklama"], k["sonuç"]])
            sh.cell(sh.max_row, 5).fill = {"tuttu": HIGH_FILL, "belirsiz": MID_FILL}.get(k["sonuç"], LOW_FILL)
    for i, wdt in enumerate([11, 7, 14, 70, 10], start=1):
        sh.column_dimensions[get_column_letter(i)].width = wdt
