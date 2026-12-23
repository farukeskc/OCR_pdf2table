"""Uçtan uca iş akışı: PDF -> sayfa görüntüsü -> tablo tespiti -> tablo görüntüsü -> OCR -> ızgara."""
from __future__ import annotations

import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import imaging
from .confidence import score_table, second_reading
from .detect import detect_tables
from .header import inherit_header
from .layout import clean_words, median_height
from .models import Table, Word
from .numbers import looks_numeric, needs_refine
from .ocr import check_tesseract, ocr_line, ocr_words, set_tessdata_dir
from .structure import build_bordered, build_borderless
from .textlayer import BROKEN, text_layer_words

log = logging.getLogger("pdf2table")


@dataclass
class ExtractOptions:
    dpi: int = 300
    lang: str = "tur+eng"
    engine: str = "ocr"  # "ocr" | "text" | "auto"
    pages: list[int] | None = None
    deskew: bool = True
    min_rows: int = 3
    reocr_tables: bool = True  # tablo görüntüsünü çizgileri silerek yeniden OCR'la
    refine_numbers: bool = True  # düşük güvenli sayıları tek tek, rakam filtresiyle yeniden oku
    refine_conf: float = 90.0
    merge_header: bool = True
    merge_wrapped: bool = True
    pad: int = 12  # tablo kırpılırken bırakılacak kenar boşluğu (piksel)
    workers: int = 1
    debug: bool = False
    tessdata_dir: str | None = None  # ör. tessdata_best modellerinin klasörü
    verify: bool = True  # her hücreyi ikinci kez bağımsız oku (güven skoru için)
    report_threshold: float = 90.0  # bu skorun altındaki hücreler güven raporuna girer
    spellcheck: bool = True  # etiketlerde Türkçe karakter düzeltmesi / yazım önerisi
    html: bool = False  # doğruluk kıyas sayfası (<ad>_kiyas.html) üret
    gt_path: str | None = None  # kıyas sayfası için gerçek değerler (GT) JSON dosyası


@dataclass
class PageResult:
    page: int
    tables: list[Table] = field(default_factory=list)
    crops: list[np.ndarray] = field(default_factory=list)
    cell_crops: dict[str, np.ndarray] = field(default_factory=dict)  # şüpheli hücre görüntüleri
    debug: np.ndarray | None = None
    engine: str = "ocr"
    skew: float = 0.0


def _refine_numeric_words(gray: np.ndarray, words: list[Word], opts: ExtractOptions) -> list[Word]:
    """Güveni düşük sayısal kelimeleri rakam beyaz listesiyle tek satır olarak yeniden okur."""
    out = []
    H, W = gray.shape[:2]
    for w in words:
        if w.conf < opts.refine_conf and needs_refine(w.text):
            p = max(4, int(0.25 * w.h))
            crop = gray[max(0, int(w.y0) - p):min(H, int(w.y1) + p), max(0, int(w.x0) - p):min(W, int(w.x1) + p)]
            if crop.size:
                crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
                txt, conf = ocr_line(crop, lang="eng", whitelist="0123456789.,()-%")
                if txt and conf > w.conf and looks_numeric(txt):
                    log.debug("sayı düzeltildi: %r(%.0f) -> %r(%.0f)", w.text, w.conf, txt, conf)
                    w = Word(txt.replace(" ", ""), w.x0, w.y0, w.x1, w.y1, conf)
        out.append(w)
    return out


def _ocr_cell(img: np.ndarray, box, opts: ExtractOptions) -> tuple[str, float]:
    """Çizgili tablodaki tek bir hücreyi, tek satır kipinde (psm 7) okur."""
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = img[max(0, y0 + 2):max(y0 + 3, y1 - 2), max(0, x0 + 2):max(x0 + 3, x1 - 2)]
    if crop.size == 0 or crop.min() > 160:
        return "", 0.0
    crop = cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=int(np.percentile(crop, 75)))
    return ocr_line(crop, lang=opts.lang)


HIDDEN_INK = 0.04  # görünen metinde en düşük ölçülen ~0,10 (tek '-' dahil); beyaz kutuyla örtülü metin ≤ 0,02


def drop_hidden_words(clean: np.ndarray, words: list[Word], page_no: int = 0) -> list[Word]:
    """Metin katmanında olup sayfada görünmeyen kelimeleri atar (ör. beyaz kutuyla örtülmüş eski bir toplam
    satırı). Kelime kutusunun orta bandında, zeminden belirgin biçimde ayrılan piksel oranı ölçülür; çizgiler
    önceden silinmiş görüntü kullanılır, böylece kutunun altından geçen tablo çizgisi mürekkep sayılmaz."""
    H, W = clean.shape[:2]
    out, hidden = [], []
    for w in words:
        y0, y1 = int(w.y0 + 0.25 * w.h), int(np.ceil(w.y1 - 0.25 * w.h))
        reg = clean[max(0, y0):min(H, y1), max(0, int(w.x0)):min(W, int(np.ceil(w.x1)))]
        if reg.size and float((np.abs(reg.astype(np.int16) - int(np.median(reg))) > 60).mean()) < HIDDEN_INK:
            hidden.append(w.text)
        else:
            out.append(w)
    if hidden:
        log.info("Sayfa %d: görünmeyen %d metin parçası atlandı: %s", page_no, len(hidden), ", ".join(hidden[:6]))
    return out


def repair_broken_words(gray: np.ndarray, words: list[Word], lang: str) -> list[Word]:
    """Metin katmanında Unicode eşlemesi eksik fontla yazılmış kelimeleri ('�������') kendi kutularından
    OCR ile okur. Koyu zemin üzerindeki açık renkli yazı (ör. kırmızı tablo başlığı) önce ters çevrilir."""
    H, W = gray.shape[:2]
    out = []
    for w in words:
        if BROKEN not in w.text:
            out.append(w)
            continue
        p = int(0.25 * w.h) + 2
        crop = gray[max(0, int(w.y0) - p):min(H, int(w.y1) + p), max(0, int(w.x0) - p):min(W, int(w.x1) + p)]
        txt, conf = "", 0.0
        if crop.size:
            if np.median(crop) < 128:
                crop = 255 - crop
            crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=int(np.median(crop)))
            try:
                txt, conf = ocr_line(crop, lang=lang)
            except Exception as e:  # onarım isteğe bağlı: sayfayı düşürmesin
                log.debug("bozuk kelime okunamadı: %s", e)
        if txt.strip():
            log.debug("bozuk glif OCR ile okundu: %r -> %r (%.0f)", w.text, txt, conf)
            out.append(Word(txt.strip(), w.x0, w.y0, w.x1, w.y1, min(conf, 89.0)))
        else:
            out.append(w)
    return out


def process_page(pdf_path: str, page_no: int, opts: ExtractOptions) -> PageResult:
    if opts.tessdata_dir:
        set_tessdata_dir(opts.tessdata_dir)
    _, img, size_pt = next(imaging.render_pages(pdf_path, opts.dpi, [page_no]))
    scale = opts.dpi / 72.0

    words: list[Word] | None = None
    engine = "ocr"
    if opts.engine in ("text", "auto"):
        words = text_layer_words(pdf_path, page_no, scale)
        if words is not None:
            engine = "text"
        elif opts.engine == "text":
            log.warning("Sayfa %d: metin katmanı yok/bozuk, OCR kullanılıyor", page_no)

    gray = imaging.to_gray(img)
    angle = 0.0
    if engine == "ocr" and opts.deskew:
        angle = imaging.estimate_skew(gray)
        gray = imaging.rotate(gray, angle)
        img = imaging.rotate(img, angle)

    masks = imaging.ruling_lines(gray)
    if engine == "ocr":
        words = ocr_words(imaging.remove_lines(gray, masks), lang=opts.lang, psm=3)
    else:
        words = drop_hidden_words(imaging.remove_lines(gray, masks), words, page_no)
        if opts.engine == "auto":  # Tesseract kurulu (auto'da denetlenir): bozuk glifli kelimeleri görüntüden oku
            words = repair_broken_words(gray, words, opts.lang)
    words = clean_words(words or [])

    dets = detect_tables(words, masks, gray.shape, min_rows=opts.min_rows)
    res = PageResult(page_no, engine=engine, skew=angle)
    H, W = gray.shape[:2]
    for k, det in enumerate(dets, start=1):
        x0, y0, x1, y1 = det.bbox
        p = opts.pad
        cx0, cy0, cx1, cy1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
        crop_gray = gray[cy0:cy1, cx0:cx1]
        crop_masks = masks.crop(cx0, cy0, cx1, cy1)

        if engine == "ocr" and opts.reocr_tables:
            clean = imaging.remove_lines(crop_gray, crop_masks)
            twords = clean_words(ocr_words(clean, lang=opts.lang, psm=6))
            if opts.refine_numbers:
                twords = _refine_numeric_words(clean, twords, opts)
        else:
            twords = [w.shifted(-cx0, -cy0) for w in words if cx0 <= w.cx <= cx1 and cy0 <= w.cy <= cy1]
            if engine == "ocr" and opts.refine_numbers:
                twords = _refine_numeric_words(imaging.remove_lines(crop_gray, crop_masks), twords, opts)

        if det.kind == "bordered":
            cell_ocr = None
            if engine == "ocr" and opts.refine_numbers:
                clean_crop = imaging.remove_lines(crop_gray, crop_masks)
                cell_ocr = lambda box, _img=clean_crop: _ocr_cell(_img, box, opts)  # noqa: E731
            cells, nr, nc = build_bordered(twords, crop_masks, crop_gray.shape, opts.merge_header,
                                           opts.merge_wrapped, cell_ocr=cell_ocr, refine_conf=opts.refine_conf)
        else:
            cells, nr, nc = build_borderless(twords, crop_gray.shape[1], opts.merge_header, opts.merge_wrapped,
                                             masks=crop_masks)
        if nr < 2 or nc < 2:
            log.info("Sayfa %d: aday bölge tabloya dönüştürülemedi (%dx%d), atlandı", page_no, nr, nc)
            continue
        if engine == "ocr" and opts.verify:
            second_reading(imaging.remove_lines(crop_gray, crop_masks), cells, opts.lang)
        if res.tables and opts.merge_header:
            # aynı sütunları paylaşan ama başlıksız basılmış alttaki tablo: üsttekinin başlıklarını al
            _shift_boxes(cells, cx0, cy0)
            tmp = Table(page_no, 0, det.kind, (cx0, cy0, cx1, cy1), n_rows=nr, n_cols=nc, cells=cells)
            if inherit_header(tmp, res.tables[-1], median_height(twords)):
                cells, nr = tmp.cells, tmp.n_rows
            _shift_boxes(cells, -cx0, -cy0)
        cf = [c.conf for c in cells if c.conf is not None]
        t = Table(page=page_no, index=len(res.tables) + 1, kind=det.kind, bbox=(cx0, cy0, cx1, cy1),
                  bbox_pt=tuple(round(v / scale, 2) for v in (cx0, cy0, cx1, cy1)),
                  n_rows=nr, n_cols=nc, cells=cells, mean_conf=round(float(np.mean(cf)), 1) if cf else None)
        score_table(t, spellcheck=opts.spellcheck and engine == "ocr", rounding=1.0 if engine == "text" else 0.0)
        _shift_boxes(cells, cx0, cy0)  # hücre kutularını sayfa koordinatına taşı
        for c in cells:
            if c.score is not None and not c.repeated and c.score < opts.report_threshold and c.bbox is not None:
                p2 = 8
                x0_, y0_, x1_, y1_ = c.bbox
                res.cell_crops[f"{t.name}_r{c.row + 1}_c{c.col + 1}"] = \
                    img[max(0, y0_ - p2):min(H, y1_ + p2), max(0, x0_ - p2):min(W, x1_ + p2)].copy()
        res.tables.append(t)
        res.crops.append(img[cy0:cy1, cx0:cx1].copy())

    if opts.debug:
        dbg = img.copy()
        for t in res.tables:
            color = (0, 0, 255) if t.kind == "bordered" else (0, 160, 0)
            cv2.rectangle(dbg, t.bbox[:2], t.bbox[2:], color, 4)
            cv2.putText(dbg, f"{t.name} {t.kind} {t.n_rows}x{t.n_cols}", (t.bbox[0], max(30, t.bbox[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        res.debug = dbg
    return res


def _shift_boxes(cells, dx: int, dy: int) -> None:
    for c in cells:
        if c.bbox is not None:
            c.bbox = (c.bbox[0] + dx, c.bbox[1] + dy, c.bbox[2] + dx, c.bbox[3] + dy)


def _worker(args):
    pdf_path, page_no, opts = args
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    try:
        return process_page(pdf_path, page_no, opts)
    except Exception as e:  # tek sayfa hatası tüm işi durdurmasın
        log.exception("Sayfa %d işlenemedi: %s", page_no, e)
        return PageResult(page_no)


def extract_tables(pdf_path: str | Path, out_dir: str | Path | None = None,
                   opts: ExtractOptions | None = None, progress=None) -> list[Table]:
    """PDF'teki tüm tabloları çıkarır. out_dir verilirse görüntü/CSV/XLSX/JSON yazar."""
    opts = opts or ExtractOptions()
    pdf_path = str(pdf_path)
    if opts.tessdata_dir:
        set_tessdata_dir(opts.tessdata_dir)
    if opts.engine != "text":
        check_tesseract(opts.lang)
    n = imaging.page_count(pdf_path)
    pages = [p for p in (opts.pages or range(1, n + 1)) if 1 <= p <= n]
    jobs = [(pdf_path, p, opts) for p in pages]

    results: list[PageResult] = []
    if opts.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=opts.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for r in ex.map(_worker, jobs):
                results.append(r)
                if progress:
                    progress(r)
    else:
        for j in jobs:
            r = _worker(j)
            results.append(r)
            if progress:
                progress(r)

    tables = [t for r in results for t in r.tables]
    if out_dir is not None:
        from .export import write_outputs
        write_outputs(pdf_path, Path(out_dir), results, opts)
    return tables
