"""Hücre bazında bileşik güven skoru.

Tesseract'ın verdiği güven tek başına yanıltıcı olabilir (ör. '2.1%' -> '21%' %88 güvenle okunur).
Bu yüzden skor, birbirinden bağımsız dört sinyalden oluşturulur:

  1. OCR güveni      : hücredeki kelimelerin en düşük Tesseract güveni (0-100)
  2. İkinci okuma    : hücre ayrı kırpılıp farklı ölçekte yeniden okunur; iki okuma uyuşmuyorsa skor düşer
  3. Sütun biçimi    : sütundaki sayılarla biçim uyumu (ondalık hane, %, binlik ayraç)
  4. Aritmetik       : 'Toplam' satırları ve toplam sütunu tutuyor mu? Tutuyorsa ilgili hücreler
                       doğrulanmış sayılır; tutmuyorsa ve ikinci okuma toplamı tutturuyorsa değer düzeltilir.

Seviyeler: yüksek >= 90, orta 70-90, düşük < 70
"""
from __future__ import annotations

import difflib
import logging
import re

import cv2
import numpy as np

from .header import is_value
from .models import Cell, Table
from .layout import group_lines
from .numbers import (clean_cell_text, clean_numeric_text, harmonize_separators, is_dash, looks_numeric, number_style)
from .numbers import parse_number as _parse_number
from .numbers import regroup_thousands as _regroup_tr
from .ocr import ocr_words
from .spelling import check_label, fold

log = logging.getLogger(__name__)

HIGH, MEDIUM = 90.0, 70.0
_TOTAL_RE = re.compile(r"\b(toplam|toplamı|total)\b", re.IGNORECASE)


_CORRECTION_PREFIXES = ("toplam kontrolüyle düzeltildi", "binlik ayraç düzeltildi", "Türkçe karakter düzeltildi",
                        "7/1 ayrımı", "ayraç tablonun biçimine uyduruldu", "sütun biçimine uymuyor; ikinci okuma kullanıldı")


_STYLE = {"name": "tr"}  # skorlanan tablonun sayı yazımı: 'tr' 1.234,5 / 'en' 1,234.5
_BROKEN_GROUP_RE = re.compile(r"[1-9]\d*[.,]\d{4,}|[1-9]\d{3,}[.,]\d{3}")
_SWAP = str.maketrans(".,", ",.")


def parse_number(text: str):
    return _parse_number(text, _STYLE["name"])


def regroup_thousands(text: str) -> str | None:
    if _STYLE["name"] == "tr":
        return _regroup_tr(text)
    g = _regroup_tr(text.translate(_SWAP))
    return g.translate(_SWAP) if g else None


def was_corrected(c: Cell) -> bool:
    """Hücre değeri otomatik olarak değiştirildi mi?"""
    return any(f.startswith(_CORRECTION_PREFIXES) for f in c.flags)


def level(score: float | None) -> str:
    if score is None:
        return ""
    return "yüksek" if score >= HIGH else ("orta" if score >= MEDIUM else "düşük")


# ----------------------------------------------------------------------------- 1) ikinci okuma
def second_reading(img: np.ndarray, cells: list[Cell], lang: str, scale: float = 1.6) -> None:
    """Dolu hücreleri ayrı ayrı kırpıp alt alta dizer ve tek bir OCR çağrısıyla yeniden okur.

    Tablo bağlamından bağımsız, farklı ölçekte ikinci bir okuma sağlar; sonuç cell.alt_text'e yazılır.
    """
    todo = [c for c in cells if c.text.strip() and c.bbox is not None and not c.repeated]
    if not todo:
        return
    H, W = img.shape[:2]
    bg = int(np.percentile(img, 75))
    crops = []
    for c in todo:
        x0, y0, x1, y1 = c.bbox
        p = 6
        crop = img[max(0, y0 - p):min(H, y1 + p), max(0, x0 - p):min(W, x1 + p)]
        if crop.size == 0:
            crops.append(None)
            continue
        crops.append(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
    valid = [cr for cr in crops if cr is not None]
    if not valid:
        return
    gap = int(max(cr.shape[0] for cr in valid) * 0.8) + 10
    # Tesseract en fazla 32767 piksel yüksekliğinde görüntü kabul eder; yüzlerce hücreli tablolarda alt alta
    # dizilen kırpıntılar bunu aşar ('Image too large'). Hücreler bu yüzden parçalar halinde okunur.
    batch: list[tuple[Cell, np.ndarray]] = []
    height = gap
    for c, cr in zip(todo, crops):
        if cr is None or cr.shape[0] + 2 * gap > MAX_CANVAS_H:
            continue  # tek başına sığmayan dev hücre: ikinci okuması yapılmaz
        if batch and height + cr.shape[0] + gap > MAX_CANVAS_H:
            _read_batch(batch, gap, bg, lang)
            batch, height = [], gap
        batch.append((c, cr))
        height += cr.shape[0] + gap
    if batch:
        _read_batch(batch, gap, bg, lang)


MAX_CANVAS_H = 16000  # Tesseract sınırı 32767; daha küçük parçalar bellek ve süre açısından da daha rahat


def _read_batch(batch: list[tuple[Cell, np.ndarray]], gap: int, bg: int, lang: str) -> None:
    width = max(cr.shape[1] for _, cr in batch) + 40
    height = sum(cr.shape[0] + gap for _, cr in batch) + gap
    canvas = np.full((height, width), bg, dtype=np.uint8)
    slots = []  # (y0, y1, cell)
    y = gap
    for c, cr in batch:
        h, w = cr.shape[:2]
        canvas[y:y + h, 20:20 + w] = cr
        slots.append((y, y + h, c))
        y += h + gap
    try:
        words = ocr_words(canvas, lang=lang, psm=6)
    except Exception as e:  # ikinci okuma isteğe bağlı bir doğrulamadır: sayfayı düşürmesin
        log.warning("İkinci okuma yapılamadı (%d hücre): %s", len(slots), e)
        return
    for y0, y1, c in slots:
        ws = [w for w in words if y0 <= w.cy < y1]
        c.alt_text = clean_cell_text(" ".join(ln.text for ln in group_lines(ws, overlap=0.3)))
        c.alt_conf = float(np.mean([w.conf for w in ws])) if ws else 0.0


def _same(a: str, b: str, numeric: bool) -> bool:
    if numeric:
        return clean_numeric_text(a).replace(" ", "") == clean_numeric_text(b).replace(" ", "")
    na, nb = "".join(fold(a).split()), "".join(fold(b).split())
    return na == nb or difflib.SequenceMatcher(None, na, nb).ratio() >= 0.85


# ----------------------------------------------------------------------------- 3) sütun biçimi
def _shape(text: str) -> tuple | None:
    """Sayının biçim imzası: (yüzde mi, ondalık türü). Sayı değilse None."""
    t = clean_numeric_text(text).strip()
    if _STYLE["name"] == "en":
        t = t.translate(_SWAP)
    if not t or is_dash(t) or not any(ch.isdigit() for ch in t):
        return None
    pct = t.endswith("%")
    core = t.strip("()%-")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?|\d{1,3}", core) or re.fullmatch(r"\d{1,3}(\.\d{3})*,\d+", core):
        frac = len(core.split(",")[1]) if "," in core else 0
        return (pct, f"tr{frac}")
    m = re.fullmatch(r"\d+([.,])(\d+)", core)
    if m:
        return (pct, f"dec{len(m.group(2))}")
    if re.fullmatch(r"\d+", core):
        return (pct, "tr0" if len(core) <= 3 else "int")
    return (pct, "geçersiz")


def _compatible(a: tuple, b: tuple) -> bool:
    if a == b:
        return True
    # binlik ayraçsız 4+ haneli tamsayı, binlik ayraçlı sütunda da kabul (ör. yıl veya kısa tutar)
    return a[0] == b[0] and {a[1], b[1]} <= {"tr0", "int"}


def column_format_check(table: Table) -> None:
    body = _data_rows(table)
    for j in range(1, table.n_cols):
        cells = [table.cell_at(r, j) for r in body]
        shaped = [(c, _shape(c.text)) for c in cells if c is not None and c.col == j]
        shaped = [(c, s) for c, s in shaped if s is not None]
        if len(shaped) < 3:
            continue
        keys = [s for _, s in shaped]
        major = max(set(keys), key=keys.count)
        if keys.count(major) / len(keys) < 0.6:
            continue
        group_sep = "." if _STYLE["name"] == "tr" else ","
        grouped_col = sum(1 for c, _ in shaped if group_sep in c.text) >= len(shaped) / 2
        for c, s in shaped:
            if s[1] == "int" and grouped_col and not major[0]:
                fixed = regroup_thousands(c.text)  # '3874118' -> '3.874.118' (sütundaki yazım biçimi)
                if fixed:
                    c.text = fixed
                    if c.alt_text and _same(c.alt_text, fixed, True):
                        c.alt_text = fixed
                continue
            if _compatible(s, major):
                continue
            alt_shape = _shape(c.alt_text) if c.alt_text else None
            if alt_shape is not None and _compatible(alt_shape, major) and not _same(c.alt_text, c.text, True):
                c.flags.append(f"sütun biçimine uymuyor; ikinci okuma kullanıldı: {c.text!r} → {c.alt_text!r}")
                c.text, c.alt_text = c.alt_text, c.text
                continue
            fixed = regroup_thousands(c.text) if major[1] in ("tr0", "int") and not major[0] else None
            if fixed and fixed != c.text and _compatible(_shape(fixed), major):
                c.flags.append(f"binlik ayraç düzeltildi: {c.text!r} → {fixed!r}")
                if c.alt_text and _same(c.alt_text, fixed, True):
                    c.alt_text = fixed
                c.text = fixed
                continue
            c.flags.append(f"sütun biçimine uymuyor (sütundaki diğer değerler: {_shape_desc(major)})")


def _shape_desc(s: tuple) -> str:
    kind = s[1]
    if kind.startswith("dec"):
        d = f"{kind[3:]} ondalık haneli"
    elif kind.startswith("tr") and kind != "tr0":
        d = f"binlik ayraçlı, {kind[2:]} ondalık haneli"
    else:
        d = "tamsayı"
    return d + (" yüzde" if s[0] else "")


# ----------------------------------------------------------------------------- 4) aritmetik
def _data_rows(table: Table) -> list[int]:
    rows = []
    heads = {c.row for c in table.cells if c.header}
    for r in range(table.n_rows):
        if r in heads:  # yıl başlıkları ('2025') ve alttaki blok için tekrarlanan başlık veri değildir
            continue
        vals = [table.cell_at(r, c) for c in range(1, table.n_cols)]
        if any(c is not None and parse_number(c.text) is not None and c.row == r for c in vals):
            rows.append(r)
    # başlık satırını (ör. yıllar) dışarıda bırak
    if rows and rows[0] == 0 and table.n_rows > 1:
        hdr = [table.cell_at(0, c) for c in range(table.n_cols)]
        if all(c is None or not c.text or _is_year(c.text) or not looks_numeric(c.text) for c in hdr):
            rows = rows[1:]
    return rows


def _looks_total(label: str) -> bool:
    """'Toplam ...' veya finansal tablolardaki BÜYÜK HARFLİ ara toplamlar (BRÜT KÂR, DÖNEM KÂRI…)."""
    t = label.strip()
    if _TOTAL_RE.search(t):
        return True
    letters = [ch for ch in t if ch.isalpha()]
    return len(letters) >= 4 and all(ch.isupper() for ch in letters)


def _is_year(t: str) -> bool:
    t = t.strip()
    return len(t) == 4 and t.isdigit() and 1900 <= int(t) <= 2100


def _note_cols(table: Table) -> set[int]:
    """Dipnot numarası sütunları (toplamlara dahil edilmez)."""
    out = set()
    for j in range(1, table.n_cols):
        head = table.cell_at(0, j)
        if head and re.search(r"\b(dipnot(lar)?|not(lar)?|notes?)\b", head.text, re.IGNORECASE):
            out.add(j)
            continue
        vals = [table.cell_at(r, j) for r in range(1, table.n_rows)]
        nums = [parse_number(c.text) for c in vals if c is not None and c.text.strip()]
        if nums and all(isinstance(v, int) and 0 < v < 100 and "." not in c.text
                        for v, c in zip(nums, [c for c in vals if c is not None and c.text.strip()])):
            if len(nums) >= 3:
                out.add(j)
    return out


def _val(c: Cell | None, use_alt: bool = False):
    if c is None:
        return 0
    t = (c.alt_text if use_alt and c.alt_text else c.text).strip()
    if not t or is_dash(t):
        return 0
    return parse_number(t)


_ROUNDING = {"units": 0.0}  # score_table(rounding=...) ile ayarlanır


def _close(a, b) -> bool:
    """Eşitlik; metin katmanında (karakterler kesin) kaynağın kendi yuvarlama farkı (±1 birim) kabul edilir.
    OCR'da tolerans yoktur: son hanedeki bir okuma hatası da ±1..9 fark üretir."""
    return a is not None and b is not None and abs(a - b) <= max(0.011, 1e-9 * abs(b), _ROUNDING["units"])


_CODE_RE = re.compile(r"^(?:[IVXLC]+|\d{1,3})(?:\.\d{1,3})*\.?$")
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
# etiketteki toplam formülü: 'A. BİLANÇO DIŞI YÜKÜMLÜLÜKLER (I+II+III)', 'TOPLAMI (A+B)',
# '9. Toplam Varlıklar (4+8)', '(=1+2a+3+5+6a+7-10-11-12a-14-15-16a)'
_TERM = r"(?:\d{1,3}[a-z]?|[IVXLC]+|[A-Z])"
_FORMULA_RE = re.compile(rf"\(=?\s*({_TERM}(?:\s*[+\-]\s*{_TERM})+)\)")
_TERM_RE = re.compile(r"([+\-]?)\s*(\d{1,3}[a-z]?|[IVXLC]+|[A-Z])(?![a-zçğıöşü])")


def _code_key(text: str) -> tuple[int, ...] | None:
    """'II.' -> (2,), '2.4.1' -> (2, 4, 1); kalem kodu değilse None."""
    t = text.strip()
    if not _CODE_RE.match(t):
        return None
    parts = [p for p in t.rstrip(".").split(".") if p]
    head = parts[0]
    if head.isdigit():
        first = int(head)
    else:
        vals = [_ROMAN[ch] for ch in head]
        first = sum(-v if i + 1 < len(vals) and v < vals[i + 1] else v for i, v in enumerate(vals))
    return (first, *(int(p) for p in parts[1:]))


def _value_cols(table: Table, data: list[int]) -> list[int]:
    """Gövde hücrelerinin çoğu sayı ya da tire olan sütunlar (etiket/dipnot sütunları hariç)."""
    out = []
    for j in range(1, table.n_cols):
        vals = [c.text for r in data if (c := table.cell_at(r, j)) is not None and c.col == j and c.text.strip()]
        if vals and sum(1 for v in vals if is_dash(v) or parse_number(v) is not None) >= 0.6 * len(vals):
            out.append(j)
    return out


def _label_of(table: Table, r: int, first_val: int) -> str:
    """Satır etiketi: değer sütunlarından önceki, en çok harf içeren hücre."""
    best = ""
    for j in range(first_val):
        c = table.cell_at(r, j)
        t = c.text.strip() if c is not None else ""
        if sum(ch.isalpha() for ch in t) > sum(ch.isalpha() for ch in best):
            best = t
    return best


def _code_col(table: Table, first_val: int, notes: set[int] = frozenset()) -> int | None:
    """Kalem kodu sütunu ('I.', '1.1', '2.4.1'): etiket sütununun solunda, dolu hücrelerinin en az yarısı kod.
    Etiketin sağındaki dipnot sütunu ('18', '19') kod sayılmaz."""
    letters = {j: sum(ch.isalpha() for c in table.cells if c.col == j for ch in c.text) for j in range(first_val)}
    label_col = max(letters, key=letters.get, default=0)
    for j in range(label_col):
        if j in notes:
            continue
        vals = [c.text for c in table.cells if c.col == j and c.text.strip()]
        codes = [v for v in vals if _code_key(v) is not None]
        if len(codes) >= 3 and len(codes) >= 0.5 * len(vals):
            return j
    return None


def _header_text(table: Table, j: int, first_data: int) -> str:
    return " ".join(c.text for r in range(first_data) if (c := table.cell_at(r, j)) is not None and c.text)


def arithmetic_checks(table: Table) -> None:
    """Toplam kontrolleri: kalem kodu hiyerarşisi (1.1 = 1.1.1 + 1.1.2 ...), 'Toplam ...' satırları
    (sütun toplamı) ve 'Toplam' başlıklı sütunlar (satır toplamı, ör. TP + YP = Toplam)."""
    data = _data_rows(table)
    if not data:
        return
    notes = _note_cols(table)
    num_cols = [j for j in _value_cols(table, data) if j not in notes]
    if not num_cols:
        return
    label = lambda r: _label_of(table, r, num_cols[0])  # noqa: E731
    is_total = {r: _looks_total(label(r)) for r in range(table.n_rows)}

    code_col = _code_col(table, num_cols[0], notes)
    formula_jobs = _formula_jobs(table, code_col, num_cols[0], label)
    formula_rows = {r for r, *_ in formula_jobs}
    _run_jobs(table, formula_jobs, num_cols, "formül")
    if code_col is not None:
        _hierarchy_checks(table, code_col, num_cols, data, label, is_total, formula_rows)
    else:
        # --- sütun toplamları: 'Toplam ...' / BÜYÜK HARFLİ ara toplam satırı = üstündeki kalemlerin toplamı
        for r in data:
            if not is_total[r] or r in formula_rows:
                continue
            results = []
            for j in num_cols:
                tc = table.cell_at(r, j)
                if tc is None or tc.col != j or parse_number(tc.text) is None:
                    continue
                results.append(_check_column_total(table, r, j, data, is_total, label))
            if not results:
                continue
            if not any(ok for ok, _, _ in results):
                # Hiçbir sütunda tutmuyor: büyük olasılıkla toplam satırı değil (ör. 'Toplam kapsamlı gelir')
                table.checks.append({"tür": "sütun toplamı", "sonuç": "belirsiz", "hücreler": [],
                                     "açıklama": f"'{label(r)[:40]}' satırı için üstteki kalemlerden "
                                                 "toplam oluşturulamadı (toplam satırı olmayabilir)"})
                continue
            for ok, cells, desc in results:
                _record(table, cells, ok, desc, "sütun toplamı")

    # --- satır toplamı: 'Toplam' başlıklı her sütun = kendisinden önceki (bir önceki Toplam'a kadarki) sütunlar
    first_data = data[0]
    tot_cols = [j for j in num_cols if _TOTAL_RE.search(_header_text(table, j, first_data))]
    groups: list[tuple[list[int], int, bool]] = []
    prev = -1
    for t in tot_cols:
        parts = [j for j in num_cols if prev < j < t]
        if len(parts) >= 2:
            groups.append((parts, t, True))
        prev = t
    if not groups and len(num_cols) >= 3:
        groups.append((num_cols[:-1], num_cols[-1], False))
    for parts, last, header_says_total in groups:
        results = []
        for r in data:
            tot = _val(table.cell_at(r, last))
            vals = [_val(table.cell_at(r, j)) for j in parts]
            filled = sum(1 for j in parts if (c := table.cell_at(r, j)) is not None and c.text.strip())
            if tot is None or any(v is None for v in vals) or filled < 2 or not any(vals):
                # doğrulanamayan satır: yalnız açılış/kapanış değeri olan 'Net kayıtlı değer' ya da bölümlere
                # dağıtılmamış, yalnız Toplam sütununda yer alan kalem ('Vergi gideri  --  --  --  (6.588.661)')
                continue
            results.append((r, _close(sum(vals), tot)))
        known = [ok for _, ok in results]
        if not known or sum(known) / len(known) < 0.6:
            continue  # sütun başlığı 'Toplam' olsa da toplam değil (ör. NSFR'de ağırlıklı tutar)
        for r, ok in results:
            cells = [table.cell_at(r, j) for j in parts + [last]]
            desc = (f"satır {r + 1}: '{label(r)[:40]}' → sütun {last + 1} = sütun "
                    + "+".join(str(j + 1) for j in parts))
            if not ok:
                ok = _try_fix(table, cells, lambda: _close(sum(_val(table.cell_at(r, j)) or 0 for j in parts),
                                                             _val(table.cell_at(r, last))))
            _record(table, cells, ok, desc, "satır toplamı")


def _formula_jobs(table: Table, code_col: int | None, first_val: int, label) -> list[tuple]:
    """Etiketinde formül olan satırlar: '(I+II+III)', '(A+B)', '(4+8)', '(=1+2a+3-10-11)'.
    Terimler kod sütunundan ('I.') ya da etiketin başındaki koddan ('2a. Parasal ...', 'A. BİLANÇO ...') bulunur."""
    jobs = []
    for r in range(table.n_rows):
        m = _FORMULA_RE.search(label(r))
        if not m:
            continue
        kids, signs = [], []
        for sg, term in _TERM_RE.findall(m.group(1)):
            q = _term_row(table, term, r, code_col, first_val)
            if q is None:
                kids = []
                break
            kids.append(q)
            signs.append(-1 if sg == "-" else 1)
        if len(kids) >= 2:
            jobs.append((r, kids, signs, f"'{label(r)[:40]}' = {m.group(0)}"))
    return jobs


def _term_row(table: Table, term: str, r: int, code_col: int | None, first_val: int) -> int | None:
    key = _code_key(term + ".") if re.fullmatch(r"\d{1,3}|[IVXLC]+", term) else None
    prefix = re.compile(rf"^{re.escape(term)}[.)]\s")
    cands = []
    for q in range(table.n_rows):
        if q == r:
            continue
        if code_col is not None and key is not None:
            c = table.cell_at(q, code_col)
            if c is not None and c.col == code_col and _code_key(c.text) == key:
                cands.append(q)
                continue
        for j in range(first_val):
            c = table.cell_at(q, j)
            if c is not None and c.col == j and prefix.match(c.text.strip() + " "):
                cands.append(q)
                break
    return min(cands, key=lambda q: abs(q - r)) if cands else None


def _run_jobs(table: Table, jobs: list[tuple], num_cols: list[int], kind: str) -> None:
    for r, kids, signs, what in jobs:
        for j in num_cols:
            target = table.cell_at(r, j)
            tv = _val(target)
            vals = [_val(table.cell_at(k, j)) for k in kids]
            if tv is None or any(v is None for v in vals) or (tv == 0 and not any(vals)):
                continue  # doğrulanamaz ya da hepsi boş/tire: bilgi taşımaz
            ok = _close(sum(v * sg for v, sg in zip(vals, signs)), tv)
            if not ok and any(sg < 0 for sg in signs) and kind != "formül":
                ok = _close(sum(vals), tv)  # '(-)' etiketli kalem tabloda zaten negatif yazılmış olabilir
            cells = [table.cell_at(k, j) for k in kids] + [target]
            if not ok:
                ok = _try_fix(table, cells, lambda: _close(
                    sum((_val(table.cell_at(k, j)) or 0) * sg for k, sg in zip(kids, signs)), _val(target)))
            _record(table, cells, ok, f"sütun {j + 1}: {what}", kind)


def _hierarchy_checks(table, code_col, num_cols, data, label, is_total, formula_rows=frozenset()) -> None:
    """Kodlu finansal tablolar: üst kalem = alt kalemlerinin toplamı ('(-)' işaretli kalemler çıkarılır).
    Kodsuz 'Toplam' satırı = üstündeki en üst düzey kalemlerin toplamı (ör. VARLIKLAR TOPLAMI = I + ... + X)."""
    code_of = {}
    for r in range(table.n_rows):
        c = table.cell_at(r, code_col)
        k = _code_key(c.text) if c is not None and c.col == code_col else None
        if k is not None:
            code_of[r] = k
    coded = sorted(code_of)

    def sign(r: int) -> int:
        return -1 if "(-)" in label(r).replace(" ", "") else 1

    def block_kids(r: int) -> list[int]:
        """Kodu k olan satırın doğrudan alt kalemleri: k'den sonra, aynı ya da üst düzey bir kod gelene kadar
        (özkaynak değişim tablosunda 'XI.' hem önceki hem cari dönemde geçer)."""
        k = code_of[r]
        kids = []
        for q in coded:
            if q <= r:
                continue
            kq = code_of[q]
            if len(kq) <= len(k):
                break
            if len(kq) == len(k) + 1 and kq[:len(k)] == k:
                kids.append(q)
        return kids

    jobs = []  # (üst satır, alt satırlar, işaretler, açıklama)
    for r in coded:
        if r in formula_rows:
            continue
        kids = block_kids(r)
        if len(kids) >= 2:
            jobs.append((r, kids, [sign(k) for k in kids],
                         f"kalem {table.cell_at(r, code_col).text.strip()} = alt kalemlerinin toplamı"))
    top = min((len(k) for k in code_of.values()), default=0)
    start = 0
    for r in data:
        if r not in code_of and is_total[r]:
            kids = [k for k in coded if start <= k < r and len(code_of[k]) == top]
            if len(kids) >= 2 and r not in formula_rows:
                jobs.append((r, kids, [sign(k) for k in kids], f"'{label(r)[:40]}' = üstündeki ana kalemlerin toplamı"))
            start = r + 1
    _run_jobs(table, jobs, num_cols, "kalem toplamı")


def _inline_kind(label: str) -> str | None:
    """Etiket başındaki madde kodunun türü: 'A.' → 'harf', 'II.' → 'roma', '1.' / '2a.' → 'sayı', 'i.' → 'küçük'."""
    m = re.match(r"^([A-Za-z]{1,4}|\d{1,3}[a-z]?)[.)]\s", label.strip() + " ")
    if not m:
        return None
    t = m.group(1)
    if t[0].isdigit():
        return "sayı"
    if t.islower():
        return "küçük" if re.fullmatch(r"[ivx]+", t) or len(t) == 1 else None
    if len(t) == 1:
        return "harf"
    return "roma" if re.fullmatch(r"[IVXLC]+", t) else None


def _check_column_total(table, r, j, data, is_total, label):
    target = table.cell_at(r, j)
    above = [k for k in data if k < r]
    detail_since_prev_total = []
    for k in reversed(above):
        if is_total[k]:
            break
        detail_since_prev_total.insert(0, k)

    def candidate_sets():
        # 1) Önceki toplamdan sonraki kalemler  2) yukarıdaki ardışık kalem/ara toplam blokları
        if detail_since_prev_total:
            yield detail_since_prev_total
            if prev_total is not None:  # ör. ESAS FAALİYET KÂRI = BRÜT KÂR + gelir/giderler
                yield [prev_total] + detail_since_prev_total
        # 3) etiketin başındaki koda göre en üst düzey kalemler: 'Toplam' = A + B + C + D (i., ii. alt kalemleri hariç)
        kinds = {k: _inline_kind(label(k)) for k in above}
        first = next((kinds[k] for k in above if kinds[k]), None)
        if first:
            yield [k for k in above if kinds[k] == first]
        for s in range(len(above) - 1, -1, -1):
            blk = above[s:]
            yield [k for k in blk if not is_total[k]]
            yield [k for k in blk if is_total[k]]

    tval = _val(target)
    best = None
    prev_total = next((k for k in reversed(above) if is_total[k]), None)
    for rows in candidate_sets():
        if len(rows) < 2:
            continue  # tek satırla eşitlik toplam değildir (ör. Toplam Yükümlülükler = Toplam Varlıklar)
        vals = [_val(table.cell_at(k, j)) for k in rows]
        if any(v is None for v in vals):
            continue
        if _close(sum(vals), tval):
            best = rows
            break
    desc = f"sütun {j + 1}: '{label(r)[:40]}' = üstteki kalemlerin toplamı"
    if best:
        return True, [table.cell_at(k, j) for k in best] + [target], desc
    rows = detail_since_prev_total or [k for k in data if k < r and not is_total[k]]
    cells = [table.cell_at(k, j) for k in rows] + [target]
    ok = _try_fix(table, cells, lambda: _close(sum(_val(table.cell_at(k, j)) or 0 for k in rows), _val(target)))
    return ok, cells, desc


def _try_fix(table, cells, check) -> bool:
    """Toplam tutmuyorsa: ikinci okuması farklı olan tek bir hücreyi değiştirince tutuyor mu?"""
    for c in cells:
        if c is None or not c.alt_text or parse_number(c.alt_text) is None:
            continue
        if _same(c.text, c.alt_text, True):
            continue
        old = c.text
        c.text = clean_numeric_text(c.alt_text)
        if check():
            c.flags.append(f"toplam kontrolüyle düzeltildi: {old!r} → {c.text!r}")
            c.alt_text = old
            return True
        c.text = old
    return False


def _record(table, cells, ok, desc, kind):
    cells = [c for c in cells if c is not None]
    table.checks.append({"tür": kind, "açıklama": desc, "sonuç": "tuttu" if ok else "TUTMADI",
                         "hücreler": [[c.row, c.col] for c in cells]})
    for i, c in enumerate(cells):
        if ok:
            if "toplam kontrolü tuttu" not in c.flags:
                c.flags.append("toplam kontrolü tuttu")
        elif i == len(cells) - 1:  # toplam hücresi
            c.flags.append(f"toplam kontrolü TUTMADI ({desc})")
        else:
            c.flags.append("bağlı olduğu toplam tutmadı")


# ----------------------------------------------------------------------------- skor
def _grouped_cols(table: Table) -> set[int]:
    """Değerlerin çoğunun binlik ayraçla ('1.234.567') yazıldığı sütunlar."""
    out = set()
    for j in range(1, table.n_cols):
        vals = [c.text for c in table.cells if c.col == j and c.row > 0 and not c.header and parse_number(c.text) is not None]
        big = [v for v in vals if len(re.sub(r"\D", "", v)) >= 4]
        sep = r"\." if _STYLE["name"] == "tr" else ","
        if len(big) >= 2 and sum(1 for v in big if re.search(rf"\d{sep}\d{{3}}", v)) >= 0.6 * len(big):
            out.add(j)
    return out


def _normalize_number(text: str, grouped: bool) -> str:
    t = clean_numeric_text(text)
    if grouped and ("," if _STYLE["name"] == "tr" else ".") not in t:
        g = regroup_thousands(t)
        if g:
            return g
    return t


def normalize_numeric_cells(table: Table) -> None:
    for c in table.cells:
        if c.row == 0 or c.header or c.col == 0 or not c.text:
            continue
        t = clean_numeric_text(c.text)
        if not any(ch.isdigit() for ch in t):
            continue
        if t != c.text and parse_number(t) is not None:
            c.text = t
    # İkinci okumayı da aynı biçime getir ki karşılaştırma/toplam denemesi adil olsun
    grouped = _grouped_cols(table)
    for c in table.cells:
        if c.row > 0 and not c.header and c.col > 0 and c.alt_text and any(ch.isdigit() for ch in c.alt_text) \
                and looks_numeric(clean_numeric_text(c.alt_text)):
            c.alt_text = _normalize_number(c.alt_text, c.col in grouped)


def separator_check(table: Table) -> None:
    """Tablodaki sayıların ayraç biçimini belirler ve ondan sapan tek tük değeri düzeltir ('%0.44' → '%0,44')."""
    _STYLE["name"] = table.number_style = number_style(
        [c.text for c in table.cells if c.row > 0 and c.col > 0 and not c.header and looks_numeric(c.text)])
    cells: list[Cell] = []
    grouped = _grouped_cols(table)
    for j in set(range(1, table.n_cols)) - _note_cols(table):
        body = [c for c in table.cells if c.col == j and not c.header and c.text.strip()]
        vals = [c for c in body if is_value(c.text)]
        codes = [tuple(int(p) for p in c.text.strip().split(".")) for c in vals
                 if re.fullmatch(r"\d{1,2}(\.\d{1,2})*", c.text.strip())]
        is_code = len(codes) == len(vals) >= 3 and all(a < b for a, b in zip(codes, codes[1:]))  # kalem no: 1.1, 1.2
        if len(vals) >= 0.6 * len(body) and not is_code:
            # tutar sütununda '18.210447' / '5412.770' ondalık değil, ayracı kaybolmuş tutardır; onu binlik düzeltmesi onarır
            cells += [c for c in vals if not (j in grouped and _BROKEN_GROUP_RE.fullmatch(c.text.strip().strip("()-")))]
    fixed = harmonize_separators([c.text for c in cells])
    for i, new in fixed.items():
        c = cells[i]
        c.flags.append(f"ayraç tablonun biçimine uyduruldu: {c.text!r} → {new!r}")
        if c.alt_text and re.sub(r"[.,\s]", "", c.alt_text) == re.sub(r"[.,\s]", "", new):
            c.alt_text = new
        c.text = new
    if fixed:
        _STYLE["name"] = table.number_style = number_style([c.text for c in cells])


def spelling_check(table: Table) -> None:
    """Etiket/başlık hücrelerinde Türkçe karakter düzeltmesi ve yazım önerisi."""
    for c in table.cells:
        if not c.text.strip() or looks_numeric(c.text):
            continue
        fixed, notes, suggestion = check_label(c.text)
        if not notes:
            continue
        c.flags.extend(notes)
        if fixed != c.text:
            if c.alt_text and fold(c.alt_text) == fold(fixed):
                c.alt_text = fixed
            c.text = fixed
        if suggestion:
            c.alt_text = suggestion


def score_table(table: Table, spellcheck: bool = True, rounding: float = 0.0) -> None:
    """Sinyalleri birleştirip her dolu hücreye 0-100 skor verir.

    rounding: toplam kontrollerinde kabul edilen yuvarlama farkı (birim). Metin katmanında 1 verilir: karakterler
    kesin olduğundan küçük fark kaynağın yuvarlamasıdır (ör. enerji tüketimi tablosunda 356.868 / 356.867).
    """
    _ROUNDING["units"] = rounding
    try:
        _score_table(table, spellcheck)
    finally:
        _ROUNDING["units"] = 0.0
        _STYLE["name"] = "tr"


def _score_table(table: Table, spellcheck: bool) -> None:
    for c in table.cells:
        c.ocr_text = c.text
    separator_check(table)
    normalize_numeric_cells(table)
    if spellcheck:
        spelling_check(table)
    column_format_check(table)
    arithmetic_checks(table)
    scores = []
    for c in table.cells:
        if not c.text.strip():
            c.score = None
            continue
        base = c.min_conf if c.min_conf is not None else (c.conf if c.conf is not None else 100.0)
        s = float(base)
        numeric = looks_numeric(c.text)
        corrected = any(f.startswith(("toplam kontrolüyle düzeltildi", "binlik ayraç düzeltildi", "ayraç tablonun biçimine",
                                      "olası yazım hatası")) for f in c.flags)
        alt_used = any(f.startswith("sütun biçimine uymuyor; ikinci okuma") for f in c.flags)
        if alt_used:
            s = min(s, 75.0)  # toplam kontrolü tutarsa aşağıda yükselir
        elif c.alt_text is not None and not corrected:
            if not c.alt_text.strip():
                if numeric:
                    s = min(s, 85.0)
                    c.flags.append("ikinci okumada değer okunamadı")
            elif _same(c.text, c.alt_text, numeric):
                s = min(100.0, s + 5)
            elif numeric:
                s = min(s, 45.0)
                c.flags.append(f"ikinci okuma farklı: {c.alt_text!r}")
            elif not c.header and (c.row > 0 or table.kind == "bordered"):  # çok satırlı birleşik başlıklarda metin farkı beklenir
                s = min(s, 75.0)
                c.flags.append(f"ikinci okuma farklı: {c.alt_text!r}")
        if any(f.startswith("sütun biçimine uymuyor (") for f in c.flags):
            s = min(s - 30, 55.0)
        if any(f.startswith("Türkçe karakter düzeltildi") for f in c.flags):
            s = min(s, 88.0)
        if any(f.startswith("olası yazım hatası") for f in c.flags):
            s = min(s, 75.0)
        if any(f.startswith(("binlik ayraç düzeltildi", "ayraç tablonun biçimine")) for f in c.flags):
            s = min(s, 80.0)  # otomatik düzeltme: toplam kontrolü tutarsa yükselir
        if any(f.startswith("toplam kontrolü TUTMADI") for f in c.flags):
            s = min(s, 60.0)
        if "bağlı olduğu toplam tutmadı" in c.flags:
            s = min(s, 85.0)
        if "toplam kontrolü tuttu" in c.flags or any(f.startswith("toplam kontrolüyle düzeltildi") for f in c.flags):
            # aritmetik doğrulama güçlü bir kanıttır; yalnız biçim hatası yoksa
            if not any(f.startswith("sütun biçimine uymuyor (") for f in c.flags):
                s = max(s, 95.0 if alt_used else 97.0)
        c.score = round(max(0.0, min(100.0, s)), 1)
        scores.append(c.score)
    table.score = round(float(np.mean(scores)), 1) if scores else None
