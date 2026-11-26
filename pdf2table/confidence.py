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
import re

import cv2
import numpy as np

from .models import Cell, Table
from .layout import group_lines
from .numbers import clean_cell_text, clean_numeric_text, looks_numeric, parse_number, regroup_thousands
from .ocr import ocr_words
from .spelling import check_label, fold

HIGH, MEDIUM = 90.0, 70.0
_TOTAL_RE = re.compile(r"\b(toplam|toplamı|total)\b", re.IGNORECASE)
_DASH = {"-", "—", "–"}


_CORRECTION_PREFIXES = ("toplam kontrolüyle düzeltildi", "binlik ayraç düzeltildi", "Türkçe karakter düzeltildi",
                        "sütun biçimine uymuyor; ikinci okuma kullanıldı")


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
    todo = [c for c in cells if c.text.strip() and c.bbox is not None]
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
    width = max(cr.shape[1] for cr in valid) + 40
    height = sum(cr.shape[0] + gap for cr in valid) + gap
    canvas = np.full((height, width), bg, dtype=np.uint8)
    slots = []  # (y0, y1, cell)
    y = gap
    for c, cr in zip(todo, crops):
        if cr is None:
            continue
        h, w = cr.shape[:2]
        canvas[y:y + h, 20:20 + w] = cr
        slots.append((y, y + h, c))
        y += h + gap
    words = ocr_words(canvas, lang=lang, psm=6)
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
    if not t or t in _DASH or not any(ch.isdigit() for ch in t):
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
        grouped_col = sum(1 for c, _ in shaped if "." in c.text) >= len(shaped) / 2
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
    for r in range(table.n_rows):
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
        if head and re.search(r"\b(dipnot|not|note|notes)\b", head.text, re.IGNORECASE):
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
    if not t or t in _DASH:
        return 0
    return parse_number(t)


def _close(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) <= max(0.011, 1e-9 * abs(b))


def arithmetic_checks(table: Table) -> None:
    """Toplam satırları (sütun toplamı) ve toplam sütunu (satır toplamı) kontrolleri."""
    data = _data_rows(table)
    if not data:
        return
    notes = _note_cols(table)
    num_cols = [j for j in range(1, table.n_cols) if j not in notes]
    label = lambda r: (table.cell_at(r, 0).text if table.cell_at(r, 0) else "")  # noqa: E731
    is_total = {r: _looks_total(label(r)) for r in range(table.n_rows)}

    # --- sütun toplamları: 'Toplam ...' / BÜYÜK HARFLİ ara toplam satırı = üstündeki kalemlerin toplamı
    for r in data:
        if not is_total[r]:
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

    # --- satır toplamı: son sayısal sütun = diğer sayısal sütunların toplamı
    if len(num_cols) >= 3:
        last, parts = num_cols[-1], num_cols[:-1]
        results = []
        for r in data:
            tot = _val(table.cell_at(r, last))
            vals = [_val(table.cell_at(r, j)) for j in parts]
            if tot is None or any(v is None for v in vals):
                results.append((r, None))
                continue
            results.append((r, _close(sum(vals), tot)))
        known = [ok for _, ok in results if ok is not None]
        head = table.cell_at(0, last)
        header_says_total = head is not None and _TOTAL_RE.search(head.text or "")
        if known and (header_says_total or sum(known) / len(known) >= 0.6):
            for r, ok in results:
                cells = [table.cell_at(r, j) for j in parts + [last]]
                desc = f"satır {r + 1}: '{label(r)[:40]}' → son sütun = diğer sütunların toplamı"
                if ok is False:
                    ok = _try_fix(table, cells, lambda: _close(sum(_val(table.cell_at(r, j)) or 0 for j in parts),
                                                                 _val(table.cell_at(r, last))))
                _record(table, cells, ok, desc, "satır toplamı")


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
        for s in range(len(above) - 1, -1, -1):
            blk = above[s:]
            yield [k for k in blk if not is_total[k]]
            yield [k for k in blk if is_total[k]]

    tval = _val(target)
    best = None
    prev_total = next((k for k in reversed(above) if is_total[k]), None)
    for rows in candidate_sets():
        if not rows:
            continue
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
        vals = [c.text for c in table.cells if c.col == j and c.row > 0 and parse_number(c.text) is not None]
        big = [v for v in vals if len(re.sub(r"\D", "", v)) >= 4]
        if len(big) >= 2 and sum(1 for v in big if re.search(r"\d\.\d{3}", v)) >= 0.6 * len(big):
            out.add(j)
    return out


def _normalize_number(text: str, grouped: bool) -> str:
    t = clean_numeric_text(text)
    if grouped and "," not in t:
        g = regroup_thousands(t)
        if g:
            return g
    return t


def normalize_numeric_cells(table: Table) -> None:
    for c in table.cells:
        if c.row == 0 or c.col == 0 or not c.text:
            continue
        t = clean_numeric_text(c.text)
        if not any(ch.isdigit() for ch in t):
            continue
        if t != c.text and parse_number(t) is not None:
            c.text = t
    # İkinci okumayı da aynı biçime getir ki karşılaştırma/toplam denemesi adil olsun
    grouped = _grouped_cols(table)
    for c in table.cells:
        if c.row > 0 and c.col > 0 and c.alt_text and any(ch.isdigit() for ch in c.alt_text) \
                and looks_numeric(clean_numeric_text(c.alt_text)):
            c.alt_text = _normalize_number(c.alt_text, c.col in grouped)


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


def score_table(table: Table, spellcheck: bool = True) -> None:
    """Sinyalleri birleştirip her dolu hücreye 0-100 skor verir."""
    for c in table.cells:
        c.ocr_text = c.text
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
        corrected = any(f.startswith(("toplam kontrolüyle düzeltildi", "binlik ayraç düzeltildi",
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
            elif c.row > 0 or table.kind == "bordered":  # çok satırlı birleşik başlıklarda metin farkı beklenir
                s = min(s, 75.0)
                c.flags.append(f"ikinci okuma farklı: {c.alt_text!r}")
        if any(f.startswith("sütun biçimine uymuyor (") for f in c.flags):
            s = min(s - 30, 55.0)
        if any(f.startswith("Türkçe karakter düzeltildi") for f in c.flags):
            s = min(s, 88.0)
        if any(f.startswith("olası yazım hatası") for f in c.flags):
            s = min(s, 75.0)
        if any(f.startswith("binlik ayraç düzeltildi") for f in c.flags):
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
