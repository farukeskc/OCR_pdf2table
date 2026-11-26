"""Tablo görüntüsü + kelimelerden satır/sütun ızgarasının çıkarılması."""
from __future__ import annotations

import numpy as np

from .detect import _count_long_lines
from .imaging import LineMasks
from .layout import group_lines, median_height
from .models import Cell, Line, Word
from .numbers import clean_cell_text, looks_numeric


# --------------------------------------------------------------------------- sütunlar
def column_separators(lines: list[Line], width: int, hmed: float, min_gap_factor: float = 0.5,
                      noise_frac: float = 0.12) -> list[float]:
    """Kelime kutularının x eksenindeki kapsama profilinden sütun ayraçlarını bulur.

    Satırların çoğunda boş kalan dikey şeritler sütun ayracı kabul edilir. Birkaç satırı
    kesen uzun başlık/etiketler (noise_frac) ayraçları engellemez.
    """
    # Ayraçlar öncelikle gövde (sayı içeren) satırlarından hesaplanır; çok satırlı/taşan başlıklar
    # sütunları birleştirmesin. Başlık kelimeleri daha sonra en çok örtüştükleri sütuna atanır.
    body = [ln for ln in lines if sum(looks_numeric(w.text) for w in ln.words) >= 2]
    multi = body if len(body) >= 3 else ([ln for ln in lines if len(ln.words) >= 2] or lines)
    cov = np.zeros(width + 1, dtype=np.int32)
    for ln in multi:
        row = np.zeros(width + 1, dtype=bool)
        for w in ln.words:
            row[max(0, int(w.x0)):min(width, int(np.ceil(w.x1))) + 1] = True
        cov += row
    thr = int(noise_frac * len(multi))
    free = cov <= thr
    nz = np.where(cov > thr)[0]
    if len(nz) == 0:
        return []
    lo, hi = nz[0], nz[-1]
    seps: list[float] = []
    i = lo
    min_gap = max(4, int(min_gap_factor * hmed))
    while i <= hi:
        if free[i]:
            j = i
            while j <= hi and free[j]:
                j += 1
            if j - i >= min_gap:
                # Ayraç: boşluk içindeki en düşük kapsama bölgesinin ortası
                seg = cov[i:j]
                m = np.where(seg == seg.min())[0]
                seps.append(float(i + (m[0] + m[-1]) / 2))
            i = j
        else:
            i += 1
    return seps


def _assign_col(w: Word, seps: list[float]) -> int:
    """Kelimeyi en çok örtüştüğü sütuna atar."""
    bounds = [-1e9] + seps + [1e9]
    best, best_ov = 0, -1.0
    for k in range(len(bounds) - 1):
        ov = min(w.x1, bounds[k + 1]) - max(w.x0, bounds[k])
        if ov > best_ov:
            best, best_ov = k, ov
    return best


# --------------------------------------------------------------------------- çizgisiz
def build_borderless(words: list[Word], width: int, merge_header: bool = True,
                     merge_wrapped: bool = True) -> tuple[list[list[str]], list[list[float]]]:
    if not words:
        return [], []
    hmed = median_height(words)
    lines = group_lines(words)
    seps = column_separators(lines, width, hmed)
    ncol = len(seps) + 1
    grid: list[list[list[Word]]] = []
    for ln in lines:
        row: list[list[Word]] = [[] for _ in range(ncol)]
        for w in ln.words:
            row[_assign_col(w, seps)].append(w)
        grid.append(row)
    texts = [[clean_cell_text(" ".join(w.text for w in cell)) for cell in row] for row in grid]
    confs = [[float(np.mean([w.conf for w in cell])) if cell else -1.0 for cell in row] for row in grid]
    texts, confs = _postprocess(texts, confs, merge_header, merge_wrapped)
    return texts, confs


def _postprocess(texts, confs, merge_header, merge_wrapped):
    texts, confs = _drop_empty(texts, confs)
    if not texts:
        return texts, confs
    if merge_header:
        texts, confs = _merge_header_rows(texts, confs)
    if merge_wrapped:
        texts, confs = _merge_wrapped_labels(texts, confs)
    return texts, confs


def _drop_empty(texts, confs):
    keep_rows = [i for i, r in enumerate(texts) if any(c.strip() for c in r)]
    texts = [texts[i] for i in keep_rows]
    confs = [confs[i] for i in keep_rows]
    if not texts:
        return [], []
    keep_cols = [j for j in range(len(texts[0])) if any(r[j].strip() for r in texts)]
    return [[r[j] for j in keep_cols] for r in texts], [[r[j] for j in keep_cols] for r in confs]


def _is_data_row(row: list[str]) -> bool:
    return any(looks_numeric(c) and any(ch.isdigit() for ch in c) and not _is_year_like(c) for c in row[1:])


def _is_year_like(c: str) -> bool:
    t = c.strip()
    return len(t) == 4 and t.isdigit() and 1900 <= int(t) <= 2100


def _merge_header_rows(texts, confs):
    """Tablonun başındaki ilk sütunu boş başlık satırlarını tek başlık satırında birleştirir.

    Örn. 'Bağımsız / denetimden / geçmiş / 31 Aralık 2023' -> 'Bağımsız denetimden geçmiş 31 Aralık 2023'
    """
    k = 0
    while k < len(texts) and not texts[k][0].strip() and not _is_data_row(texts[k]):
        k += 1
    if k < 2:
        return texts, confs
    head = [" ".join(t for t in (texts[i][j].strip() for i in range(k)) if t) for j in range(len(texts[0]))]
    hc = [max(confs[i][j] for i in range(k)) for j in range(len(texts[0]))]
    return [head] + texts[k:], [hc] + confs[k:]


def _merge_wrapped_labels(texts, confs):
    """İki satıra taşmış etiketleri birleştirir: yalnız etiket içeren satır + küçük harfle başlayan devam satırı."""
    out_t, out_c = [], []
    i = 0
    while i < len(texts):
        row = texts[i]
        only_label = row[0].strip() and not any(c.strip() for c in row[1:])
        if only_label and i + 1 < len(texts):
            nxt = texts[i + 1][0].strip()
            if nxt and nxt[0].islower():
                merged = list(texts[i + 1])
                merged[0] = row[0].strip() + " " + nxt
                texts[i + 1] = merged
                i += 1
                continue
        out_t.append(row)
        out_c.append(confs[i])
        i += 1
    return out_t, out_c


# --------------------------------------------------------------------------- çizgili
class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def build_bordered(words: list[Word], masks: LineMasks, size: tuple[int, int],
                   merge_header: bool = True, merge_wrapped: bool = True, cell_ocr=None,
                   refine_conf: float = 85.0):
    """Çizgili tablo: ayraçları çizgilerden alır; eksik eksende kelime hizalamasına döner.

    Dönüş: (cells: list[Cell], n_rows, n_cols)
    """
    h, w = size
    hmed = median_height(words) if words else 20
    ys = _count_long_lines(masks.horizontal, axis=1, min_frac=0.5)
    xs = _count_long_lines(masks.vertical, axis=0, min_frac=0.5)
    lines = group_lines(words) if words else []

    # Satır ayraçları
    bands_h = max(0, len(ys) - 1)
    use_rule_rows = bands_h >= max(2, 0.5 * max(1, len(lines)))
    if use_rule_rows:
        row_bounds = _with_edges(ys, h)
    else:
        row_bounds = _line_bounds(lines, h)
    # Sütun ayraçları
    inner_x = [x for x in xs if 0.02 * w < x < 0.98 * w]
    if inner_x:
        col_bounds = _with_edges(xs, w)
        use_rule_cols = True
    else:
        col_bounds = [0.0] + column_separators(lines, w, hmed) + [float(w)]
        use_rule_cols = False

    nr, nc = len(row_bounds) - 1, len(col_bounds) - 1
    if nr <= 0 or nc <= 0:
        return [], 0, 0

    # Birleşik hücreler: ayraç çizgisi o bantta yoksa komşu hücreleri birleştir
    dsu = _DSU(nr * nc)
    if use_rule_rows and use_rule_cols:
        for r in range(nr):
            ya, yb = int(row_bounds[r]), int(row_bounds[r + 1])
            for c in range(1, nc):
                x = int(col_bounds[c])
                band = masks.vertical[ya + 3:max(ya + 4, yb - 3), max(0, x - 3):x + 4]
                if band.size and (band.max(axis=1) > 0).mean() < 0.5:
                    dsu.union(r * nc + c - 1, r * nc + c)
        for c in range(nc):
            xa, xb = int(col_bounds[c]), int(col_bounds[c + 1])
            for r in range(1, nr):
                y = int(row_bounds[r])
                band = masks.horizontal[max(0, y - 3):y + 4, xa + 3:max(xa + 4, xb - 3)]
                if band.size and (band.max(axis=0) > 0).mean() < 0.5:
                    dsu.union((r - 1) * nc + c, r * nc + c)

    groups: dict[int, list[int]] = {}
    for i in range(nr * nc):
        groups.setdefault(dsu.find(i), []).append(i)
    owner = {}
    cells: dict[int, Cell] = {}
    for root, members in groups.items():
        rs = [m // nc for m in members]
        cs = [m % nc for m in members]
        r0, c0 = min(rs), min(cs)
        rect = (max(rs) - r0 + 1) * (max(cs) - c0 + 1) == len(members)
        if not rect:  # dikdörtgen değilse birleştirmeyi yok say
            for m in members:
                cells[m] = Cell(m // nc, m % nc, "")
                owner[m] = m
            continue
        cells[root] = Cell(r0, c0, "", row_span=max(rs) - r0 + 1, col_span=max(cs) - c0 + 1)
        for m in members:
            owner[m] = root

    cell_words: dict[int, list[Word]] = {}
    for wd in words:
        r = _find_band(row_bounds, wd.cy)
        c = _find_band(col_bounds, wd.cx)
        if r is None or c is None:
            continue
        cell_words.setdefault(owner[r * nc + c], []).append(wd)
    for key, ws in cell_words.items():
        sub = group_lines(ws)
        cells[key].text = clean_cell_text(" ".join(ln.text for ln in sub))
        cells[key].conf = float(np.mean([x.conf for x in ws]))

    # Hücre bazlı ikinci okuma: güveni düşük ya da çok kısa (ör. 'TL', '%') tek satırlık hücreler
    if cell_ocr is not None:
        for key, ws in cell_words.items():
            c = cells[key]
            single_line = len(group_lines(ws)) == 1
            if not single_line or not (c.conf < refine_conf or len(c.text) <= 3):
                continue
            box = (col_bounds[c.col], row_bounds[c.row], col_bounds[c.col + c.col_span], row_bounds[c.row + c.row_span])
            txt, conf = cell_ocr(box)
            txt = clean_cell_text(txt)
            if txt and conf > c.conf:
                c.text, c.conf = txt, conf

    result = sorted(cells.values(), key=lambda c: (c.row, c.col))
    return _cells_postprocess(result, nr, nc, merge_header, merge_wrapped, keep_spans=use_rule_rows and use_rule_cols)


def _cells_postprocess(cells, nr, nc, merge_header, merge_wrapped, keep_spans):
    if keep_spans and any(c.row_span > 1 or c.col_span > 1 for c in cells):
        # Birleşik hücre varsa satır birleştirme yapmadan, yalnız boş satır/sütunları at
        return _drop_empty_cells(cells, nr, nc)
    texts = [["" for _ in range(nc)] for _ in range(nr)]
    confs = [[-1.0 for _ in range(nc)] for _ in range(nr)]
    for c in cells:
        texts[c.row][c.col] = c.text
        confs[c.row][c.col] = c.conf if c.conf is not None else -1.0
    if keep_spans:
        texts, confs = _drop_empty(texts, confs)
    else:
        texts, confs = _postprocess(texts, confs, merge_header, merge_wrapped)
    out = [Cell(i, j, t, conf=None if confs[i][j] < 0 else confs[i][j])
           for i, row in enumerate(texts) for j, t in enumerate(row)]
    return out, len(texts), len(texts[0]) if texts else 0


def _drop_empty_cells(cells, nr, nc):
    used_r = sorted({r for c in cells if c.text.strip() for r in range(c.row, c.row + c.row_span)})
    used_c = sorted({k for c in cells if c.text.strip() for k in range(c.col, c.col + c.col_span)})
    rmap = {r: i for i, r in enumerate(used_r)}
    cmap = {k: i for i, k in enumerate(used_c)}
    out = []
    for c in cells:
        rr = [rmap[r] for r in range(c.row, c.row + c.row_span) if r in rmap]
        cc = [cmap[k] for k in range(c.col, c.col + c.col_span) if k in cmap]
        if not rr or not cc:
            continue
        out.append(Cell(rr[0], cc[0], c.text, row_span=len(rr), col_span=len(cc), conf=c.conf))
    return out, len(used_r), len(used_c)


def _with_edges(pos: list[int], size: int) -> list[float]:
    b = [float(p) for p in pos]
    if not b or b[0] > 0.03 * size:
        b = [0.0] + b
    if b[-1] < 0.97 * size:
        b = b + [float(size)]
    return b


def _line_bounds(lines: list[Line], size: int) -> list[float]:
    if not lines:
        return [0.0, float(size)]
    b = [0.0]
    for a, c in zip(lines, lines[1:]):
        b.append((a.y1 + c.y0) / 2)
    b.append(float(size))
    return b


def _find_band(bounds: list[float], v: float):
    for i in range(len(bounds) - 1):
        if bounds[i] <= v < bounds[i + 1]:
            return i
    return None
