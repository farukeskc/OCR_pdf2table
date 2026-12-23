"""Tablo görüntüsü + kelimelerden satır/sütun ızgarasının çıkarılması."""
from __future__ import annotations

import re

import numpy as np

from .detect import _count_long_lines
from .imaging import LineMasks
from .header import (Columns, add_note_column, analyse_columns, assign_col, assign_line, collapse_spans, header_cells,
                     header_end, inner_headers, is_period_label, is_value, join_header, repeat_block_headers,
                     skip_titles)
from .layout import group_lines, median_height
from .models import Cell, Line, Word
from .numbers import clean_cell_text, clean_numeric_text, is_dash, looks_numeric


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


def gap_columns(lines: list[Line], seps: list[float], hmed: float) -> list[float]:
    """Seyrek dolu ara sütunları ayırır (ör. yalnız birkaç kalemde dolu 'Dipnot' sütunu: '(5.III.a)').

    Ayraçlar satırların çoğunda boş kalan şeritlerden bulunduğu için böyle bir sütun komşu sütunlar arasındaki
    boşlukta kalır ve kelimeleri örtüşmeye göre yanlışlıkla bir komşuya (çoğu zaman tutar sütununa) düşer.
    İki komşu sütunun kelimelerine değmeyen ve en az iki satırda geçen kelimeler kendi sütunlarını oluşturur.
    """
    if not seps:
        return seps
    bounds = [-1e9] + seps + [1e9]
    cols: list[list[Word]] = [[] for _ in range(len(bounds) - 1)]
    attached: set[int] = set()  # soldaki kelimeye kelime aralığıyla bitişik: o öbeğin devamı ('... itibarıyla bakiyeler')
    for ln in lines:
        for i, w in enumerate(ln.words):
            cols[assign_col(w, seps)].append(w)
            if i and w.x0 - ln.words[i - 1].x1 <= 1.2 * hmed:
                attached.add(id(w))
    out = list(seps)
    for k, s in enumerate(seps):
        left = [w for w in cols[k] if w.x1 <= s]
        right = [w for w in cols[k + 1] if w.x0 >= s]
        if not left or not right:
            continue
        # komşu sütunların gövdesi: kelimelerin çoğunun kapladığı aralık (uç değerler hariç)
        l_edge = float(np.percentile([w.x1 for w in left], 80))
        r_edge = float(np.percentile([w.x0 for w in right], 20))
        mids = [w for w in cols[k] + cols[k + 1] if w.x0 > l_edge + 0.3 * hmed and w.x1 < r_edge - 0.3 * hmed
                and id(w) not in attached]
        rows = {round(w.cy / max(1.0, hmed)) for w in mids}
        if (len(mids) < 2 or len(rows) < 2) and not any(_is_note_beside_value(w, lines) for w in mids):
            continue
        a, b = min(w.x0 for w in mids), max(w.x1 for w in mids)
        out.remove(s)
        out += [(l_edge + a) / 2, (b + r_edge) / 2]
    return sorted(out)


def _is_note_beside_value(w: Word, lines: list[Line]) -> bool:
    """Tek satırda dolu dipnot sütunu: tutarın solunda ayrı duran kısa sayı ('13   (1.906.553)')."""
    if not re.fullmatch(r"\d{1,2}", w.text.strip()):
        return False
    ln = next(ln for ln in lines if any(x is w for x in ln.words))
    after = [x for x in ln.words if x.x0 > w.x1]
    return bool(after) and is_value(after[0].text) and len(after[0].text) >= 4 and after[0].x0 - w.x1 >= 0.8 * w.h


_FOOTNOTE_RE = re.compile(r"\(\d{1,2}(?:\s*,\s*\d{1,2})*\)")  # '(5,10)': etiketin dipnot işareti

# --------------------------------------------------------------------------- çizgisiz
Grid = list[list[Cell]]


def _union(a: tuple | None, b: tuple | None):
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _merge_cells(a: Cell, b: Cell) -> Cell:
    """İki hücreyi (ör. çok satırlı başlık) metin, kutu ve güven açısından birleştirir."""
    text = " ".join(t for t in (a.text.strip(), b.text.strip()) if t)
    confs = [c for c in (a.conf, b.conf) if c is not None]
    mins = [c for c in (a.min_conf, b.min_conf) if c is not None]
    bold = a.bold if not a.text.strip() or not b.text.strip() or a.bold == b.bold else None
    if not a.text.strip():
        bold = b.bold
    return Cell(a.row, a.col, text, conf=(sum(confs) / len(confs)) if confs else None,
                min_conf=min(mins) if mins else None, bbox=_union(a.bbox, b.bbox), bold=bold,
                flags=a.flags + b.flags)


def build_borderless(words: list[Word], width: int, merge_header: bool = True, merge_wrapped: bool = True,
                     masks: LineMasks | None = None) -> tuple[list[Cell], int, int]:
    if not words:
        return [], 0, 0
    hmed = median_height(words)
    lines = _join_stray_dashes(group_lines(words), hmed)
    lines = lines[skip_titles(lines, hmed):]
    k = header_end(lines, hmed)
    grid = _grid_with_header(lines, k, width, hmed, merge_header, merge_wrapped, masks) if k else None
    if grid is None:  # başlığı ya da sayısal sütunu olmayan tablo
        lines, seps, cols = _find_columns(lines, [], width, hmed)
        grid = _postprocess(_grid(lines, seps, hmed, cols.values if cols else []), merge_header, merge_wrapped)
    return _flatten(grid)


def _join_stray_dashes(lines: list[Line], hmed: float) -> list[Line]:
    """Yalnız '-' içeren satır, kutusu biraz kaymış bir sıfır değeridir: en yakın satıra katılır."""
    out: list[Line] = []
    for i, ln in enumerate(lines):
        if not all(is_dash(w.text) for w in ln.words):
            out.append(ln)
            continue
        near = [o for o in lines[max(0, i - 1):i + 2] if o is not ln and not all(is_dash(w.text) for w in o.words)
                and abs(o.cy - ln.cy) <= 0.9 * hmed
                and all(w.x0 > v.x1 or w.x1 < v.x0 for w in ln.words for v in o.words)]
        if near:
            o = min(near, key=lambda o: abs(o.cy - ln.cy))
            o.words[:] = sorted(o.words + ln.words, key=lambda w: w.x0)
        else:
            out.append(ln)
    return out


def _grid(lines: list[Line], seps: list[float], hmed: float, values: list[int]) -> Grid:
    return [[Cell.from_words(i, j, ws, clean_cell_text(" ".join(w.text for w in ws)))
             for j, ws in enumerate(assign_line(ln, seps, hmed, values))] for i, ln in enumerate(lines)]


def _grid_with_header(lines: list[Line], k: int, width: int, hmed: float, merge_header: bool, merge_wrapped: bool,
                      masks: LineMasks | None) -> Grid | None:
    """Sütunları gövdeden, başlığı kendi yerleşiminden çözer. Başlık bulunamazsa None."""
    body = lines[k:]
    # geniş/ortalanmış başlık kelimeleri sütun ayraçlarını bozmasın; gövde çok kısaysa tüm satırlara bakılır
    enough = sum(1 for ln in body if sum(looks_numeric(w.text) for w in ln.words) >= 2) >= 3
    runs = inner_headers(body, hmed)
    inner = [body[a:b] for a, b in runs]
    ends = [body[b] for _, b in runs]  # iç başlığın altındaki ilk veri satırı
    body = [ln for i, ln in enumerate(body) if not any(a <= i < b for a, b in runs)]
    y_ends = [ln.y0 for ln in ends]
    body, _, cols = _find_columns(body, lines[:k] if not enough else [], width, hmed)
    if cols is None:
        return None
    cols = add_note_column(cols, lines[:k], body, hmed)
    rest = _grid(body, cols.seps, hmed, cols.values)
    for run, y in reversed(list(zip(inner, y_ends))):
        rows = header_cells(run, cols, hmed, masks)[2]
        at = next(i for i, ln in enumerate(body) if ln.y1 > y)
        rest.insert(at, [join_header([r[j] for r in rows], j) for j in range(len(cols.seps) + 1)])
    return _attach_header(lines[:k], rest, cols, hmed, merge_header, merge_wrapped, masks)


def _find_columns(body: list[Line], extra: list[Line], width: int, hmed: float
                  ) -> tuple[list[Line], list[float], Columns | None]:
    """Gövdenin sütun ayraçları; çizgi kırıntıları temizlenmiş gövdeyle birlikte. extra: yalnız ayraç bulurken
    bakılan ek (başlık) satırlar. Sayısal sütun yoksa Columns yerine None."""
    def find(b: list[Line]) -> list[float]:
        return gap_columns(extra + b, column_separators(extra + b, width, hmed), hmed)

    seps = _split_value_columns(body, find(body), hmed)
    noise = _noise_dashes(body, seps)
    if noise:
        body = [Line(ws) for ln in body if (ws := [w for w in ln.words if id(w) not in noise])]
        seps = _split_value_columns(body, find(body), hmed)
    cols = analyse_columns(body, seps)
    if cols is not None:
        keep = _drop_label_seps(body, cols, hmed)
        if len(keep) < len(seps):
            seps, cols = keep, analyse_columns(body, keep)
    elif not extra:
        seps = _drop_label_seps(body, Columns(seps, [], []), hmed)
        body, seps = _text_columns(body, seps, width, hmed)
    return body, seps, cols


def _text_columns(body: list[Line], seps: list[float], width: int, hmed: float) -> tuple[list[Line], list[float]]:
    """Sayısız listede sağa dayalı uzun metnin soldaki sütuna değdiği satırlar ('Romanya Üretim, Satış ve Pazarlama')
    ayracı gizler. Satırların çoğunda boş kalan şerit aranır, öbek o şeride en yakın kelime arasından bölünür."""
    new: list[float] = []
    for s in column_separators(body, width, hmed, noise_frac=0.3):
        if new and s - new[-1] < 1.5 * hmed:  # aynı boşluk, içine taşan tek bir ad yüzünden ikiye bölünmüş
            new[-1] = (new[-1] + s) / 2
        else:
            new.append(s)
    if len(body) < 5 or len(new) <= len(seps):
        return body, seps
    out = []
    for ln in body:
        words = []
        for w in ln.words:
            parts = w.parts or [w]
            for s in new:
                k = min(range(1, len(parts)), key=lambda k: abs((parts[k - 1].x1 + parts[k].x0) / 2 - s), default=None)
                if k is not None and w.x0 < s - hmed and w.x1 > s + hmed:
                    words += [Word(" ".join(p.text for p in ps), ps[0].x0, min(p.y0 for p in ps), ps[-1].x1,
                                   max(p.y1 for p in ps), w.conf, w.bold, list(ps)) for ps in (parts[:k], parts[k:])]
                    break
            else:
                words.append(w)
        out.append(Line(words))
    filled = [sum(any(assign_col(w, new) == j for w in ln.words) for ln in out) for j in range(len(new) + 1)]
    return (out, new) if min(filled) >= 0.7 * len(out) else (body, seps)


def _split_value_columns(body: list[Line], seps: list[float], hmed: float) -> list[float]:
    """Boşluktan bulunamayan değer sütunlarını sağ kenar hizasından ayırır.

    Uzun bir etiket ilk tutarın soluna kadar gelirse ('Repo işlemlerinden sağlanan fonlar' | '238.145') ya da araya
    giren başlık satırları boşlukları kapatırsa birden çok sütun tek sütun görünür. Tutarlar sağa dayalı yazıldığı
    için aynı sütundakiler aynı x'te biter.
    """
    bounds = [-1e9] + list(seps) + [1e9]
    out = list(seps)
    for j in range(len(bounds) - 1):
        rows = [[w for w in ln.words if bounds[j] <= w.cx < bounds[j + 1]] for ln in body]
        rows = [r for r in rows if r]
        tails = []  # her satırın sonundaki tutarlar; öncesindeki kelimeden ayrık olanlar
        for r in rows:
            t = []
            for i in range(len(r) - 1, -1, -1):
                w = r[i]
                if not is_value(w.text) or _FOOTNOTE_RE.fullmatch(w.text.strip()):
                    break
                if i and w.x0 - r[i - 1].x1 < 0.5 * hmed:
                    break
                t.append(w)
            tails.append(t)
        clusters: list[list[Word]] = []
        for w in sorted((w for t in tails for w in t), key=lambda w: w.x1):
            if clusters and w.x1 - clusters[-1][-1].x1 <= 0.5 * hmed:
                clusters[-1].append(w)
            else:
                clusters.append([w])
        filled = sum(bool(t) for t in tails)
        few = filled == 2 and len({len(t) for t in tails if t}) == 1 and j > 0  # iki satırlık tablo: ikisi de aynı düzende
        clusters = [c for c in clusters if len(c) >= max(2 if few else 3, 0.5 * filled)]
        if j:
            if len(clusters) < 2 or filled < 0.6 * len(rows):
                continue
            clusters = clusters[1:]
        for c in clusters:
            ids = {id(w) for w in c}
            x = min(w.x0 for w in c)
            left = [max((w.x1 for w in r if w.x1 <= w2.x0), default=None) for r in rows for w2 in r if id(w2) in ids]
            left = [v for v in left if v is not None]
            if len(left) < 0.5 * len(c):  # solunda bir şey yok: ayrılacak sütun da yok
                continue
            edge = max((v for v in left if v < x), default=x)
            out.append((edge + x) / 2)
    return sorted(out)


def _noise_dashes(body: list[Line], seps: list[float]) -> set[int]:
    """OCR'da çizgi kırıntısından doğan sahte sütunlar: yalnız '—' içeren ve satırların azında dolu olanlar."""
    cols: dict[int, list[Word]] = {}
    for ln in body:
        for w in ln.words:
            cols.setdefault(assign_col(w, seps), []).append(w)
    return {id(w) for ws in cols.values() if all(w.text.strip() == "—" for w in ws) and len(ws) <= 0.25 * len(body)
            for w in ws}


def _drop_label_seps(body: list[Line], cols: Columns, hmed: float) -> list[float]:
    """Etiketin içinden geçen ayraçları kaldırır ('Alınan | Faizler'): ayracın iki yanındaki kelimeler satırların
    çoğunda birbirine yalnız kelime aralığıyla bağlıysa orada sütun yoktur."""
    keep = []
    for i, s in enumerate(cols.seps):
        if i in cols.values or i + 1 in cols.values:
            keep.append(s)
            continue
        gaps, filled = [], 0
        for ln in body:
            left = [w for w in ln.words if assign_col(w, cols.seps) == i]
            right = [w for w in ln.words if assign_col(w, cols.seps) == i + 1]
            filled += bool(right)
            if left and right:
                gaps.append(min(w.x0 for w in right) - max(w.x1 for w in left))
        limit = (0.7 if filled > 1 else 1.5) * hmed  # tek satırda dolu metin sütunu: büyük olasılıkla etiketin sonu
        near = sum(g <= limit for g in gaps)
        wide = len(gaps) - near
        if near <= wide or near == 0:
            keep.append(s)
    return keep


def _attach_header(lines: list[Line], body: Grid, cols: Columns, hmed: float, merge_header: bool, merge_wrapped: bool,
                   masks: LineMasks | None) -> Grid | None:
    """Gövdeden önceki satırları başlık / tablo adı / ara başlık olarak ayırıp gövdeye ekler."""
    a, b, rows = header_cells(lines, cols, hmed, masks)
    if not rows:
        return None
    ncol = len(cols.seps) + 1
    if merge_header:
        head = [[join_header([r[j] for r in rows], j) for j in range(ncol)]]
    else:
        head = [[join_header([r[j]], j) for j in range(ncol)] for r in rows]
    top = _grid(lines[:a], cols.seps, hmed, cols.values)
    under: Grid = []  # başlığın üstüne basılmış bölüm adı ('Esas faaliyet karı'): başlığın altına, kendi satırına
    if top and merge_header and _label_continues(top[-1], head[0], hmed):
        j = next(j for j, c in enumerate(top[-1]) if c.text.strip())
        head[0][j] = _merge_cells(top[-1][j], head[0][j])
        head[0][j].header = True
        top.pop()
    if merge_header and all(not c.text.strip() for r in top for c in r[cols.first:]):
        top, under = [], top
    grid = _drop_empty(top + head + under + _grid(lines[b:], cols.seps, hmed, cols.values) + body)
    n = max(i for i, r in enumerate(grid) if any(c.header for c in r)) + 1
    if cols.notes is not None and merge_header:
        # Notlar sütununda yalnız dipnot numarası olur; '... öncesi faaliyet | karı' taşan etiketin son kelimesidir
        for r in grid[n:]:
            note = next((c for c in r if c.col == cols.notes), None)
            left = next((c for c in r if note is not None and c.col == note.col - 1), None)
            if left is not None and left.text.strip() and re.fullmatch(r"[a-zçğıöşü][^\W\d_]{2,}\D*", note.text.strip()):
                i, k = r.index(left), r.index(note)
                r[i], r[k] = _merge_cells(left, note), Cell(note.row, note.col, "", bbox=note.bbox)
                r[i].col = left.col
    # birkaç satırlık gövdede sayısal sütunlar yeniden sayılarak bulunamaz; bilinenler verilir
    known = [i for i, c in enumerate(grid[n - 1]) if c.col in cols.values]
    n += len(under)  # bölüm adı kalemlerin girintisi için ölçü değildir
    grid = grid[:n] + (_merge_wrapped_labels(grid[n:], known) if merge_wrapped else grid[n:])
    return repeat_block_headers(grid) if merge_header else grid


def _label_continues(row: list[Cell], head: list[Cell], hmed: float) -> bool:
    """Etiket sütununun başlığı sayısal başlıklardan önceki satırda mı başlıyor ('... Yansıtılan Finansal' / 'Varlıklar')?"""
    cells = [c for c in row if c.text.strip()]
    if len(cells) != 1 or _INLINE_CODE.match(cells[0].text):
        return False
    below = head[next(j for j, c in enumerate(row) if c.text.strip())]
    return bool(below.text.strip()) and below.bbox[1] - cells[0].bbox[3] <= 0.8 * hmed


def _flatten(grid: Grid) -> tuple[list[Cell], int, int]:
    out = []
    for i, row in enumerate(grid):
        for j, c in enumerate(row):
            c.row, c.col = i, j
            out.append(c)
    return out, len(grid), (len(grid[0]) if grid else 0)


def _postprocess(grid: Grid, merge_header: bool, merge_wrapped: bool) -> Grid:
    grid = _drop_empty(grid)
    if not grid:
        return grid
    if merge_header:
        grid = _merge_header_rows(grid)
    if merge_wrapped:
        grid = _merge_wrapped_labels(grid)
    return grid


def _is_junk(t: str) -> bool:
    t = t.strip()
    return bool(t) and len(t) <= 2 and not any(ch.isalnum() for ch in t) and t not in ("-", "%")


def _drop_empty(grid: Grid) -> Grid:
    grid = [r for r in grid if any(c.text.strip() for c in r)]
    if not grid:
        return []
    keep = []
    for j in range(len(grid[0])):
        vals = [r[j].text.strip() for r in grid if r[j].text.strip()]
        # boş sütunlar ve yalnızca tek bir gürültü işareti ('—', '|') içeren sütunlar atılır
        if vals and not (len(vals) == 1 and _is_junk(vals[0])):
            keep.append(j)
    return [[r[j] for j in keep] for r in grid]


def _is_data_row(row: list[str]) -> bool:
    return any(looks_numeric(c) and any(ch.isdigit() for ch in c) and not _is_year_like(c) for c in row[1:])


def _is_year_like(c: str) -> bool:
    t = c.strip()
    return len(t) == 4 and t.isdigit() and 1900 <= int(t) <= 2100


def _merge_header_rows(grid: Grid) -> Grid:
    """Tablonun başındaki ilk sütunu boş başlık satırlarını tek başlık satırında birleştirir.

    Örn. 'Bağımsız / denetimden / geçmiş / 31 Aralık 2023' -> 'Bağımsız denetimden geçmiş 31 Aralık 2023'
    """
    k = 0
    while k < len(grid) and not grid[k][0].text.strip() and not _is_data_row([c.text for c in grid[k]]):
        k += 1
    if k < 2:
        return grid
    head = list(grid[0])
    for i in range(1, k):
        head = [_merge_cells(a, b) for a, b in zip(head, grid[i])]
    return [head] + grid[k:]


_GENITIVE = re.compile(r"(?:lar|ler)[ıi]n$|[nN][ıiuü]n$")  # 'yatırımların', 'kredilerin', 'bankanın'


def _all_caps(t: str) -> bool:
    letters = [ch for ch in t if ch.isalpha()]
    return len(letters) >= 3 and all(ch.isupper() for ch in letters)


_INLINE_CODE = re.compile(r"^(?:\d{1,3}[a-zçğıöşü]?|[IVXLC]{1,5}|[ivx]{1,5}|[a-zçğıöşü])[.)]\s")  # '2a.', 'IV.', 'ii.', 'b)'
_CODE_RE = re.compile(r"^(?:[IVXLC]+|\d{1,3})(?:\.\d{1,3})*\.?$|^[a-zçğıöşü]\)$|^\(\d{1,2}\)$")
_CONNECTORS = {"ve", "veya", "ile", "ya", "da", "de", "ait", "olan", "için", "göre", "dair", "ilişkin", "bağlı",
               "kar", "kâr", "zarar", "diğer", "the", "and", "of", "or", "&"}


def _value_columns(grid: Grid) -> list[int]:
    """Dolu hücrelerinin çoğu sayı ya da tire olan sütunlar (en az iki gerçek sayı içeren)."""
    out = []
    for j in range(1, len(grid[0])):
        vals = [r[j].text.strip() for r in grid if r[j].text.strip()]
        nums = [v for v in vals if looks_numeric(v)]
        if sum(any(ch.isdigit() for ch in v) for v in nums) >= 2 and len(nums) >= 0.6 * len(vals):
            out.append(j)
    return out


def _merge_rows(a: list[Cell], b: list[Cell]) -> list[Cell]:
    """Üst satırın metnini alt satırın önüne ekler; sonuç alt satırın yerini alır."""
    return [_merge_cells(x, y) if x.text.strip() else y for x, y in zip(a, b)]


def _merge_wrapped_labels(grid: Grid, value_cols: list[int] | None = None) -> Grid:
    """Birden çok satıra taşmış etiketleri tek satırda toplar.

    Finansal tablolarda uzun etiket alt satıra kayar; değerler etiketin son satırında (ör. '... Yansıtılan
    Finansal' / '1.2 Varlıklar  13.735.481'), ilk satırında (devam satırı küçük harfle başlar) ya da iki satırın
    ortasında durabilir. Yalnız etiket içeren bir satırın, kendinden sonraki satırla birleşmesi için ya etiket
    sütununu sonuna kadar doldurmuş olması (satır sonuna gelip kaydığı için), ya bağlaçla bitmesi ya da sonraki
    satırın küçük harfle başlaması / etiketinin boş olması gerekir. 'VARLIKLAR' gibi kısa ara başlıklar böylece
    korunur.
    """
    if len(grid) < 2:
        return grid
    vcols = _value_columns(grid) + (value_cols or [])
    text_table = not vcols and len(grid[0]) >= 2 and \
        sum(all(c.text.strip() for c in r) for r in grid) >= 0.7 * len(grid)
    first_val = min(vcols) if vcols else (1 if text_table else len(grid[0]))
    lab = list(range(min(first_val, len(grid[0]))))
    if not lab:
        return grid
    hs = [c.bbox[3] - c.bbox[1] for r in grid for c in r if c.text.strip() and c.bbox]
    h = float(np.median(hs)) if hs else 20.0
    ext = {}
    for j in lab:
        xs = [r[j].bbox[2] for r in grid if r[j].text.strip() and r[j].bbox]
        if xs:
            ext[j] = float(np.percentile(xs, 95))

    def texts(row, cols):
        return [row[j].text.strip() for j in cols if row[j].text.strip()]

    def label_only(row):
        return not any(c.header for c in row) and bool(texts(row, lab)) and not texts(row, range(first_val, len(row)))

    def code(row):
        return any(_CODE_RE.match(t) for t in texts(row, lab[:1])) if len(lab) > 1 else False

    def label_text(row):
        ts = [t for t in texts(row, lab) if not _CODE_RE.match(t)]
        return " ".join(ts)

    def full(row):
        # sütun sonuna dayanmış VE başlı başına uzun (~20+ karakter) satır: kısa etiketli tablolarda 'Altın'
        # gibi bir kelime de sütun sonuna yakın düşer, ama taşıp kayan bir etiket değildir
        js = [j for j in lab if row[j].text.strip() and row[j].bbox and j in ext]
        if not js:
            return False
        c = row[js[-1]]
        return c.bbox[2] >= ext[js[-1]] - 2 * h and c.bbox[2] - c.bbox[0] >= 10 * h

    def ends_open(row):
        t = label_text(row)
        last = t.split()[-1].lower() if t.split() else ""
        # Türkçe tamlayan eki ('Yatırımların', 'Şirketin' değil 'Bankanın'): ardından bir baş isim gelmeli
        if is_dash(last):  # tek başına '-' boş değerdir, açık kalmış etiket değil
            return False
        return last in _CONNECTORS or t.endswith((",", "-", "/", "(")) or bool(_GENITIVE.search(last))

    def caps_pair(a, b):
        """Aynı kalınlıkta, tamamı büyük harfli iki satır: 'SÜRDÜRÜLEN FAALİYETLER VERGİ' / 'ÖNCESİ KARI / ZARARI'.
        Büyük harfli ara başlıkların altındaki kalemler farklı kalınlıkta yazıldığından (weight_break) etkilenmez."""
        ta, tb = label_text(a), label_text(b)
        wa = {c.bold for c in a[:first_val] if c.text.strip()}
        wb = {c.bold for c in b[:first_val] if c.text.strip()}
        return (len(wa) == 1 and wa == wb and None not in wa and _all_caps(ta) and _all_caps(tb))

    def starts_lower(row):
        # 'ii. B ve C maddeleri ...' küçük harfle başlasa da yeni bir kalemdir, devam satırı değil
        t = label_text(row)
        return bool(t) and t[0].islower() and not _INLINE_CODE.match(t)

    def adjacent(a, b):
        ya = max((c.bbox[3] for c in a if c.text.strip() and c.bbox), default=None)
        yb = min((c.bbox[1] for c in b if c.text.strip() and c.bbox), default=None)
        return ya is None or yb is None or yb - ya <= 1.2 * h

    def label_x0(row):
        xs = [row[j].bbox[0] for j in lab if row[j].text.strip() and row[j].bbox and not _CODE_RE.match(row[j].text.strip())]
        return min(xs) if xs else None

    lx = [x for r in grid if (x := label_x0(r)) is not None]
    min_x0 = min(lx) if lx else 0.0

    def indented_pair(a, b):
        """Kalemler girintili, ara başlıklar ('Varlıklar') sola dayalıysa: girintili, değersiz bir satır
        hemen altındaki aynı girintideki kalemin ilk satırıdır."""
        xa, xb = label_x0(a), label_x0(b)
        return xa is not None and xb is not None and xa > min_x0 + 0.5 * h and abs(xa - xb) <= 0.5 * h

    def dash_only_values(row):
        vals = texts(row, range(first_val, len(row)))
        return bool(vals) and all(is_dash(v) for v in vals)

    def complementary(a, b):
        """Etiketi iki satıra bölünmüş, değerleri satırlara dağılmış kalem: üstte yalnız '--', altta diğer değerler."""
        if not (dash_only_values(a) and (starts_lower(b) or not label_text(b))):
            return False
        return not any(a[j].text.strip() and b[j].text.strip() for j in range(first_val, len(a)))

    def inline_code(row):
        return bool(_INLINE_CODE.match(label_text(row)))

    def weight_break(a, b):
        """Kalın ara başlık ('Maliyet / yeniden değerlenmiş değer') altındaki normal yazılı kalem ('Arsalar')
        ayrı satırdır; taşan bir etiketin satırları aynı fontla yazılır (yalnız metin katmanında bilinir)."""
        wa = {row_c.bold for row_c in a[:first_val] if row_c.text.strip() and not _CODE_RE.match(row_c.text.strip())}
        wb = {row_c.bold for row_c in b[:first_val] if row_c.text.strip() and not _CODE_RE.match(row_c.text.strip())}
        return len(wa) == 1 and len(wb) == 1 and None not in wa | wb and wa != wb

    def hanging(a, b):
        """Asılı girinti: '2a. Parasal Finansal Varlıklar (Kasa, Banka' / '    Hesapları dahil)'."""
        xa, xb = label_x0(a), label_x0(b)
        return inline_code(a) and not inline_code(b) and xa is not None and xb is not None and xb > xa + 0.5 * h

    def list_item(a, b):
        """Sayısız listede iki satıra yayılmış ad: 'Kemer Medical Center Özel Sağlık' / '  Hizmetleri ... | Türkiye'."""
        xa, xb = label_x0(a), label_x0(b)
        return text_table and xa is not None and xb is not None and xb > xa + 0.2 * h

    def heading(a, b):
        """'Borçlanma senetleri:' / 'Devlet tahvilleri': iki noktayla biten ad ara başlıktır. Cümle düzeninde yazılmış
        ('Yatırım faaliyetlerinden gelirler') ve bitmiş bir etiketin altında büyük harfle başlayan satır da onun
        devamı değildir; 'Gerçeğe Uygun Değer Farkı' gibi her kelimesi büyük yazılan etiketler bunun dışındadır."""
        ta, tb = label_text(a), label_text(b)
        if not tb or not tb[0].isupper() or not label_only(a):
            return False
        rest = [w for w in ta.split()[1:] if w[0].isalpha()]
        return ta.endswith(":") or (len(rest) >= 2 and all(w[0].islower() for w in rest) and not ends_open(a))

    # 1) üstteki parça alttaki satıra: değerler etiketin son satırında
    out: Grid = []
    for row in grid:
        if out and adjacent(out[-1], row) and not heading(out[-1], row) and not (code(out[-1]) and code(row)) and not (
                inline_code(out[-1]) and inline_code(row)) and not weight_break(out[-1], row) and (
                (label_only(out[-1]) and (starts_lower(row) or not is_period_label(label_text(out[-1]))) and (label_only(row) or texts(row, range(first_val, len(row)))) and (
                    full(out[-1]) or ends_open(out[-1]) or starts_lower(row) or not label_text(row)
                    or (texts(row, range(first_val, len(row))) and indented_pair(out[-1], row))
                    or hanging(out[-1], row) or list_item(out[-1], row)
                    or (texts(row, range(first_val, len(row))) and caps_pair(out[-1], row))))
                or complementary(out[-1], row)):
            row = _merge_rows(out.pop(), row)
        out.append(row)
    # 2) alttaki devam parçası üstteki satıra: küçük harfle başlayan / bağlaçla açık kalan etiket
    res: Grid = []
    for row in out:
        if (res and label_only(row) and not code(row) and not inline_code(row) and adjacent(res[-1], row)
                and label_text(res[-1]) and not weight_break(res[-1], row)
                and (starts_lower(row) or ends_open(res[-1]))):
            prev = res[-1]
            j = max(j for j in lab if row[j].text.strip())
            prev[j] = _merge_cells(prev[j], row[j]) if prev[j].text.strip() else row[j]
            for k in lab:
                if k != j and row[k].text.strip():
                    prev[k] = _merge_cells(prev[k], row[k])
            continue
        res.append(row)
    return res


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
    partial_h = masks.horizontal if masks.thin_horizontal is None else masks.thin_horizontal

    # Satır ayraçları
    bands_h = max(0, len(ys) - 1)
    use_rule_rows = bands_h >= max(2, 0.5 * max(1, len(lines)))
    if not use_rule_rows and bands_h >= 2 and sum(0.02 * w < x < 0.98 * w for x in xs) >= 2:
        ys2 = _add_partial_rules(ys, partial_h.T, _with_edges(xs, w), hmed)
        if _rows_fully_ruled(lines, _with_edges(ys2, h), _with_edges(xs, w)):
            use_rule_rows, ys = True, ys2
    if use_rule_rows and any(0.02 * w < x < 0.98 * w for x in xs):
        # tabloyu boydan boya geçmeyen çizgiler: '2022' altında 'Kadın | Erkek', 'GÖREV SÜRESİ' altında
        # 'BAŞLANGIÇ | BİTİŞ'. Çizginin olmadığı yerde hücreler aşağıda yeniden birleştirilir.
        xs = _add_partial_rules(xs, masks.vertical, _with_edges(ys, h), hmed)
        ys = _add_partial_rules(ys, partial_h.T, _with_edges(xs, w), hmed)
        xs = _add_partial_rules(xs, masks.vertical, _with_edges(ys, h), hmed)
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

    soft: set[int] = set()  # çizgisi olmayan, değer çiftlerinden bulunan ayraçlar
    if use_rule_cols:
        extra = _paired_value_seps(lines, col_bounds)
        col_bounds = sorted(col_bounds + extra)
        soft = {col_bounds.index(x) for x in extra}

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
                if c in soft:
                    here = [wd for wd in words if ya <= wd.cy < yb and col_bounds[c - 1] <= wd.cx < col_bounds[c + 1]]
                    if any(wd.x0 < x - 2 and wd.x1 > x + 2 for wd in here) or len({wd.cx < x for wd in here}) < 2:
                        dsu.union(r * nc + c - 1, r * nc + c)  # iki alt sütunu kapsayan başlık ya da boş hücre
                    continue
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
                r_, c_ = m // nc, m % nc
                cells[m] = Cell(r_, c_, "", bbox=(int(col_bounds[c_]), int(row_bounds[r_]),
                                                 int(col_bounds[c_ + 1]), int(row_bounds[r_ + 1])))
                owner[m] = m
            continue
        cells[root] = Cell(r0, c0, "", row_span=max(rs) - r0 + 1, col_span=max(cs) - c0 + 1)
        cells[root].bbox = (int(col_bounds[c0]), int(row_bounds[r0]),
                            int(col_bounds[max(cs) + 1]), int(row_bounds[max(rs) + 1]))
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
        cells[key].min_conf = float(min(x.conf for x in ws))
        cells[key].flags += [x.fix for x in ws if x.fix]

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
            if txt and conf > c.conf and txt != c.text:
                c.flags.append(f"hücre tekrar okundu: {c.text!r}→{txt!r}")
                c.text, c.conf, c.min_conf = txt, conf, conf

    result = sorted(cells.values(), key=lambda c: (c.row, c.col))
    if use_rule_rows and use_rule_cols:
        cells_, nr, nc = _cells_postprocess(result, nr, nc, merge_header, merge_wrapped, keep_spans=True)
        return collapse_spans(cells_, nr, nc) if merge_header else (cells_, nr, nc)
    if not use_rule_rows and merge_header:  # satırlar metin satırlarıyla bire bir: başlık çizgisiz tablodaki gibi çözülür
        k = header_end(lines, hmed)
        cols = analyse_columns(lines[k:], [float(x) for x in col_bounds[1:-1]]) if k else None
        if cols is not None:
            grid: Grid = [[Cell(r, c, "") for c in range(nc)] for r in range(nr)]
            for c in result:
                grid[c.row][c.col] = c
            out = _attach_header(lines[:k], grid[k:], cols, hmed, merge_header, merge_wrapped, masks)
            if out is not None:
                return _flatten(out)
    return _cells_postprocess(result, nr, nc, merge_header, merge_wrapped, keep_spans=False)


def _rows_fully_ruled(lines: list[Line], rows: list[float], cols: list[float]) -> bool:
    """Her veri satırı yatay çizgiyle ayrılmış mı? Hücreler çok satırlı metin içerebilir; ama iki çizgi arasında aynı
    sütunda birden çok değer varsa çizgiler yalnız başlık/toplam ayracıdır, satırlar metinden bulunmalıdır."""
    bad = used = 0
    for ya, yb in zip(rows, rows[1:]):
        inside = [ln for ln in lines if ya <= ln.cy < yb]
        if not inside:
            continue
        used += 1
        for xa, xb in zip(cols[1:], cols[2:]):
            if sum(any(xa <= w.cx < xb and is_value(w.text) for w in ln.words) for ln in inside) >= 2:
                bad += 1
                break
    return used >= 3 and bad <= 0.1 * used


def _add_partial_rules(pos: list[int], mask: np.ndarray, bands: list[float], hmed: float) -> list[int]:
    """Tablo boyunca sürmeyen ama en az iki satır bandını tümüyle geçen dikey çizgileri ayraçlara ekler (yatay
    çizgiler için maske devrik verilir, bantlar sütunlardır)."""
    hits: dict[int, int] = {}
    for a, b in zip(bands, bands[1:]):
        band = mask[int(a) + 3:max(int(a) + 4, int(b) - 3)]
        if b - a < hmed or not band.size:
            continue
        on = np.where((band > 0).mean(axis=0) >= 0.8)[0]
        for g in np.split(on, np.where(np.diff(on) > 3)[0] + 1) if len(on) else []:
            x = int(g.mean())
            key = next((k for k in hits if abs(k - x) <= 6), x)
            hits[key] = hits.get(key, 0) + 1
    return sorted(pos + [x for x, n in hits.items() if n >= 2 and all(abs(x - o) > 0.8 * hmed for o in pos)])


def _paired_value_seps(lines: list[Line], bounds: list[float]) -> list[float]:
    """Tek çizgili sütunda yan yana iki değer sütunu ('Kadın Erkek' / '6.767 13.209') varsa aradaki ayraç."""
    out = []
    for a, b in zip(bounds[1:], bounds[2:]):  # ilk sütun etikettir
        rows = [[w for w in ln.words if a <= w.cx < b] for ln in lines]
        vals = [r for r in rows if r and all(is_value(w.text) for w in r)]
        pairs = [r for r in vals if len(r) == 2 and r[1].x0 - r[0].x1 >= 0.5 * r[0].h]
        if len(pairs) < 2 or len(pairs) < 0.6 * len(vals):
            continue
        x0, x1 = max(r[0].x1 for r in pairs), min(r[1].x0 for r in pairs)
        if x1 > x0:
            out.append((x0 + x1) / 2)
    return out


def _cells_postprocess(cells, nr, nc, merge_header, merge_wrapped, keep_spans):
    if keep_spans and any(c.row_span > 1 or c.col_span > 1 for c in cells):
        # Birleşik hücre varsa satır birleştirme yapmadan, yalnız boş satır/sütunları at
        return _drop_empty_cells(cells, nr, nc)
    grid: Grid = [[Cell(r, c, "") for c in range(nc)] for r in range(nr)]
    for c in cells:
        grid[c.row][c.col] = c
    grid = _drop_empty(grid) if keep_spans else _postprocess(grid, merge_header, merge_wrapped)
    return _flatten(grid)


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
        c.row, c.col, c.row_span, c.col_span = rr[0], cc[0], len(rr), len(cc)
        out.append(c)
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
