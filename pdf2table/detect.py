"""Sayfa üzerinde tablo bölgelerinin (koordinatlarının) tespiti.

İki yöntem birlikte kullanılır:
  1) Çizgili tablolar: morfolojik işlemlerle yatay/dikey çizgilerden ızgara bulunur.
  2) Çizgisiz tablolar (finansal tablolar gibi): OCR kelime kutularının hizalanmasından,
     çok sütunlu ve sayısal içerikli ardışık satır blokları bulunur.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from .header import is_period_label, is_value
from .imaging import LineMasks
from .layout import group_lines, median_height, seg_text, segments
from .models import BBox, Word
from .numbers import looks_numeric


_ENUM_RE = re.compile(r"^(?:[a-zçğıöşü]|\d{1,2}|[IVX]{1,4})[.)]$")


# '(1) Koç Finansman paylarının ...'; OCR işareti '(M', '2)' gibi okuyabilir, o yüzden devamında uzun bir cümle aranır
_NOTE_LINE_RE = re.compile(r"^(?:\((?:\d{1,2}|\*+)\)\s+\S+\s+\S+|(?:\(\S{1,2}|\S{1,2}\))(?:\s+\S+){6,})")


@dataclass
class Detection:
    bbox: BBox
    kind: str  # "bordered" | "borderless"
    score: float = 1.0


def _count_long_lines(mask: np.ndarray, axis: int, min_frac: float) -> list[int]:
    """Maskede, ilgili eksende uzunluğunun en az min_frac'ı kadar süren çizgilerin konumları."""
    if mask.size == 0:
        return []
    prof = (mask > 0).sum(axis=axis)
    length = mask.shape[axis]
    idx = np.where(prof >= min_frac * length)[0]
    return _cluster_positions(idx)


def _cluster_positions(idx: np.ndarray, tol: int = 4) -> list[int]:
    if len(idx) == 0:
        return []
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= tol:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return [int(np.mean(g)) for g in groups]


def detect_bordered(masks: LineMasks, page_shape: tuple[int, int]) -> list[Detection]:
    H, W = page_shape[:2]
    grid = cv2.bitwise_or(masks.horizontal, masks.vertical)
    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets: list[Detection] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 0.12 * W or h < 0.015 * H:
            continue
        hs = _count_long_lines(masks.horizontal[y:y + h, x:x + w], axis=1, min_frac=0.5)
        vs = _count_long_lines(masks.vertical[y:y + h, x:x + w], axis=0, min_frac=0.5)
        if len(hs) >= 2 and len(vs) >= 2:
            dets.append(Detection((x, y, x + w, y + h), "bordered", 1.0))
    return dets


def _inside(w: Word, boxes: list[BBox], pad: int = 5) -> bool:
    return any(b[0] - pad <= w.cx <= b[2] + pad and b[1] - pad <= w.cy <= b[3] + pad for b in boxes)


def _region_mid(items) -> float:
    """Bölgenin sol kenarından itibaren genişliğin %40'ı: bunun sağında başlayan satır değer sütunlarındadır."""
    x0 = min(it[0].x0 for it in items)
    x1 = max(it[0].x1 for it in items)
    return x0 + 0.4 * (x1 - x0)


def detect_borderless(words: list[Word], page_shape: tuple[int, int], exclude: list[BBox],
                      min_rows: int = 3, gap_factor: float = 1.2, row_gap_factor: float = 3.2) -> list[Detection]:
    """Kelime hizalamasına dayalı çizgisiz tablo tespiti."""
    H, W = page_shape[:2]
    words = [w for w in words if not _inside(w, exclude)]
    if not words:
        return []
    hmed = median_height(words)
    lines = group_lines(words)
    foot = lines[-1]
    if len(lines) > 1 and re.fullmatch(r"[-–]?\s*\d{1,3}\s*[-–]?", foot.text.strip()) and foot.y0 > 0.9 * H \
            and abs((foot.x0 + foot.x1) / 2 - W / 2) <= 0.06 * W:
        lines = lines[:-1]  # sayfanın dibinde ortalanmış sayfa numarası, tabloya bitişik dursa da satır değildir

    info = []  # (line, n_segments, n_numeric, numeric_x0, has_value)
    for ln in lines:
        segs = segments(ln, gap_factor * hmed)
        num = [s for s in segs[1:] if looks_numeric(seg_text(s))]
        # sayısal sütunların başladığı yer: yalnız sayısal segmentlerden (kod sütunlu tablolarda ikinci segment
        # etikettir: '1.2 || Varlıklar || 13.735.481'; onu almak tabloyu sonraki tek parçalı satırda böler)
        num_x0 = min((s[0].x0 for s in num), default=None)
        info.append((ln, len(segs), len(num), num_x0, any(is_value(seg_text(s)) for s in segs[1:])))

    regions: list[list[tuple]] = []
    cur: list[tuple] = []
    pending: list[tuple] = []

    def close():
        nonlocal cur, pending
        if cur:
            regions.append(cur)
        cur, pending = [], []

    for i, item in enumerate(info):
        ln, nseg, nnum = item[:3]
        last_y1 = (pending[-1][0].y1 if pending else cur[-1][0].y1) if cur else None
        if last_y1 is not None and ln.y0 - last_y1 > row_gap_factor * hmed:
            close()
        if cur and not _only_dates(cur, gap_factor * hmed) and nnum == 0 and _ENUM_RE.match(ln.words[0].text.split()[0]) and \
                ln.x0 < float(np.median([it[0].x0 for it in cur])) - hmed:
            # tablonun solundan başlayan numaralı bölüm başlığı ('5. Yurtiçi ve yurtdışı kredilerin dağılımı'):
            # tablo burada biter; 'II. İTFA EDİLMİŞ ...' gibi kod satırları tabloyla aynı hizada olduğu için etkilenmez
            close()
            continue
        if (cur and nseg >= 2 and nnum == 0 and ln.y0 - cur[-1][0].y1 >= 2.0 * hmed
              and sum(1 for it in cur if it[2] >= 1) >= 2):
            # boşluktan (ya da araya giren dipnottan) sonra gelen yeni başlık satırı: yeni tablo ('Önceki Dönem')
            close()
        if nseg == 1 and cur and cur[-1][1] >= 2 and _tight_row(ln, cur[-1][0], hmed):
            item, nseg = (ln, 2, 0, None, False), 2
        if nseg >= 2:
            cur.extend(pending)
            pending = []
            cur.append(item)
            continue
        if not cur:
            continue
        # Tek segmentli satır: tablo içinde bir alt başlık/etiket olabilir (sayısal sütunlara taşmıyorsa)
        col_x0 = min((it[3] for it in cur if it[3] is not None), default=0.6 * W)
        if (ln.x1 < col_x0 - 0.5 * hmed or _wraps_into(ln, cur, info[i + 1:i + 2], hmed)) and len(pending) < 3:
            pending.append(item)
        elif ln.x0 >= col_x0 - 2 * hmed or ln.x0 >= _region_mid(cur) or (
                not any(it[2] for it in cur) and ln.x0 > 0.35 * W):  # başlık bölümünde sağdaki tek parça satır
            # Yalnız sayısal sütunlar bölgesinde kalan satır (ör. birleşik başlık, tek değer)
            cur.extend(pending)
            pending = []
            cur.append(item)
        else:
            close()
    close()

    dets = []
    for reg in [part for reg in regions for part in _split_text_region(reg, hmed)]:
        reg = _trim_titles(reg, hmed)
        if not reg:
            continue
        n_tab = sum(1 for it in reg if it[1] >= 2)
        n_num = sum(1 for it in reg if it[2] >= 1)
        if n_tab < min_rows or (n_num < 2 and not _is_text_table(reg, gap_factor * hmed)):
            continue
        x0 = min(it[0].x0 for it in reg)
        y0 = min(it[0].y0 for it in reg)
        x1 = max(it[0].x1 for it in reg)
        y1 = max(it[0].y1 for it in reg)
        pad = int(0.6 * hmed)
        box = (max(0, int(x0) - pad), max(0, int(y0) - pad), min(W, int(x1) + pad), min(H, int(y1) + pad))
        dets.append(Detection(box, "borderless", n_num / len(reg)))
    return dets


def _tight_row(ln, prev, hmed: float) -> bool:
    """Etiketi (ya da nokta dizisi) tutarına çok yaklaştığı için tek parça görünen satır: son kelime sayı/sayfa
    aralığıdır, üstteki satırla aynı sağ kenarda biter ve önünde kelime aralığından geniş bir boşluk vardır."""
    if len(ln.words) < 2:
        return False
    a, b = ln.words[-2], ln.words[-1]
    return (re.fullmatch(r"\(?\d[\d.,]*(?:\s?[-–]\s?\d+)?\)?", b.text.strip()) is not None and b.x0 - a.x1 >= 0.6 * hmed
            and abs(b.x1 - prev.x1) <= 0.3 * hmed and abs(ln.x0 - prev.x0) <= 0.5 * hmed)


def _only_dates(cur: list[tuple], gap: float) -> bool:
    """Bölgede şimdiye kadar yalnız tarih başlığı mı var ('1 Ocak - | 1 Ocak -' / '30 Eylül 2026 | ...')?"""
    return all(is_period_label(seg_text(s).rstrip(" -–—")) for it in cur for s in segments(it[0], gap))


def _wraps_into(ln, cur: list[tuple], following: list[tuple], hmed: float) -> bool:
    """Tutar sütununun hizasına kadar uzayıp alt satıra kayan etiket mi ('... net yatırım riskinden' /
    'korunma ile ilgili diğer kapsamlı gelir/(gider)  (176)  (200)')? Tablo burada bitmez."""
    if not following:
        return False
    nxt = following[0]
    if not any(it[2] for it in cur):  # sayısız liste: 'OneIngage ... Solutions FZ LLC' / '  ("OneIngage ...")  BAE  ...'
        n = max(it[1] for it in cur)
        return (n >= 3 and nxt[1] >= n and nxt[0].y0 - ln.y1 <= 1.0 * hmed and len(cur) >= 3
                and abs(ln.x0 - float(np.median([it[0].x0 for it in cur]))) <= 0.5 * hmed)
    most = max(it[2] for it in cur)
    left = float(np.median([it[0].x0 for it in cur if it[4]] or [np.inf]))
    return (nxt[4] and nxt[2] >= max(2, 0.6 * most) and nxt[0].y0 - ln.y1 <= 1.0 * hmed
            and abs(ln.x0 - left) <= 2.5 * hmed and ln.x1 <= _region_mid(cur) + 0.1 * (cur[0][0].x1 - left))


def _has_amounts(reg: list[tuple], gap: float) -> bool:
    return any(is_value(t) and any(ch.isdigit() for ch in t) for it in reg for t in map(seg_text, segments(it[0], gap)[1:]))


def _split_text_region(reg: list[tuple], hmed: float) -> list[list[tuple]]:
    """Sayısız listelerde ('Bağlı Ortaklıklar | Ülke | Faaliyet konusu') altta kendi başlığıyla başlayan ikinci
    listeyi ayırır: başlık satırının üstünde ve altında satır aralığından büyük boşluk vardır."""
    if len(reg) < 6 or _has_amounts(reg, 1.2 * hmed):
        return [reg]
    gaps = [b[0].y0 - a[0].y1 for a, b in zip(reg, reg[1:])]
    wide = max(0.6 * hmed, float(np.median(gaps)) + 0.5 * hmed)
    out, start = [], 0
    for i in range(3, len(reg) - 2):
        if reg[i][1] >= 3 and gaps[i - 1] >= wide and gaps[i] >= wide and i - start >= 3:
            out.append(reg[start:i])
            start = i
    return out + [reg[start:]]


def _is_text_table(reg: list[tuple], gap: float) -> bool:
    """Sayı içermeyen ama sütunları belirgin liste: satırların çoğu en az üç parçalı, parçalar aynı sol ya da sağ
    kenarda hizalı ve kısa. Çok sütunlu düz yazıda parçalar uzundur."""
    rows = [segments(it[0], gap) for it in reg]
    n = max(set(map(len, rows)), key=[len(r) for r in rows].count)
    same = [r for r in rows if len(r) == n]
    if n < 3 or len(rows) < 3 or len(same) < 0.7 * len(rows):
        return False
    starts = [seg_text(s)[:1] for r in rows for s in r]
    if sum(ch.islower() for ch in starts) > 0.1 * len(starts):  # cümle ortasından başlayan satırlar: düz yazı
        return False
    for j in range(1, n):
        x0, x1 = np.array([r[j][0].x0 for r in same]), np.array([r[j][-1].x1 for r in same])
        aligned = max(np.mean(np.abs(x - np.median(x)) <= 0.6 * gap) for x in (x0, x1))
        words = np.median([len(seg_text(r[j]).split()) for r in same])
        if aligned < 0.8 or words > 3:
            return False
    return True


def _trim_titles(reg: list[tuple], hmed: float, gap: float = 1.5) -> list[tuple]:
    """Bölgenin başındaki başlık ('b. Parasal finansal araçlara ...') ve sonundaki dipnot/sayfa numarası gibi,
    tablodan belirgin bir boşlukla ayrılmış, sayı içermeyen tek/iki parçalı satırları atar."""
    reg = list(reg)
    def dates(it: tuple) -> bool:  # '30 Eylül 2026 | 31 Aralık 2025': boşlukla ayrılmış olsa da sütun başlığıdır
        return it[1] >= 2 and _only_dates([it], 1.2 * hmed)

    while len(reg) > 1 and reg[0][1] <= 2 and reg[0][2] == 0 and not dates(reg[0]) \
            and reg[1][0].y0 - reg[0][0].y1 >= gap * hmed:
        reg.pop(0)
    # iki yana yaslı dipnotta geniş kelime araları sütun gibi görünür: '(1) Koç Finansman paylarının ... devri'
    last = max((i for i, it in enumerate(reg) if it[4]), default=len(reg) - 1)
    note = next((i for i in range(last + 1, len(reg)) if _NOTE_LINE_RE.match(reg[i][0].text)), None)
    if note is not None:
        reg = reg[:note]
    while len(reg) > 1 and reg[-1][1] <= 2 and reg[-1][2] == 0 and not _lone_total(reg, hmed) and reg[-1][0].y0 - reg[-2][0].y1 >= gap * hmed:
        reg.pop()
    return reg


def _lone_total(reg: list[tuple], hmed: float) -> bool:
    """Son satır, etiketsiz tek bir toplam mı ('26,89' altında boşlukla '100,00')? Üstteki tutarların sağ kenarıyla
    hizalıdır; ortada duran sayfa numarası değildir."""
    ln = reg[-1][0]
    if not looks_numeric(ln.text) or not re.search(r"\d[.,]\d|\(\d", ln.text) or ln.y0 - reg[-2][0].y1 > 3 * hmed:
        return False
    right = [s[-1].x1 for it in reg[:-1] for s in segments(it[0], 1.2 * hmed)[1:] if looks_numeric(seg_text(s))]
    return sum(abs(x - ln.x1) <= 0.5 * hmed for x in right) >= 2


def _iou_min(a: BBox, b: BBox) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    amin = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / amin if amin > 0 else 0.0


def detect_tables(words: list[Word], masks: LineMasks, page_shape: tuple[int, int],
                  min_rows: int = 3) -> list[Detection]:
    bordered = detect_bordered(masks, page_shape)
    borderless = detect_borderless(words, page_shape, [d.bbox for d in bordered], min_rows=min_rows)

    def area(b: BBox) -> float:
        return max(1, b[2] - b[0]) * max(1, b[3] - b[1])

    # Büyük bir çizgisiz tablonun içindeki küçük çerçeveli kutu (ör. NSFR şablonundaki kutulu hücreler)
    # ayrı tablo değildir: kapsayan tablo korunur, kutu atılır.
    inner = {i for i, b in enumerate(bordered)
             if any(_iou_min(b.bbox, d.bbox) >= 0.9 and area(d.bbox) >= 3 * area(b.bbox) for d in borderless)}
    bordered = [b for i, b in enumerate(bordered) if i not in inner]
    # Çizgilerle çerçevelenmiş, sayı içermeyen başlık bloğu hemen altındaki çizgisiz tablonun başlığıdır
    # (ör. özkaynak değişim tablosunun çok satırlı sütun başlıkları): ikisi tek tablo olur.
    hmed = median_height(words) if words else 20.0
    keep = []
    for b in bordered:
        nums = sum(1 for w in words if _inside(w, [b.bbox]) and looks_numeric(w.text) and
                   any(ch.isdigit() for ch in w.text) and not re.fullmatch(r"\d{4}", w.text.strip()))  # yıl başlıkları sayılmaz
        below = [d for d in borderless if 0 <= d.bbox[1] - b.bbox[3] <= 4 * hmed
                 and min(b.bbox[2], d.bbox[2]) - max(b.bbox[0], d.bbox[0]) >= 0.7 * (b.bbox[2] - b.bbox[0])]
        if nums == 0 and below:
            d = below[0]
            d.bbox = (min(b.bbox[0], d.bbox[0]), b.bbox[1], max(b.bbox[2], d.bbox[2]), d.bbox[3])
        else:
            keep.append(b)
    bordered = keep
    out = list(bordered)
    for d in borderless:
        if all(_iou_min(d.bbox, b.bbox) < 0.3 for b in bordered):
            out.append(d)
    out.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
    return out
