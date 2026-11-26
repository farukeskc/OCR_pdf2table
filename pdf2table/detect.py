"""Sayfa üzerinde tablo bölgelerinin (koordinatlarının) tespiti.

İki yöntem birlikte kullanılır:
  1) Çizgili tablolar: morfolojik işlemlerle yatay/dikey çizgilerden ızgara bulunur.
  2) Çizgisiz tablolar (finansal tablolar gibi): OCR kelime kutularının hizalanmasından,
     çok sütunlu ve sayısal içerikli ardışık satır blokları bulunur.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import LineMasks
from .layout import group_lines, median_height, seg_text, segments
from .models import BBox, Word
from .numbers import looks_numeric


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

    info = []  # (line, n_segments, n_numeric, numeric_x0)
    for ln in lines:
        segs = segments(ln, gap_factor * hmed)
        num = [s for s in segs[1:] if looks_numeric(seg_text(s))]
        num_x0 = min((s[0].x0 for s in segs[1:]), default=None)
        info.append((ln, len(segs), len(num), num_x0))

    regions: list[list[tuple]] = []
    cur: list[tuple] = []
    pending: list[tuple] = []

    def close():
        nonlocal cur, pending
        if cur:
            regions.append(cur)
        cur, pending = [], []

    for item in info:
        ln, nseg, nnum, nx0 = item
        last_y1 = (pending[-1][0].y1 if pending else cur[-1][0].y1) if cur else None
        if last_y1 is not None and ln.y0 - last_y1 > row_gap_factor * hmed:
            close()
        if nseg >= 2:
            cur.extend(pending)
            pending = []
            cur.append(item)
            continue
        if not cur:
            continue
        # Tek segmentli satır: tablo içinde bir alt başlık/etiket olabilir (sayısal sütunlara taşmıyorsa)
        col_x0 = min((it[3] for it in cur if it[3] is not None), default=0.6 * W)
        if ln.x1 < col_x0 - 0.5 * hmed and len(pending) < 3:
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
    for reg in regions:
        n_tab = sum(1 for it in reg if it[1] >= 2)
        n_num = sum(1 for it in reg if it[2] >= 1)
        if n_tab < min_rows or n_num < 2:
            continue
        x0 = min(it[0].x0 for it in reg)
        y0 = min(it[0].y0 for it in reg)
        x1 = max(it[0].x1 for it in reg)
        y1 = max(it[0].y1 for it in reg)
        pad = int(0.6 * hmed)
        box = (max(0, int(x0) - pad), max(0, int(y0) - pad), min(W, int(x1) + pad), min(H, int(y1) + pad))
        dets.append(Detection(box, "borderless", n_num / len(reg)))
    return dets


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
    out = list(bordered)
    for d in borderless:
        if all(_iou_min(d.bbox, b.bbox) < 0.3 for b in bordered):
            out.append(d)
    out.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
    return out
