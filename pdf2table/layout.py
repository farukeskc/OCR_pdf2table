"""Kelimelerden satır ve segment (aynı satırdaki yakın kelime grupları) oluşturma."""
from __future__ import annotations

import numpy as np

from .models import Line, Word


def median_height(words: list[Word], default: float = 20.0) -> float:
    hs = [w.h for w in words if w.h > 2]
    return float(np.median(hs)) if hs else default


def clean_words(words: list[Word]) -> list[Word]:
    """Tarama gürültüsünden kaynaklanan anlamsız tek karakterleri ayıklar."""
    out = []
    hmed = median_height(words)
    for w in words:
        t = w.text.strip()
        if w.h > 2.5 * hmed and len(t) <= 4:
            continue  # dikey çizgi kalıntısı / leke
        if not t:
            continue
        if w.h < 0.35 * hmed and w.conf < 60 and any(ch.isalnum() for ch in t):
            continue  # kırpma sınırında kalan harf kırıntısı ya da çizgi artığı: harf ve rakam bu kadar basık olamaz
        if len(t) == 1 and not t.isalnum() and t not in "-–—%":
            continue  # tek başına '.', '«', '*' gibi işaretler: tarama gürültüsü
        if w.conf < 20 and not any(ch.isalnum() for ch in t):
            continue
        out.append(w)
    return out


def group_lines(words: list[Word], overlap: float = 0.5) -> list[Line]:
    """Dikeyde örtüşen kelimeleri satırlara toplar (yukarıdan aşağıya sıralı)."""
    lines: list[list[Word]] = []
    spans: list[tuple[float, float]] = []
    for w in sorted(words, key=lambda w: (w.cy, w.x0)):
        best, best_ov = -1, 0.0
        for i, (a, b) in enumerate(spans[-6:], start=max(0, len(spans) - 6)):
            ov = min(b, w.y1) - max(a, w.y0)
            denom = max(1.0, min(b - a, w.h))
            r = ov / denom
            if r > best_ov:
                best, best_ov = i, r
        if best >= 0 and best_ov >= overlap:
            lines[best].append(w)
            a, b = spans[best]
            # Satırın dikey aralığını medyan civarında tut (uzun harfler kaydırmasın)
            ys0 = sorted(x.y0 for x in lines[best])
            ys1 = sorted(x.y1 for x in lines[best])
            spans[best] = (ys0[len(ys0) // 2], ys1[len(ys1) // 2])
        else:
            lines.append([w])
            spans.append((w.y0, w.y1))
    out = [Line(sorted(ws, key=lambda w: w.x0)) for ws in lines]
    out.sort(key=lambda l: l.cy)
    return out


def segments(line: Line, gap: float) -> list[list[Word]]:
    """Satırdaki kelimeleri, aralarındaki boşluk `gap`'ten büyükse ayırır."""
    segs: list[list[Word]] = []
    for w in line.words:
        if segs and w.x0 - segs[-1][-1].x1 <= gap:
            segs[-1].append(w)
        else:
            segs.append([w])
    return segs


def seg_text(seg: list[Word]) -> str:
    return " ".join(w.text for w in seg)


def seg_box(seg: list[Word]) -> tuple[float, float, float, float]:
    return (min(w.x0 for w in seg), min(w.y0 for w in seg), max(w.x1 for w in seg), max(w.y1 for w in seg))
