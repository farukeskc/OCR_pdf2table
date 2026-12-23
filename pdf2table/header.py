"""Sütun başlıklarının çözümlenmesi.

Denetim raporlarında başlıklar çoğu zaman birkaç satıra yayılır ve iç içedir:

        Sınırlı Denetimden Geçmiş      Bağımsız Denetimden Geçmiş
              CARİ DÖNEM                     ÖNCEKİ DÖNEM
          TP      YP    Toplam           TP      YP    Toplam

Burada her sütun için tek ve tam bir başlık üretilir ('Sınırlı Denetimden Geçmiş CARİ DÖNEM TP'): alt alta
satırlar birleştirilir, birden çok sütunu kapsayan üst başlık altındaki her sütuna tekrar yazılır.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .layout import seg_text, segments
from .models import Cell, Line, Word
from .numbers import is_dash, looks_numeric

# --------------------------------------------------------------------------- metin türleri
_MONTHS = "ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık"
_DATE_PARTS = re.compile(
    rf"\d{{1,2}}[./]\d{{1,2}}[./]?\s*[-–—]\s*\d{{1,2}}[./]\d{{1,2}}[./](?:19|20)\d\d"  # 01/01-31/03/2026
    rf"|\d{{1,2}}[./]\d{{1,2}}[./](?:19|20)\d\d"  # 31.12.2025
    rf"|\d{{1,2}}\s*(?:{_MONTHS})(?:\s*(?:19|20)\d\d)?"  # 31 Aralık 2025, 1 Ocak
    rf"|\b(?:19|20)\d\d\b")
_DATE_END = re.compile(rf"(?:{_MONTHS}|(?:19|20)\d\d)$")
_PERIOD = re.compile(r"\b(?:cari|önceki|geçmiş)\s+(?:dönem|yıl)")
_AUDIT = re.compile(r"denetimden\s+(?:geçmiş|geçmemiş)")
_NOTE_HEAD = re.compile(r"(?:dip\s*)?not(?:u|lar|ları)?(?:\s*(?:no|ref\w*|numara\w*))?[.:]?|notes?")
_DURATION = re.compile(r"\b(?:gün|hafta|ay|aya|yıl|yıla|yıldan|aydan)\b")  # '3-12 Ay' vade başlığıdır, tutar değil
_NOTE_VALUE = re.compile(r"\(?(?:\d{1,2}|[IVX]{1,4})(?:[.,\-/ ]+(?:\d{1,2}|[IVX]{1,4}|[a-zçğıöşü]))*\)?")


def tr_lower(t: str) -> str:
    return t.replace("İ", "i").replace("I", "ı").lower()


def is_date_like(text: str) -> bool:
    """Yıl, tarih ya da tarih aralığı: '2025', '(31/03/2026)', '1 Ocak - 31 Aralık 2025'."""
    t = tr_lower(text).strip()
    rest, n = _DATE_PARTS.subn("", t)
    return n > 0 and not re.sub(r"[\s()\-–—.:*]", "", rest)


def is_period_label(text: str) -> bool:
    """Dönem adı ('Cari Dönem', 'ÖNCEKİ DÖNEM (31/12/2025)') ya da yalnız tarih."""
    return bool(_PERIOD.match(tr_lower(text).strip())) or is_date_like(text)


def is_note_header(text: str) -> bool:
    return bool(_NOTE_HEAD.fullmatch(tr_lower(text).strip()))


def is_value(text: str) -> bool:
    """Veri hücresi: tutar/oran ya da sıfır anlamındaki tire. Yıl ve tarihler başlıktır, veri sayılmaz."""
    t = text.strip()
    if is_dash(t):
        return True
    return looks_numeric(t) and any(ch.isdigit() for ch in t) and not is_date_like(t) \
        and not _DURATION.search(tr_lower(t))


# --------------------------------------------------------------------------- sütunlar
@dataclass
class Columns:
    """Gövde satırlarından çıkarılan sütun düzeni."""

    seps: list[float]
    ext: list[tuple[float, float]]  # sütundaki içeriğin x aralığı
    values: list[int]  # sayısal sütunlar
    notes: int | None = None

    @property
    def first(self) -> int:
        """Etiket bölgesinin sağındaki ilk sütun (dipnot ya da değer)."""
        return min(self.values + ([self.notes] if self.notes is not None else []))


def _bounds(seps: list[float]) -> list[float]:
    return [-1e9] + list(seps) + [1e9]


def assign_col(w: Word, seps: list[float]) -> int:
    """Kelimeyi en çok örtüştüğü sütuna atar."""
    b = _bounds(seps)
    return max(range(len(b) - 1), key=lambda k: min(w.x1, b[k + 1]) - max(w.x0, b[k]))


def assign_line(ln: Line, seps: list[float], hmed: float, values: list[int]) -> list[list[Word]]:
    """Gövde satırının kelimelerini sütunlara dağıtır.

    Uzun bir etiketin son kelimesi dipnot/tutar sütununun x aralığına taşabilir ('... Ödemelerinden Nakit |
    Çıkışları'). Önceki kelimeye kelime aralığıyla bitişik, sayı olmayan böyle bir kelime etiketin devamıdır.
    """
    row: list[list[Word]] = [[] for _ in range(len(seps) + 1)]
    prev, prev_col = None, 0
    for w in ln.words:
        k = assign_col(w, seps)
        if (prev is not None and k > prev_col and k in values and w.x0 - prev.x1 <= 0.7 * hmed
                and ((not looks_numeric(w.text) and not looks_numeric(prev.text))
                     or (w.text.strip().endswith(")") and "(" not in w.text and prev.text.strip().startswith("(")))):
            k = prev_col
        row[k].append(w)
        prev, prev_col = w, k
    return row


def analyse_columns(body: list[Line], seps: list[float]) -> Columns | None:
    n = len(seps) + 1
    cols: list[list[Word]] = [[] for _ in range(n)]
    for ln in body:
        for w in ln.words:
            cols[assign_col(w, seps)].append(w)
    values, ext = [], []
    for j, ws in enumerate(cols):
        nums = [w for w in ws if is_value(w.text)]
        if j and nums and len(nums) >= 0.6 * len(ws):
            values.append(j)
            ws = nums
        if ws:
            ext.append((float(np.percentile([w.x0 for w in ws], 5)), float(np.percentile([w.x1 for w in ws], 95))))
        else:
            b = _bounds(seps)
            mid = (max(b[j], 0.0) + (b[j + 1] if b[j + 1] < 1e9 else b[j])) / 2
            ext.append((mid, mid))
    return Columns(list(seps), ext, values) if values else None


def add_note_column(cols: Columns, head: list[Line], body: list[Line], hmed: float) -> Columns:
    """'Notlar' / 'Dipnot' başlığı varsa sütununu ayırır.

    Dipnot sütunu birkaç satırda doludur, kimi tabloda (özkaynak değişim) tümüyle boştur; bu yüzden gövdedeki
    boşluklardan bulunamaz ve başlığı komşu sütunun başlığına karışır ('Ödenmiş Notlar Sermaye').
    """
    hit = next((s for ln in reversed(head) for s in segments(_explode(ln), 0.8 * hmed)
                if is_note_header(seg_text(s))), None)
    if hit is None:
        return cols
    a, b = min(w.x0 for w in hit), max(w.x1 for w in hit)
    mid = (a + b) / 2
    edges = _bounds(cols.seps)
    j = next(k for k in range(len(edges) - 1) if edges[k] <= mid < edges[k + 1])
    words = [w for ln in body for w in ln.words if assign_col(w, cols.seps) == j]
    near = [w for w in words if w.x1 > a - 0.5 * hmed and w.x0 < b + 0.5 * hmed]
    notes = [w for w in near if _NOTE_VALUE.fullmatch(w.text.strip())]
    if notes:
        a, b = min([a] + [w.x0 for w in notes]), max([b] + [w.x1 for w in notes])
    others = [w for w in words if not any(w is n for n in notes)]
    left = [w for w in others if (w.x0 + w.x1) / 2 < mid]
    right = [w for w in others if (w.x0 + w.x1) / 2 >= mid and (is_value(w.text) or w.x0 > mid)]
    if not left and not right:  # sütun zaten ayrı
        cols.notes = j
        cols.values = [v for v in cols.values if v != j]
        if not words:
            cols.ext[j] = (a, b)
        return cols
    new = list(cols.seps)
    if left:
        new.append(a - 0.4 * hmed)
    if right:
        r0 = float(np.percentile([w.x0 for w in right], 5))
        new.append((b + r0) / 2 if r0 > b else b + 0.2 * hmed)
    res = analyse_columns(body, sorted(new))
    if res is None:
        return cols
    res.notes = j + (1 if left else 0)
    res.values = [v for v in res.values if v != res.notes]
    res.ext[res.notes] = (a, b)
    return res if res.values else cols


# --------------------------------------------------------------------------- başlık satırları
def _explode(ln: Line) -> Line:
    """Metin katmanında öbeklenmiş kelimeleri ('Maddi Duran Fayda') parçalarına ayırır."""
    return Line([p for w in ln.words for p in (w.parts or [w])])


def header_end(lines: list[Line], hmed: float) -> int:
    """İlk veri satırının sırası; öncesindeki satırlar başlık/ara başlık adayıdır. Veri yoksa 0."""
    for i, ln in enumerate(lines):
        rest = [seg_text(s) for s in segments(ln, 0.8 * hmed)[1:]]
        if any(is_value(t) and not is_dash(t) for t in rest):
            return i
        # yalnız tirelerden oluşan satır da veridir; metin arasındaki tek '—' ise OCR'da çizgi kırıntısıdır
        if any(map(is_dash, rest)) and not any(sum(ch.isalpha() for ch in t) >= 3 for t in rest):
            return i
    return 0


_SECTION_TITLE = re.compile(r"not\s+\d+\s*[-–—]|\d{1,2}\.\d{1,2}\.?\s+\D|.*aşağıda(?:ki|\b).*|.*gibidir\s*[:.]?$")


def skip_titles(lines: list[Line], hmed: float) -> int:
    """Bölgenin başına karışmış bölüm başlığı / açıklama cümlesi satırlarının sayısı ('2.4 Önemli Muhasebe
    Politikalarının Özeti (Devamı)', 'Yedeklerin detayı aşağıdaki gibidir:'). Sayfadaki metindir, tablonun değil."""
    n = 0
    left = min((ln.x0 for ln in lines), default=0.0)
    for ln in lines[:-1]:
        if ln.x0 > left + 2 * hmed or not _SECTION_TITLE.match(tr_lower(ln.text.strip())) \
                or len(segments(_explode(ln), 2.5 * hmed)) > 1:
            break
        n += 1
    return n


def inner_headers(lines: list[Line], hmed: float) -> list[tuple[int, int]]:
    """Gövdenin ortasında yeniden başlayan başlıklar: [ilk, son) satır aralıkları.

    Aynı tablonun ikinci dönemi kendi başlığıyla verilir ('1 Temmuz - 30 Eylül 2026 | ...' / 'Diğer | Toplam | ...').
    Etiketi olmayan, tarihlerden oluşan bir satırla başlar, değer satırıyla biter.
    """
    left = min((ln.x0 for ln in lines), default=0.0)
    right = max((ln.x1 for ln in lines), default=0.0)
    texts = [[seg_text(s) for s in segments(_explode(ln), 1.0 * hmed)] for ln in lines]
    out, i = [], 1
    while i < len(lines):
        if len(texts[i]) >= 2 and lines[i].x0 > left + 0.2 * (right - left) and all(map(is_period_label, texts[i])):
            j = i + 1
            while j < len(lines) and len(texts[j]) >= 2 and not any(map(is_value, texts[j])):
                j += 1
            if j < len(lines) and j - i <= 6 and any(map(is_value, texts[j][1:])):
                out.append((i, j))
            i = j
        i += 1
    return out


@dataclass
class _Seg:
    words: list[Word]
    line: int
    cols: list[int] = field(default_factory=list)

    @property
    def x0(self):
        return min(w.x0 for w in self.words)

    @property
    def x1(self):
        return max(w.x1 for w in self.words)

    @property
    def y0(self):
        return min(w.y0 for w in self.words)

    @property
    def y1(self):
        return max(w.y1 for w in self.words)

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def text(self):
        return " ".join(w.text for w in self.words)


def _vertical_rules(masks, y0: float, y1: float) -> list[float]:
    """[y0, y1] bandını boydan boya geçen dikey çizgilerin x konumları."""
    if masks is None:
        return []
    band = masks.vertical[max(0, int(y0)):max(1, int(np.ceil(y1)))]
    if not band.size:
        return []
    on = np.where((band > 0).mean(axis=0) >= 0.8)[0]
    if not len(on):
        return []
    return [float(g.mean()) for g in np.split(on, np.where(np.diff(on) > 3)[0] + 1)]


def _rule_below(masks, s: _Seg, y_next: float, hmed: float) -> tuple[float, float] | None:
    """Başlığın hemen altındaki, kendi alt başlıklarını kapsayan yatay çizginin x aralığı."""
    if masks is None:
        return None
    # OCR kutusu altı çizili kelimede çizginin altına taşabilir: arama yazının ortasının altından başlar
    ya, yb = int(s.y0 + 0.65 * (s.y1 - s.y0)), int(min(y_next + 0.3 * hmed, s.y1 + 1.5 * hmed))
    band = masks.horizontal[max(0, ya):max(ya + 1, yb)]
    if not band.size:
        return None
    on = np.where((band > 0).any(axis=0))[0]
    for g in np.split(on, np.where(np.diff(on) > max(4, 0.25 * hmed))[0] + 1) if len(on) else []:
        if g[0] <= s.cx <= g[-1]:
            return float(g[0]), float(g[-1])
    return None


def _without_rule_debris(words: list[Word]) -> list[Word]:
    """OCR'da çizgi kırıntısı olarak okunan tek başına '—' / '|' işaretlerini atar; '1 — 31' gibi aralıklar kalır."""
    def digit(k: int, pos: int) -> bool:
        return 0 <= k < len(words) and words[k].text.strip()[pos:][:1].isdigit()

    return [w for i, w in enumerate(words)
            if w.text.strip() not in ("—", "|") or (digit(i - 1, -1) and digit(i + 1, 0))]


def _line_segs(ln: Line, i: int, hmed: float, rules: list[float]) -> list[_Seg]:
    out = []
    for seg in segments(Line(_without_rule_debris(_explode(ln).words)), 1.0 * hmed) if ln.words else []:
        cur = [seg[0]]
        for a, b in zip(seg, seg[1:]):
            # '30 Eylül 31 Aralık': bitişik basılmış iki sütunun tarihleri ('1 Ocak - 31 Aralık' aralığı bölünmez)
            two_dates = re.match(r"\d{1,2}\b", b.text.strip()) and _DATE_END.search(tr_lower(a.text.strip())) \
                and re.match(rf"\d{{1,2}}\s*(?:{_MONTHS})", tr_lower(" ".join(w.text for w in seg[seg.index(b):])))
            if two_dates or any(a.x1 - 3 <= x <= b.x0 + 3 for x in rules):
                out.append(_Seg(cur, i))
                cur = []
            cur.append(b)
        out.append(_Seg(cur, i))
    return out


def _periodic(labels: list[str], q: int) -> bool:
    """'TP YP Toplam TP YP Toplam' (q=3). Hepsi aynıysa ('Krediler Krediler ...') kanıt sayılmaz."""
    return len(set(labels)) > 1 and all(labels[k] == labels[k % q] for k in range(len(labels)))


# BDDK'nın özkaynak değişim tablosu: iki üst başlığın üçer alt sütunu yönetmelikle bellidir, sayfada ise çizgi
# yoktur ve üst başlıklar sütunlarına ortalanmaz.
_OCI = (re.compile(r"duran varlık|tanımlanmış fayda|^diğer\s*\("),  # ... Yeniden Sınıflandırılmayacak
        re.compile(r"yabancı para|gerçeğe uygun|^diğer\s*\("))  # ... Yeniden Sınıflandırılacak


def _oci_chains(vsegs: list[list[_Seg]], hmed: float) -> list[list[_Seg]]:
    """Özkaynak değişim tablosunun iki üst başlığı ('Kar veya Zararda ...' / 'Birikmiş Diğer Kapsamlı' /
    'Gelirler ve Giderler'), soldaki önce. Yan yana iki 'Birikmiş Diğer Kapsamlı' satırından tanınır."""
    for i, r in enumerate(vsegs):
        pair = [s for s in r if re.match(r"birikmiş\s+diğer\s+kapsamlı", tr_lower(s.text))]
        if len(pair) != 2:
            continue
        chains = []
        for s in sorted(pair, key=lambda s: s.x0):
            chain = [t for q in vsegs[:i] for t in q if t.x1 > s.x0 and t.x0 < s.x1] + [s]
            for q in vsegs[i + 1:i + 2]:
                chain += [t for t in q if abs(t.cx - s.cx) <= 1.5 * hmed and re.match(r"gelir|gider", tr_lower(t.text))]
            chains.append(chain)
        return chains
    return []


def _oci_spans(sub: dict[int, str], cols: list[int]) -> list[list[int]]:
    spans = []
    for k, pat in enumerate(_OCI):
        hits = [j for j in cols if pat.search(sub.get(j, ""))]
        runs: list[list[int]] = []
        for j in hits:
            if runs and j == runs[-1][-1] + 1:
                runs[-1].append(j)
            else:
                runs.append([j])
        # iki grup bitişik olduğundan komşu grubun 'Diğer (...)' sütunu da eşleşebilir
        runs = [(r[:3] if k == 0 else r[-3:]) for r in runs if len(r) in (3, 4)]
        spans.append(runs[0] if len(runs) == 1 else [])
    return spans if all(spans) and not set(spans[0]) & set(spans[1]) else []


def _group_line(segs: list[_Seg], cols: Columns, sub: dict[int, str], box: dict[int, tuple[float, float]],
                below: list[_Seg], hmed: float) -> None:
    """Çizgi yokken üst başlıkların kapsadığı sütunları hizadan bulur; segs[i].cols'u doldurur."""
    have = [j for j in cols.values if j in sub]
    free = [s for s in segs if not s.cols]
    m, n = len(free), len(have)
    if n < 2 or have != list(range(have[0], have[0] + n)):
        return

    def span(a: int, b: int) -> tuple[float, float]:
        return box[have[a]][0], box[have[b]][1]

    # 1) eşit bölünme: 'Cari Dönem | Önceki Dönem' / 'TP YP Toplam TP YP Toplam'
    if len(free) == len(segs) and m < n and n % m == 0 and (m > 1 or all(is_period_label(s.text) for s in free)):
        q = n // m
        chunks = [span(k * q, (k + 1) * q - 1) for k in range(m)]
        inside = all(c[0] - 0.5 * hmed <= s.cx <= c[1] + 0.5 * hmed for s, c in zip(free, chunks))
        centred = all(abs(s.cx - (c[0] + c[1]) / 2) <= 0.12 * (c[1] - c[0]) for s, c in zip(free, chunks))
        named = all(is_period_label(s.text) or _AUDIT.search(tr_lower(s.text)) for s in free)
        if inside and (_periodic([sub[j] for j in have], q) or (centred and (q % 2 == 0 or named))):
            for k, s in enumerate(free):
                s.cols = have[k * q:(k + 1) * q]
            return
    # 2) alt satırıyla aynı hizada: o başlığın önceki satırı ('Duran' / 'varlıklar')
    for s in free:
        cand = [b for b in below if b.x1 > s.x0 and b.x0 < s.x1]
        nxt = [b for b in cand if b.line == min(c.line for c in cand)] if cand else []
        inside = sum(1 for j in have if s.x0 <= sum(box[j]) / 2 <= s.x1)
        if len(nxt) != 1 or not nxt[0].cols or (len(nxt[0].cols) == 1 and inside >= 2):
            continue
        t = nxt[0]
        edge = min(abs(t.x0 - s.x0), abs(t.x1 - s.x1)) <= 0.5 * hmed and s.x1 - s.x0 <= 1.6 * (t.x1 - t.x0)
        if abs(t.cx - s.cx) <= 0.7 * hmed or edge:
            s.cols = list(t.cols)
    free = [s for s in free if not s.cols]
    # 3) tek tek: başlık, altındaki en az iki sütunun ortasında duruyor
    for s in free:
        others = [o for o in segs if o is not s]
        covered = [k for k, j in enumerate(have) if s.x0 <= sum(box[j]) / 2 <= s.x1]
        near = min(abs(s.cx - sum(box[j]) / 2) for j in have)
        best = None
        for a in range(n):
            for b in range(a + 1, n):
                if covered and not (a <= covered[0] and covered[-1] <= b):
                    continue
                x0, x1 = span(a, b)
                if any(o.x1 > x0 and o.x0 < x1 for o in others):
                    continue
                d = abs(s.cx - (x0 + x1) / 2)
                touches = all(s.x0 < box[j][1] and s.x1 > box[j][0] for j in have[a:b + 1])
                if d <= max(0.6 * hmed, (0.15 if touches else 0.06) * (x1 - x0)) and (len(covered) >= 2 or near > d + 0.8 * hmed):
                    if best is None or d < best[0]:
                        best = (d, a, b)
        if best:
            s.cols = have[best[1]:best[2] + 1]


def header_cells(lines: list[Line], cols: Columns, hmed: float, masks=None) -> tuple[int, int, list[list[list[Word]]]]:
    """Başlık satırlarını sütunlara dağıtır.

    Dönüş: (ilk başlık satırı, son başlık satırından sonraki satır, satır -> sütun -> kelimeler). Baştaki tablo adı
    ve sondaki ara başlıklar ('VARLIKLAR') başlığa dahil edilmez. Başlık yoksa (0, 0, []).
    """
    ncol = len(cols.seps) + 1
    f = cols.first
    lab_x0 = min([e[0] for e in cols.ext[:f]] or [0.0])
    f_ext = cols.ext[f]
    if cols.notes == f and cols.values:
        lab_end = f_ext[0]
    else:
        lab_end = cols.seps[f - 1]
    rows = [_line_segs(ln, i, hmed, _vertical_rules(masks, ln.y0, ln.y1)) for i, ln in enumerate(lines)]

    def is_label(s: _Seg) -> bool:
        if s.x0 < lab_x0 + 0.2 * max(0.0, f_ext[0] - lab_x0):
            return True
        overlaps = s.x1 > f_ext[0] and s.x0 < f_ext[1]
        return s.cx < lab_end and not overlaps

    vsegs = [[s for s in r if not is_label(s)] for r in rows]
    used = [i for i, r in enumerate(vsegs) if r]
    if not used:
        return 0, 0, []
    first, last = used[0], used[-1]

    chains = _oci_chains(vsegs, hmed)
    fixed = {id(s) for c in chains for s in c}
    sub: dict[int, str] = {}  # sütun -> alttaki tek sütunluk başlık metni
    box = {j: cols.ext[j] for j in range(ncol)}  # sütunun değer + alt başlık x aralığı
    below: list[_Seg] = []
    for i in range(last, first - 1, -1):
        segs = [s for s in vsegs[i] if id(s) not in fixed]
        if not segs:
            continue
        segs = _join_over_group(segs, below, hmed)
        over = [g.cx for g in below if len(g.cols) > 1]  # altındaki grup başlığına ortalanmış başlık bölünmez
        segs = [p for s in segs for p in ([s] if any(abs(s.cx - x) <= 0.8 * hmed for x in over)
                                          else _split_touching(s, cols, sub, box, hmed))]
        vsegs[i] = [s for s in vsegs[i] if id(s) in fixed] + segs
        y_next = min((s.y0 for s in below), default=None)
        rules = _vertical_rules(masks, lines[i].y0, lines[i].y1)
        for s in segs:
            if is_note_header(s.text) and cols.notes is not None:
                s.cols = [cols.notes]
                continue
            # dikey çizgilerle kutulanmış başlık: kutunun içindeki sütunlar
            lo = max((x for x in rules if x <= s.cx), default=None)
            hi = min((x for x in rules if x > s.cx), default=None)
            if lo is not None and hi is not None:
                inside = [j for j in cols.values if lo <= sum(cols.ext[j]) / 2 <= hi]
                if inside:
                    s.cols = inside
                    continue
            if y_next is None:
                continue
            rule = _rule_below(masks, s, y_next, hmed)
            if rule and any(o is not s and rule[0] <= o.cx <= rule[1] for o in segs):
                rule = None  # çizgi birden çok başlığın altından geçiyor: gruplamaya kanıt değil
            if rule and rule[0] > lab_x0 + 0.2 * max(0.0, f_ext[0] - lab_x0):
                # sütun, alt başlığıyla birlikte en az yarısı çizginin üstünde kalıyorsa başlığa bağlıdır; çizginin
                # ucuna değen komşu sütun ('Paylara ilişkin primler') değildir
                inside = [j for j in cols.values if rule[0] <= sum(cols.ext[j]) / 2 <= rule[1]
                          or min(rule[1], box[j][1]) - max(rule[0], box[j][0]) >= 0.5 * (box[j][1] - box[j][0])]
                # çizgi yalnız bir alt grubun üstündeyse kanıttır; başlığın son satırının altı değil
                if inside and all(j in sub for j in inside):
                    s.cols = inside
        rest = [s for s in segs if s.cols != [cols.notes]]
        if below and any(not s.cols for s in rest):
            _group_line(rest, cols, sub, box, below, hmed)
        for s in rest:
            if not s.cols:
                s.cols = [_nearest(s, cols, box)]
        for s in segs:
            if len(s.cols) == 1:
                j = s.cols[0]
                sub[j] = f"{tr_lower(s.text)} {sub[j]}" if j in sub else tr_lower(s.text)
                box[j] = (min(box[j][0], s.x0), max(box[j][1], s.x1))
        below = segs + below

    if chains:
        spans = _oci_spans(sub, cols.values)
        for k, c in enumerate(chains):
            for s in c:
                s.cols = list(spans[k]) if spans else [_nearest(s, cols, box)]
    labels = [[s for s in r if is_label(s)] for r in rows]
    out: list[list[list[Word]]] = []
    for i in range(first, last + 1):
        row: list[list[Word]] = [[] for _ in range(ncol)]
        for s in vsegs[i]:
            for j in s.cols:
                row[j].extend(s.words)
        for s in labels[i]:
            row[min(assign_col(Word(s.text, s.x0, s.y0, s.x1, s.y1), cols.seps), f - 1)].extend(s.words)
        out.append([sorted(ws, key=lambda w: w.x0) for ws in row])
    return first, last + 1, out


def _join_over_group(segs: list[_Seg], below: list[_Seg], hmed: float) -> list[_Seg]:
    """Geniş aralıklı üst başlığı ('Sınırlı   Denetimden Geçmiş') altındaki grup başlığının ortasındaysa birleştirir."""
    out = list(segs)
    for g in below:
        if len(g.cols) < 2:
            continue
        for k in range(len(out) - 1):
            a, b = out[k], out[k + 1]
            both = _Seg(a.words + b.words, a.line)
            if b.x0 - a.x1 <= 2.5 * hmed and abs(both.cx - g.cx) <= 0.8 * hmed < min(abs(a.cx - g.cx), abs(b.cx - g.cx)):
                out[k:k + 2] = [both]
                break
    return out


def _split_touching(s: _Seg, cols: Columns, sub: dict[int, str], box: dict[int, tuple[float, float]],
                    hmed: float) -> list[_Seg]:
    """Aralarında dar bir boşluk kalan komşu başlıkları ayırır ('Kısa Vadeli' | 'Orta ve Uzun Vadeli').

    İki kanıttan biri aranır: (a) tutarlar sağa dayalıdır; altında alt başlık olmayan iki sütuna yayılan başlığın bir
    kelimesi soldaki sütunun sağ kenarında bitiyorsa orada yeni başlık başlar. (b) kelime aralığından belirgin geniş
    bir boşluğun solundaki parça tek bir sütunla hizalı, sağındaki parça sonraki sütunların üstünde.
    """
    hit = [j for j in cols.values if s.x0 < box[j][1] and s.x1 > box[j][0]]
    if len(hit) < 2 or len(s.words) < 2:
        return [s]
    gaps = [b.x0 - a.x1 for a, b in zip(s.words, s.words[1:])]
    for j in hit[:-1]:
        for k in range(1, len(s.words)):
            a, b = s.words[k - 1], s.words[k]
            edge = not any(i in sub for i in hit) and abs(a.x1 - cols.ext[j][1]) <= 0.7 * hmed \
                and b.x0 > cols.ext[j][1] - 0.2 * hmed
            left, right = _Seg(s.words[:k], s.line), _Seg(s.words[k:], s.line)
            rest = gaps[:k - 1] + gaps[k:]
            wide = gaps[k - 1] >= max(0.5 * hmed, 1.6 * float(np.median(rest)) if rest else 0.0)
            mid = sum(box[j]) / 2
            aligned = min(abs(left.cx - mid), abs(left.x0 - box[j][0]), abs(left.x1 - box[j][1])) <= 0.7 * hmed \
                and right.x0 > mid and any(right.x0 < sum(box[i]) / 2 < right.x1 + hmed for i in hit if i > j)
            if edge or (wide and aligned):
                return [left] + _split_touching(right, cols, sub, box, hmed)
    return [s]


def _nearest(s: _Seg, cols: Columns, box: dict[int, tuple[float, float]]) -> int:
    """Sütunun içeriğiyle en çok örtüşen, örtüşme yoksa en yakın sütun."""
    cand = list(range(cols.first, len(cols.seps) + 1))
    return max(cand, key=lambda j: (min(s.x1, box[j][1]) - max(s.x0, box[j][0]), -abs(s.cx - sum(box[j]) / 2)))


def join_header(rows: list[list[Word]], col: int) -> Cell:
    """Bir sütunun başlık satırlarını tek hücrede birleştirir."""
    words = [w for r in rows for w in r]
    text = ""
    for r in rows:
        t = " ".join(w.text.strip() for w in r).strip()
        if not t:
            continue
        if re.search(r"[^\W\d_]-$", text) and t[0].islower():
            text = text[:-1] + t  # satır sonunda bölünmüş kelime: 'Sınıflandırıl-' / 'mayacak'
        else:
            text = f"{text} {t}".strip()
    c = Cell.from_words(0, col, words, text)
    c.header = True
    return c


def collapse_spans(cells: list[Cell], nr: int, nc: int) -> tuple[list[Cell], int, int]:
    """Çizgili tabloda birleşik hücreli çok katlı başlığı tek satıra indirir; üst başlık her alt sütuna yazılır.

    Tüm genişliği kaplayan bant ('YÖNETİM KURULU KOMİTELERİ-I') tablo adıdır, dokunulmaz.
    """
    def row_cells(r: int) -> list[Cell]:
        return [c for c in cells if c.row <= r < c.row + c.row_span and c.text.strip()]

    def group(c: Cell) -> bool:
        return c.col > 0 and 1 < c.col_span < nc

    def has_value(r: int) -> bool:
        return any(c.col > 0 and is_value(c.text) for c in row_cells(r))

    start = 0
    while start < nr and len(row_cells(start)) == 1 and (row_cells(start)[0].col_span == nc or row_cells(start)[0].col == 0):
        start = max(start + 1, row_cells(start)[0].row + row_cells(start)[0].row_span)
    if start >= nr or has_value(start):
        return cells, nr, nc
    end = start + 1
    while end < nr and end - start < 6 and not has_value(end):
        here, nxt = row_cells(end - 1), row_cells(end)
        if len(nxt) == 1 and (nxt[0].col_span == nc or nxt[0].col == 0) and nxt[0].row == end:
            break  # ara başlık bandı ('CİNSİYETE GÖRE KIRILIM')
        deep = any(c.row + c.row_span > end and c.col + c.col_span <= nc and c.row_span < nr - start for c in here)
        if deep or any(group(c) and c.row + c.row_span == end for c in here) or any(group(c) for c in nxt):
            end += 1
        else:
            break
    zone = [c for c in cells if c.row < end and c.row + c.row_span > start]
    if end - start < 2 or not any(group(c) and c.text.strip() for c in zone) \
            or any(c.row < start or c.row + c.row_span > end for c in zone):
        return cells, nr, nc
    head = []
    for j in range(nc):
        cs = [c for c in sorted(zone, key=lambda c: c.row) if c.col <= j < c.col + c.col_span]
        full = [c for c in cs if c.text.strip()]
        h = Cell(start, j, " ".join(c.text.strip() for c in full), header=True,
                 bbox=(full or cs)[-1].bbox if cs else None)
        confs, mins = [c.conf for c in full if c.conf is not None], [c.min_conf for c in full if c.min_conf is not None]
        h.conf = float(np.mean(confs)) if confs else None
        h.min_conf = min(mins) if mins else None
        head.append(h)
    out = [c for c in cells if c.row + c.row_span <= start] + head
    for c in cells:
        if c.row >= end:
            c.row -= end - start - 1
            out.append(c)
    return sorted(out, key=lambda c: (c.row, c.col)), nr - (end - start - 1), nc


# --------------------------------------------------------------------------- tekrarlanan başlıklar
def _copy(c: Cell, row: int, col: int, text: str | None = None) -> Cell:
    return Cell(row, col, c.text if text is None else text, conf=c.conf, min_conf=c.min_conf, bbox=c.bbox,
                bold=c.bold, header=True, repeated=True)


def _is_value_row(cells: list[Cell]) -> bool:
    return any(is_value(c.text) for c in cells[1:])


def repeat_block_headers(grid: list[list[Cell]]) -> list[list[Cell]]:
    """Tek başlık altında alt alta verilen dönem bloklarının ('ÖNCEKİ DÖNEM ...', 'CARİ DÖNEM ...') her birinin
    başına sütun başlıklarını yeniden yazar."""
    head = next((i for i, r in enumerate(grid) if any(c.header for c in r)), None)
    if head is None:
        return grid

    def period_row(r: list[Cell]) -> bool:
        ts = [c.text for c in r if c.text.strip()]
        return len(ts) == 1 and is_period_label(ts[0])

    starts = []
    for i in range(head + 1, len(grid)):
        if period_row(grid[i]) and not period_row(grid[i - 1]):
            starts.append(i)
    ends = starts[1:] + [len(grid)]
    if len(starts) < 2 or starts[0] != head + 1:
        return grid
    if any(sum(_is_value_row(r) for r in grid[a:b]) < 2 for a, b in zip(starts, ends)):
        return grid
    out = list(grid[:starts[1]])
    for a, b in zip(starts[1:], ends[1:]):
        first = next(r for r in grid[a:b] if not period_row(r))
        own = not _is_value_row(first) and sum(1 for c in first[1:] if c.text.strip()) >= 2  # bloğun kendi başlığı var
        if not own:
            out.append([_copy(c, 0, j) for j, c in enumerate(grid[head])])
        out.extend(grid[a:b])
    return out


def _by_row(table) -> list[list[Cell]]:
    rows: list[list[Cell]] = [[] for _ in range(table.n_rows)]
    for c in table.cells:
        rows[c.row].append(c)
    return rows


def _first_value_row(rows: list[list[Cell]]) -> int:
    for i, r in enumerate(rows):
        if any(c.col > 0 and is_value(c.text) for c in r):
            return i
    return len(rows)


def _value_boxes(rows: list[list[Cell]], ncol: int) -> dict[int, tuple[float, float]]:
    out = {}
    for j in range(1, ncol):
        cs = [c for r in rows for c in r if c.col == j and c.col_span == 1 and not c.header and c.text.strip()]
        vals = [c for c in cs if is_value(c.text) and c.bbox]
        if vals and len(vals) >= 0.6 * len(cs):
            out[j] = (min(c.bbox[0] for c in vals), max(c.bbox[2] for c in vals))
    return out


def inherit_header(table, prev, hmed: float) -> bool:
    """Üstteki tabloyla aynı sütunları paylaşan, başlıksız basılmış tabloya üsttekinin başlıklarını yazar.

    İki tablonun hücre kutuları aynı koordinat sisteminde olmalıdır. Koşullar: alttaki tablonun kendi başlığı yok,
    hemen altta duruyor ve sayısal sütunları üsttekilerle bire bir hizalı.
    """
    rows, prows = _by_row(table), _by_row(prev)
    k, pk = _first_value_row(rows), _first_value_row(prows)
    if k == len(rows) or any(c.col > 0 and c.text.strip() for r in rows[:k] for c in r):
        return False
    heads = [c for r in prows[:pk] for c in r if c.col > 0 and c.text.strip()]
    titled = {j for c in heads for j in range(c.col, c.col + c.col_span)}
    if not heads:
        return False
    a, b = _value_boxes(rows, table.n_cols), _value_boxes(prows, prev.n_cols)
    amounts = {j: x for j, x in b.items() if j in titled and not any(
        c.col == j and is_note_header(c.text) for c in heads)}
    ys = [c.bbox[1] for r in rows for c in r if c.bbox and c.text.strip()]
    pys = [c.bbox[3] for r in prows for c in r if c.bbox and c.text.strip()]
    if not a or not ys or not pys or not -hmed <= min(ys) - max(pys) <= 12 * hmed:
        return False
    match: dict[int, int] = {}
    for j, (x0, x1) in a.items():
        best = max(b, key=lambda i: min(x1, b[i][1]) - max(x0, b[i][0]), default=None)
        if best is None or min(x1, b[best][1]) - max(x0, b[best][0]) <= 0 or best in match.values():
            return False
        if min(abs(x1 - b[best][1]), abs((x0 + x1) - sum(b[best])) / 2) > 1.5 * hmed:
            return False
        match[j] = best
    if not set(amounts) <= set(match.values()):
        return False
    new = []
    for j in range(table.n_cols):
        texts = [c for r in prows[:pk] for c in r if j in match and c.col <= match[j] < c.col + c.col_span
                 and c.text.strip()]
        if texts:
            new.append(_copy(texts[-1], 0, j, " ".join(c.text for c in texts)))
        else:
            new.append(Cell(0, j, "", header=True, repeated=True))
    for c in table.cells:
        c.row += 1
    table.cells = new + table.cells
    table.n_rows += 1
    return True
