from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    """Tek bir kelime ve piksel cinsinden sınırlayıcı kutusu."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 100.0
    bold: bool | None = None  # metin katmanında fonttan bilinir; OCR'da bilinmez (None)
    parts: "list[Word] | None" = None  # öbeklenmiş kelimeler ('Maddi Duran') için tek tek kelimeler
    fix: str | None = None  # okunan metne yapılan düzeltmenin açıklaması (hücrenin flags listesine geçer)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    def shifted(self, dx: float, dy: float) -> "Word":
        return Word(self.text, self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy, self.conf, self.bold,
                    [p.shifted(dx, dy) for p in self.parts] if self.parts else None)


@dataclass
class Line:
    """Aynı satırdaki (y ekseninde çakışan) kelimeler."""

    words: list[Word]

    @property
    def y0(self) -> float:
        return min(w.y0 for w in self.words)

    @property
    def y1(self) -> float:
        return max(w.y1 for w in self.words)

    @property
    def x0(self) -> float:
        return min(w.x0 for w in self.words)

    @property
    def x1(self) -> float:
        return max(w.x1 for w in self.words)

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


BBox = tuple[int, int, int, int]  # x0, y0, x1, y1 (piksel)


@dataclass
class Cell:
    row: int
    col: int
    text: str
    row_span: int = 1
    col_span: int = 1
    conf: float | None = None  # Tesseract kelime güvenlerinin ortalaması (0-100)
    min_conf: float | None = None  # en düşük kelime güveni
    bbox: tuple[int, int, int, int] | None = None  # hücre kutusu (önce tablo, sonra sayfa pikseli)
    ocr_text: str | None = None  # düzeltmelerden önceki ham OCR metni
    alt_text: str | None = None  # ikinci (bağımsız) okumanın sonucu
    alt_conf: float | None = None
    score: float | None = None  # bileşik güven skoru (0-100)
    flags: list[str] = field(default_factory=list)  # skoru düşüren / yükselten nedenler
    bold: bool | None = None  # tüm kelimeler kalın mı (metin katmanı); karışık ya da bilinmiyorsa None
    header: bool = False  # sütun başlığı hücresi
    repeated: bool = False  # sayfada bir kez basılmış başlığın kopyası (alttaki blok/tablo için)

    @staticmethod
    def from_words(row: int, col: int, words: list["Word"], text: str | None = None) -> "Cell":
        if not words:
            return Cell(row, col, text or "")
        weights = {w.bold for w in words}
        return Cell(row, col, text if text is not None else " ".join(w.text for w in words),
                    conf=float(sum(w.conf for w in words) / len(words)),
                    min_conf=float(min(w.conf for w in words)),
                    bbox=(int(min(w.x0 for w in words)), int(min(w.y0 for w in words)),
                          int(max(w.x1 for w in words)), int(max(w.y1 for w in words))),
                    flags=[w.fix for w in words if w.fix], bold=weights.pop() if len(weights) == 1 else None)


@dataclass
class Table:
    page: int  # 1 tabanlı
    index: int  # sayfa içindeki sıra (1 tabanlı)
    kind: str  # "bordered" | "borderless"
    bbox: BBox  # sayfa görüntüsünde piksel
    bbox_pt: tuple[float, float, float, float] = (0, 0, 0, 0)  # PDF noktası (sol-üst orijin)
    n_rows: int = 0
    n_cols: int = 0
    cells: list[Cell] = field(default_factory=list)
    image_path: str | None = None
    mean_conf: float | None = None
    score: float | None = None  # tablonun ortalama bileşik güven skoru
    number_style: str = "tr"  # sayı yazımı: 'tr' 1.234,5 / 'en' 1,234.5
    checks: list[dict] = field(default_factory=list)  # toplam (aritmetik) kontrolleri

    @property
    def name(self) -> str:
        return f"s{self.page:03d}_t{self.index:02d}"

    def cell_at(self, r: int, c: int) -> "Cell | None":
        for cell in self.cells:
            if cell.row <= r < cell.row + cell.row_span and cell.col <= c < cell.col + cell.col_span:
                return cell
        return None

    def grid(self) -> list[list[str]]:
        g = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            g[c.row][c.col] = c.text
        return g
