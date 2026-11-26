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
        return Word(self.text, self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy, self.conf)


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
    conf: float | None = None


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

    @property
    def name(self) -> str:
        return f"s{self.page:03d}_t{self.index:02d}"

    def grid(self) -> list[list[str]]:
        g = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            g[c.row][c.col] = c.text
        return g
