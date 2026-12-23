"""Sayfa görüntüleme, ön işleme ve çizgi (ruling line) tespiti."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pypdfium2 as pdfium


def render_pages(pdf_path: str, dpi: int = 300, pages: list[int] | None = None):
    """(sayfa_no, BGR görüntü, (genişlik_pt, yükseklik_pt)) üretir. sayfa_no 1 tabanlıdır."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        idxs = pages or list(range(1, len(pdf) + 1))
        for p in idxs:
            page = pdf[p - 1]
            size = page.get_size()
            pil = page.render(scale=dpi / 72, grayscale=False).to_pil().convert("RGB")
            yield p, cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), size
    finally:
        pdf.close()


def page_count(pdf_path: str) -> int:
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        return len(pdf)
    finally:
        pdf.close()


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Mürekkep=255, zemin=0 olan ikili görüntü."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return th


def estimate_skew(gray: np.ndarray, max_angle: float = 3.0, step: float = 0.1) -> float:
    """Projeksiyon profili varyansını maksimize eden eğim açısını (derece) bulur."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bw = binarize(small)
    if bw.sum() == 0:
        return 0.0
    h, w = bw.shape
    center = (w / 2, h / 2)

    def score(a: float) -> float:
        m = cv2.getRotationMatrix2D(center, a, 1.0)
        r = cv2.warpAffine(bw, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        prof = r.sum(axis=1, dtype=np.float64)
        return float(np.var(prof))

    coarse = np.arange(-max_angle, max_angle + 1e-6, 0.5)
    best = max(coarse, key=score)
    fine = np.arange(best - 0.5, best + 0.5 + 1e-6, step)
    return float(max(fine, key=score))


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.05:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=border)


@dataclass
class LineMasks:
    horizontal: np.ndarray
    vertical: np.ndarray
    thin_horizontal: np.ndarray | None = None  # yalnız iki yanından da koyu yatay çizgiler (bkz. ruling_lines)

    def crop(self, x0: int, y0: int, x1: int, y1: int) -> "LineMasks":
        return LineMasks(*(None if m is None else m[y0:y1, x0:x1]
                           for m in (self.horizontal, self.vertical, self.thin_horizontal)))


def ruling_lines(gray: np.ndarray, min_len_ratio: float = 0.03) -> LineMasks:
    """Morfolojik açma ile yatay ve dikey tablo çizgilerini çıkarır."""
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    h, w = bw.shape
    hk = max(20, int(w * min_len_ratio))
    vk = max(15, int(h * min_len_ratio * 0.6))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))
    # Koyu zemindeki açık renkli yazının altında/üstünde kalan zemin şeridi de eşiği geçer ve çizgi sanılabilir;
    # gerçek çizgi iki yanındaki zeminden koyudur.
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    thin = np.where(hat >= 10, bw, 0).astype(np.uint8)
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    # Küçük kopuklukları kapat
    horiz, thin = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))) for m in (horiz, thin))
    vert = cv2.dilate(vert, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))
    return LineMasks(horiz, vert, thin)


def remove_lines(gray: np.ndarray, masks: LineMasks) -> np.ndarray:
    """OCR doğruluğunu artırmak için tablo çizgilerini beyaza boyar."""
    out = gray.copy()
    vert = cv2.dilate(masks.vertical, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    horiz = cv2.dilate(masks.horizontal, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    bg = int(np.percentile(gray, 75))  # zemin tonu: beyaz şerit yerine zemin rengiyle doldur
    out[cv2.bitwise_or(horiz, vert) > 0] = bg
    # Dikey çizgi silindikten sonra yanında kalan ince kırıntıları temizle
    ink = (out < 160).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    near = cv2.dilate(vert, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))) > 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 60 and w <= 5 and near[y:y + h, x:x + w].any():
            out[lab == i] = bg
    return out


def prepare_for_ocr(gray: np.ndarray, min_text_px: int = 22) -> tuple[np.ndarray, float]:
    """Gerekirse büyütür ve hafif kontrast iyileştirmesi uygular. (görüntü, ölçek) döner."""
    scale = 1.0
    if gray.shape[0] < min_text_px:
        scale = min_text_px / max(gray.shape[0], 1)
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray, scale
