"""Sentetik, taranmış görünümlü bir Türkçe bağımsız denetim raporu üretir.

Çıktılar:
  samples/ornek_denetim_raporu_dijital.pdf  (metin katmanlı)
  samples/ornek_denetim_raporu_taranmis.pdf (görüntü; hafif eğim + gürültü)
  samples/ornek_denetim_raporu_gt.json      (tablo bazında doğru değerler)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("Serif", str(FONT_DIR / "DejaVuSerif.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Bold", str(FONT_DIR / "DejaVuSerif-Bold.ttf")))

W, H = A4
rng = random.Random(42)


def fmt(v: int | None) -> str:
    if v is None:
        return "-"
    s = f"{abs(v):,}".replace(",", ".")
    return f"({s})" if v < 0 else s


def para(c, x, y, text, width=W - 140, size=10, leading=14, font="Serif"):
    c.setFont(font, size)
    words, line = text.split(), ""
    for w in words:
        t = (line + " " + w).strip()
        if pdfmetrics.stringWidth(t, font, size) > width:
            c.drawString(x, y, line)
            y -= leading
            line = w
        else:
            line = t
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y - 6


def header(c, title):
    c.setFont("Serif-Bold", 10)
    c.drawString(70, H - 50, "ÖRNEK SANAYİ VE TİCARET A.Ş.")
    c.setFont("Serif", 9)
    c.drawString(70, H - 63, title)
    c.drawString(70, H - 76, "(Tutarlar aksi belirtilmedikçe Türk Lirası (“TL”) olarak ifade edilmiştir.)")


def borderless_statement(c, title, rows, y0, periods=("31 Aralık 2023", "31 Aralık 2022")):
    """Finansal tablo (çizgisiz). rows: (etiket, dipnot, v1, v2, stil)"""
    header(c, title)
    x_label, x_note, x_c1, x_c2 = 70, 330, 450, 535
    y = y0
    c.setFont("Serif-Bold", 9)
    c.drawRightString(x_c1, y, "Bağımsız")
    c.drawRightString(x_c2, y, "Bağımsız")
    y -= 12
    c.drawRightString(x_c1, y, "denetimden")
    c.drawRightString(x_c2, y, "denetimden")
    y -= 12
    c.drawString(x_note - 10, y, "Dipnot")
    c.drawRightString(x_c1, y, "geçmiş")
    c.drawRightString(x_c2, y, "geçmiş")
    y -= 12
    c.drawRightString(x_c1, y, periods[0])
    c.drawRightString(x_c2, y, periods[1])
    y -= 20
    gt = [["", "Dipnot", periods[0], periods[1]]]
    for label, note, v1, v2, style in rows:
        bold = style in ("h", "t")
        c.setFont("Serif-Bold" if bold else "Serif", 9)
        indent = 0 if bold else 10
        c.drawString(x_label + indent, y, label)
        if note:
            c.drawString(x_note, y, note)
        if style != "h":
            c.drawRightString(x_c1, y, fmt(v1))
            c.drawRightString(x_c2, y, fmt(v2))
        if style == "t":
            c.setLineWidth(0.5)
            c.line(x_c1 - 60, y + 10, x_c1, y + 10)
            c.line(x_c2 - 60, y + 10, x_c2, y + 10)
        gt.append([label, note, "" if style == "h" else fmt(v1), "" if style == "h" else fmt(v2)])
        y -= 16 if style != "t" else 20
    return gt


def grid_table(c, title, cols, rows, y0, col_w):
    """Çizgili (bordered) tablo."""
    header(c, title)
    x0 = 70
    rh = 18
    y = y0
    allrows = [cols] + rows
    xs = [x0]
    for w in col_w:
        xs.append(xs[-1] + w)
    c.setLineWidth(0.7)
    for i, r in enumerate(allrows):
        c.setFont("Serif-Bold" if i == 0 else "Serif", 8.5)
        for j, cell in enumerate(r):
            if j == 0:
                c.drawString(xs[j] + 4, y - 12, cell)
            else:
                c.drawRightString(xs[j + 1] - 4, y - 12, cell)
        y -= rh
    top, bot = y0, y
    for k in range(len(allrows) + 1):
        c.line(xs[0], top - k * rh, xs[-1], top - k * rh)
    for xx in xs:
        c.line(xx, top, xx, bot)
    return [list(r) for r in allrows]


def build_pdf(path: Path):
    c = canvas.Canvas(str(path), pagesize=A4)
    gts = []

    # Sayfa 1: görüş metni (tablo yok)
    c.setFont("Serif-Bold", 12)
    c.drawCentredString(W / 2, H - 80, "BAĞIMSIZ DENETÇİ RAPORU")
    c.setFont("Serif-Bold", 10)
    y = H - 120
    c.drawString(70, y, "Örnek Sanayi ve Ticaret A.Ş. Genel Kurulu’na")
    y -= 24
    c.drawString(70, y, "A) Finansal Tabloların Bağımsız Denetimi")
    y -= 18
    c.drawString(70, y, "1) Görüş")
    y -= 18
    lorem = ("Örnek Sanayi ve Ticaret A.Ş.’nin (“Şirket”) 31 Aralık 2023 tarihli finansal durum tablosu ile "
             "aynı tarihte sona eren hesap dönemine ait kâr veya zarar ve diğer kapsamlı gelir tablosu, "
             "özkaynaklar değişim tablosu ve nakit akış tablosu ile önemli muhasebe politikalarının özeti "
             "dâhil finansal tablolara ilişkin dipnotlardan oluşan finansal tablolarını denetlemiş bulunuyoruz. "
             "Görüşümüze göre ilişikteki finansal tablolar, Şirket’in 31 Aralık 2023 tarihi itibarıyla finansal "
             "durumunu ve aynı tarihte sona eren hesap dönemine ait finansal performansını ve nakit akışlarını "
             "Türkiye Finansal Raporlama Standartlarına (“TFRS”) uygun olarak tüm önemli yönleriyle gerçeğe "
             "uygun bir biçimde sunmaktadır.")
    y = para(c, 70, y, lorem)
    c.setFont("Serif-Bold", 10)
    c.drawString(70, y, "2) Görüşün Dayanağı")
    y -= 18
    y = para(c, 70, y, lorem.replace("Görüşümüze göre", "Yaptığımız bağımsız denetim, Bağımsız Denetim Standartlarına uygun olarak yürütülmüştür. Ayrıca"))
    c.showPage()

    # Sayfa 2: Finansal durum tablosu (çizgisiz)
    rows = []
    def r(label, note, a, b, st=""):
        rows.append((label, note, a, b, st))
    r("VARLIKLAR", "", None, None, "h")
    r("Nakit ve nakit benzerleri", "4", 18_452_310, 12_903_455)
    r("Ticari alacaklar", "6", 47_210_884, 39_874_120)
    r("Diğer alacaklar", "7", 1_204_559, 987_002)
    r("Stoklar", "8", 63_998_741, 51_220_369)
    r("Peşin ödenmiş giderler", "9", 2_310_448, 1_845_231)
    r("Dönen varlıklar toplamı", "", 133_176_942, 106_830_177, "t")
    r("Maddi duran varlıklar", "10", 88_741_205, 79_310_664)
    r("Kullanım hakkı varlıkları", "11", 5_412_770, 6_120_993)
    r("Maddi olmayan duran varlıklar", "12", 1_877_340, 1_640_028)
    r("Ertelenmiş vergi varlığı", "24", 3_265_118, None)
    r("Duran varlıklar toplamı", "", 99_296_433, 87_071_685, "t")
    r("TOPLAM VARLIKLAR", "", 232_473_375, 193_901_862, "t")
    r("KAYNAKLAR", "", None, None, "h")
    r("Kısa vadeli borçlanmalar", "5", 32_118_400, 28_774_910)
    r("Ticari borçlar", "6", 41_930_217, 35_118_402)
    r("Çalışanlara sağlanan faydalar", "14", 2_874_119, 2_118_330)
    r("Dönem kârı vergi yükümlülüğü", "24", 4_118_552, 3_007_441)
    r("Ertelenmiş vergi yükümlülüğü", "24", None, -1_240_118)
    r("Kısa vadeli yükümlülükler toplamı", "", 81_041_288, 67_778_965, "t")
    gts.append({"page": 2, "type": "borderless",
                "cells": borderless_statement(c, "31 Aralık 2023 Tarihi İtibarıyla Finansal Durum Tablosu", rows, H - 120)})
    c.showPage()

    # Sayfa 3: Kar zarar (çizgisiz) + alt kısımda paragraf
    rows = []
    r("Hasılat", "18", 312_447_901, 248_118_774)
    r("Satışların maliyeti (-)", "18", -241_118_905, -190_447_210)
    r("BRÜT KÂR", "", 71_328_996, 57_671_564, "t")
    r("Genel yönetim giderleri (-)", "19", -12_447_118, -9_874_002)
    r("Pazarlama giderleri (-)", "19", -18_210_447, -14_330_118)
    r("Esas faaliyetlerden diğer gelirler", "20", 4_118_774, 3_210_559)
    r("Esas faaliyetlerden diğer giderler (-)", "20", -2_874_330, -2_118_447)
    r("ESAS FAALİYET KÂRI", "", 41_915_875, 34_559_556, "t")
    r("Finansman giderleri (-)", "22", -9_874_118, -7_118_330)
    r("VERGİ ÖNCESİ KÂR", "", 32_041_757, 27_441_226, "t")
    r("Dönem vergi gideri", "24", -6_118_447, -5_874_210)
    r("DÖNEM KÂRI", "", 25_923_310, 21_567_016, "t")
    rows_pl = rows[-12:]
    gts.append({"page": 3, "type": "borderless",
                "cells": borderless_statement(c, "1 Ocak – 31 Aralık 2023 Hesap Dönemine Ait Kâr veya Zarar Tablosu", rows_pl, H - 120)})
    para(c, 70, 180, "İlişikteki dipnotlar bu finansal tabloların tamamlayıcı parçasıdır. "
         "Finansal tablolar Yönetim Kurulu tarafından 8 Mart 2024 tarihinde onaylanmıştır.", size=9)
    c.showPage()

    # Sayfa 4: dipnot metni + çizgili tablo + ikinci küçük çizgili tablo
    c.setFont("Serif-Bold", 10)
    c.drawString(70, H - 100, "10. MADDİ DURAN VARLIKLAR")
    para(c, 70, H - 118, "31 Aralık 2023 tarihinde sona eren yıla ait maddi duran varlıkların hareket tablosu "
         "aşağıdaki gibidir:", size=9)
    cols = ["Maliyet", "1 Ocak 2023", "Alımlar", "Çıkışlar", "Transferler", "31 Aralık 2023"]
    data = []
    total = [0, 0, 0, 0, 0]
    for name in ["Arazi ve arsalar", "Binalar", "Makine ve teçhizat", "Taşıtlar", "Demirbaşlar", "Yapılmakta olan yatırımlar"]:
        a = rng.randint(1_000_000, 40_000_000)
        b = rng.randint(0, 5_000_000)
        d = -rng.randint(0, 2_000_000)
        t = rng.choice([0, rng.randint(-900_000, 900_000)])
        e = a + b + d + t
        vals = [a, b, d, t, e]
        total = [x + y for x, y in zip(total, vals)]
        data.append([name] + [fmt(v) if v else "-" for v in vals])
    data.append(["Toplam"] + [fmt(v) for v in total])
    gts.append({"page": 4, "type": "bordered",
                "cells": grid_table(c, "31 Aralık 2023 Tarihinde Sona Eren Yıla Ait Finansal Tablolara İlişkin Dipnotlar",
                                    cols, data, H - 150, [130, 75, 65, 65, 70, 80])})
    c.setFont("Serif-Bold", 10)
    c.drawString(70, H - 330, "5. KISA VADELİ BORÇLANMALAR")
    cols2 = ["Para birimi", "Faiz oranı (%)", "31 Aralık 2023", "31 Aralık 2022"]
    data2 = [["TL", "42,50", "18.210.447", "15.118.330"],
             ["ABD Doları", "7,25", "9.874.118", "8.447.210"],
             ["Avro", "6,10", "4.033.835", "5.209.370"],
             ["Toplam", "", "32.118.400", "28.774.910"]]
    gts.append({"page": 4, "type": "bordered",
                "cells": grid_table(c, "31 Aralık 2023 Tarihinde Sona Eren Yıla Ait Finansal Tablolara İlişkin Dipnotlar",
                                    cols2, data2, H - 345, [150, 90, 110, 110])})
    c.showPage()

    # Sayfa 5: özkaynak değişim tablosu (küçük punto, çok sütun, yalnız yatay çizgiler)
    header(c, "1 Ocak – 31 Aralık 2023 Hesap Dönemine Ait Özkaynak Değişim Tablosu")
    cols = ["", "Dipnot", "Ödenmiş sermaye", "Yasal yedekler", "Değerleme fonu",
            "Geçmiş yıllar kârları", "Net dönem kârı", "Toplam özkaynaklar"]
    xs = [60, 215, 290, 345, 400, 455, 505, 560]  # 0: sol, diğerleri sağa yaslı
    data = [["1 Ocak 2023 itibarıyla bakiyeler", "", 50_000_000, 4_118_330, 12_447_901, 31_204_118, 21_567_016],
            ["Transferler", "", None, 1_078_351, None, 20_488_665, -21_567_016],
            ["Toplam kapsamlı gelir", "", None, None, 3_874_118, None, 25_923_310],
            ["Kâr payı ödemesi", "16", None, None, None, -10_000_000, None],
            ["31 Aralık 2023 itibarıyla bakiyeler", "", 50_000_000, 5_196_681, 16_322_019, 41_692_783, 25_923_310]]
    y = H - 130
    c.setLineWidth(0.6)
    c.line(60, y + 12, W - 30, y + 12)
    c.setFont("Serif-Bold", 7)
    for j, txt in enumerate(cols[1:], start=1):
        parts = txt.split(" ", 1)
        c.drawRightString(xs[j], y, parts[0])
        if len(parts) > 1:
            c.drawRightString(xs[j], y - 9, parts[1])
    y -= 16
    c.line(60, y, W - 30, y)
    y -= 12
    gt = [cols[:1] + cols[1:]]
    c.setFont("Serif", 7)
    for row in data:
        vals = row[2:] + [sum(v or 0 for v in row[2:])]
        c.setFont("Serif-Bold" if "bakiyeler" in row[0] else "Serif", 7)
        c.drawString(xs[0], y, row[0])
        if row[1]:
            c.drawRightString(xs[1], y, row[1])
        for j, v in enumerate(vals, start=2):
            c.drawRightString(xs[j], y, fmt(v))
        gt.append([row[0], row[1]] + [fmt(v) for v in vals])
        y -= 14
    c.line(60, y + 6, W - 30, y + 6)
    gts.append({"page": 5, "type": "borderless", "cells": gt})
    c.showPage()
    c.save()
    return gts


def scan(src: Path, dst: Path, dpi=200, noise=9.0, blur=0.5):
    """PDF'i 'taranmış' hale getirir: raster + eğim + gürültü + bulanıklık."""
    pdf = pdfium.PdfDocument(str(src))
    imgs = []
    for i, page in enumerate(pdf):
        img = page.render(scale=dpi / 72).to_pil().convert("L")
        angle = rng.uniform(-0.8, 0.8)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=255)
        arr = np.asarray(img).astype(np.float32)
        arr = arr * 0.92 + 12 + np.random.default_rng(i).normal(0, noise, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))
        imgs.append(img.convert("RGB"))
    imgs[0].save(dst, save_all=True, append_images=imgs[1:], resolution=dpi)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    digital = OUT / "ornek_denetim_raporu_dijital.pdf"
    gts = build_pdf(digital)
    scan(digital, OUT / "ornek_denetim_raporu_taranmis.pdf")
    # Zor senaryo: düşük çözünürlük + yoğun gürültü (OCR hatası üretmek ve güven skorunu sınamak için)
    scan(digital, OUT / "ornek_denetim_raporu_kotu_tarama.pdf", dpi=120, noise=22.0, blur=0.9)
    (OUT / "ornek_denetim_raporu_gt.json").write_text(json.dumps(gts, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ok", len(gts), "tablo")
