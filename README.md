# pdf2table — Denetim raporlarından OCR ile tablo çıkarma

Bağımsız denetim raporları gibi PDF'lerdeki **tüm tabloları** bulur, her tablonun
**koordinatını tespit edip görüntüsünü ayrı PNG olarak kaydeder**, ardından görüntüyü OCR ile
okuyup satır/sütun yapısını çıkarır. Sonuçlar Excel, CSV ve JSON olarak yazılır.

Hem taranmış (görüntü) PDF'lerle hem dijital PDF'lerle çalışır. Tamamen açık kaynak
bileşenler kullanır: **Tesseract** (Türkçe LSTM modeli), **OpenCV**, **pdfium**, **pdfplumber**.

## İşleyiş

```
PDF ──► sayfa görüntüsü (300 DPI, pdfium)
     ──► eğiklik düzeltme (projeksiyon profili)
     ──► 1) TABLO TESPİTİ (koordinat)
     │      • çizgili tablolar: morfolojik yatay/dikey çizgi analizi → ızgara
     │      • çizgisiz tablolar (bilanço, gelir tablosu…): sayfa OCR'ının kelime kutularından,
     │        çok sütunlu + sayısal içerikli ardışık satır blokları; başlık ve alt başlıklar dahil
     ──► 2) TABLO GÖRÜNTÜSÜ kırpılır → images/sXXX_tYY.png
     ──► 3) YAPI + OCR
     │      • tablo görüntüsünden çizgiler silinip yeniden OCR (psm 6)
     │      • çizgili: satır/sütunlar çizgilerden; birleşik (merge) hücreler tespit edilir
     │      • çizgisiz: sütunlar kelimelerin x-ekseni kapsama boşluklarından
     │      • güveni düşük sayılar ve kısa hücreler tek tek, tek satır kipinde yeniden okunur
     │      • çok satırlı başlıklar ve iki satıra taşmış etiketler birleştirilir
     ──► 4) ÇIKTI: Excel (her tablo ayrı sayfa + tablo görüntüsü yanında), CSV, JSON
```

## Kurulum

```bash
# Sistem: Tesseract + Türkçe dil paketi
sudo apt-get install tesseract-ocr tesseract-ocr-tur      # macOS: brew install tesseract tesseract-lang

pip install -r requirements.txt          # veya: pip install -e .

# Önerilir: daha isabetli 'tessdata_best' modelleri (models/tessdata, otomatik kullanılır)
./scripts/download_models.sh
```

## Kullanım

```bash
python -m pdf2table rapor.pdf -o cikti/ --workers 4 --debug
python -m pdf2table *.pdf -o cikti/                 # her PDF için alt klasör
python -m pdf2table rapor.pdf --pages 5-20          # yalnız belirli sayfalar
python -m pdf2table rapor.pdf --engine auto         # dijital PDF'te metin katmanını kullan (çok hızlı, %100 doğru)
```

| Seçenek | Açıklama |
|---|---|
| `--engine ocr` (vars.) | Her sayfa OCR'lanır |
| `--engine auto` | Metin katmanı sağlamsa onu kullanır, yoksa/bozuksa OCR |
| `--dpi 300` | Görüntüleme çözünürlüğü (küçük puntolu raporlarda 400 deneyin) |
| `--workers N` | Sayfaları paralel işler |
| `--min-rows 3` | Çizgisiz tablo sayılması için en az satır |
| `--tessdata DIR` | Farklı Tesseract model klasörü (`PDF2TABLE_TESSDATA` ortam değişkeni de olur) |
| `--debug` | `debug/sayfa_XXX.jpg`: tespit edilen tablolar sayfa üzerinde çizili |
| `--no-refine`, `--no-merge-header`, `--no-deskew` | İlgili adımları kapatır |

Python'dan:

```python
from pdf2table import extract_tables, ExtractOptions
tables = extract_tables("rapor.pdf", "cikti", ExtractOptions(workers=4))
for t in tables:
    print(t.page, t.kind, t.bbox_pt, t.grid()[:3])
```

### Çıktılar

```
cikti/
├── rapor_tablolar.xlsx   # "Özet" sayfası + her tablo ayrı sayfada; sayılar gerçek sayı,
│                         # (1.234) → -1234; OCR güveni düşük hücreler sarı; tablo görüntüsü yanında
├── rapor_tablolar.json   # sayfa, tür, koordinat (piksel ve PDF noktası), hücreler, span'ler, güven
├── images/s002_t01.png   # tablo görüntüleri (sXXX = sayfa, tYY = sayfadaki sıra)
├── csv/s002_t01.csv      # ; ayraçlı, UTF-8 BOM (Excel Türkçe karakterleri doğru açar)
└── debug/sayfa_002.jpg   # --debug ile
```

## Test ve doğruluk

İnternet erişimi kısıtlı ortamda geliştirildiği için `tests/make_samples.py` gerçekçi, Türkçe
bir denetim raporu üretir (görüş metni, finansal durum tablosu, kâr/zarar tablosu, çizgili
dipnot tabloları, küçük puntolu 8 sütunlu özkaynak değişim tablosu) ve bunu eğik + gürültülü
**taranmış** hale getirir.

```bash
python tests/make_samples.py
python -m pdf2table samples/ornek_denetim_raporu_taranmis.pdf -o cikti
python tests/evaluate.py cikti/ornek_denetim_raporu_taranmis_tablolar.json samples/ornek_denetim_raporu_gt.json
pytest -q
```

| Girdi | Tablo tespiti | Hücre doğruluğu |
|---|---|---|
| Taranmış örnek, tessdata_best | 5/5, yanlış pozitif yok | %100 (226 hücre) |
| Taranmış örnek, sistemdeki hızlı model | 5/5 | ~%97 |
| Dijital örnek, `--engine text` | 5/5 | %100 |

Hız: 4 çekirdekte sayfa başına ~2 sn (OCR), metin katmanıyla ~0,2 sn.

## Bilinen sınırlar / ipuçları

* OCR hatası hiçbir zaman sıfır değildir: Excel'de **sarı** hücreleri kontrol edin. Dijital
  PDF'lerde `--engine auto` en güvenilir sonucu verir.
* Çok küçük puntolu taramalarda `--dpi 400` deneyin.
* Sayfalara bölünmüş (devam eden) tablolar ayrı tablolar olarak çıkar.
* Yatay (landscape) döndürülmüş sayfalar için otomatik 90° döndürme henüz yok.
