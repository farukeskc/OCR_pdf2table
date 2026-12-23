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

## Güven skoru ve güven raporu

Tesseract'ın kendi güveni tek başına yanıltıcıdır: örneğin `2.1%` değeri `21%` olarak **%88 güvenle**
okunabilir. Bu yüzden her hücre için birbirinden bağımsız sinyallerden **bileşik bir güven skoru (0-100)**
hesaplanır:

| Sinyal | Ne yapar |
|---|---|
| OCR güveni | Hücredeki kelimelerin en düşük Tesseract güveni (başlangıç değeri) |
| İkinci okuma | Her hücre ayrı kırpılıp farklı ölçekte yeniden okunur; sayılar uyuşmazsa skor ≤ 45 |
| Sütun biçimi | Sütundaki diğer değerlere uymayan biçim (ör. tek ondalıklı yüzdeler arasında `21%`) → skor ≤ 55; ikinci okuma sütuna uyuyorsa o kullanılır |
| Toplam kontrolü | "Toplam…" ve BÜYÜK HARFLİ ara toplam satırları (BRÜT KÂR, DÖNEM KÂRI…) ile "Toplam" başlıklı sütunlar (ör. TP + YP = Toplam) doğrulanır. Kalem kodlu tablolarda (bilanço, nazım hesaplar) üst kalem alt kalemlerinin toplamıyla karşılaştırılır (`1.1 = 1.1.1 + 1.1.2 + 1.1.3 − 1.1.4`, "(-)" işaretli kalemler çıkarılır). Etiketteki formüller de kullanılır: `(I+II+III)`, `(A+B)`. Tutan hücreler skor ≥ 95 alır; tutmuyorsa ve ikinci okuma toplamı tutturuyorsa değer **otomatik düzeltilir** |
| Türkçe yazım | Etiketlerde `techizat`→`teçhizat`, `FAALIYET`→`FAALİYET` gibi kesin düzeltmeler; belirsizlerde öneri (`Demirbaglar` → öneri `Demirbaşlar`) |

Seviyeler: **yüksek ≥ 90**, **orta 70-90**, **düşük < 70**.

Çıktılar:

* `*_tablolar.xlsx`
  * **Güven Raporu** sayfası: skoru eşiğin altındaki ve otomatik düzeltilen tüm hücreler, en şüpheliden başlayarak.
    Sütunlar: tablo, sayfa, satır/sütun, satır etiketi, sütun başlığı, çıktıdaki değer, ham OCR, alternatif okuma,
    OCR güveni, güven skoru, seviye, nedenler ve **hücrenin kırpılmış görüntüsü**. Tablo adı ilgili hücreye bağlantıdır.
  * **Toplam Kontrolleri** sayfası: her toplam kontrolü ve sonucu (tuttu / TUTMADI / belirsiz).
  * Tablo sayfalarında hücreler renkli (kırmızı düşük, sarı orta, mavi otomatik düzeltilmiş) ve her birinde
    nedenleri açıklayan **hücre yorumu** var. Özet sayfasında tablo başına ortalama skor ve düşük/orta sayıları bulunur.
* `*_guven_raporu.csv`: aynı rapor, CSV olarak.
* `*_tablolar.json`: her hücre için `conf`, `min_conf`, `score`, `flags`, `ocr_text`, `alt_text`, `bbox`, ayrıca
  tablo başına `score`, `checks` ve kök düzeyde `confidence_report`.
* `supheli_hucreler/`: rapordaki hücrelerin görüntüleri.

Örnek (`2.1%` vakası) Güven Raporu satırı:

| Tablo | Satır | Sütun | Sütun başlığı | Çıktıdaki değer | Düzeltildi | Ham OCR | OCR güveni | Skor | Nedenler |
|---|---|---|---|---|---|---|---|---|---|
| s001_t01 | 7 | 6 | Percent Fuel Savings / Eliminate Stops | 2.1% | evet | 21% | 88 | 75 (orta) | sütun biçimine uymuyor; ikinci okuma kullanıldı: '21%' → '2.1%' |

Ölçüm (`tests/evaluate.py`, eşik 90):

| Girdi | Hücre doğruluğu | Hatalı hücrelerin rapordaki oranı | Raporlanan hücre |
|---|---|---|---|
| Normal tarama (200 DPI) | %100 | – (hata yok) | 0 (yanlış alarm yok) |
| Kötü tarama (120 DPI, yoğun gürültü) | %97,3 (**sayıların tamamı doğru**; 6 sayı otomatik düzeltildi) | 5/6 (kaçan: etiketteki `kârı`→`kan`) | 15 + 9 düzeltme |

İlgili seçenekler: `--report-threshold 90`, `--no-verify` (ikinci okumayı kapatır, ~%20 daha hızlı),
`--no-spellcheck`.

## Kurulum

Gerekenler: Python 3.10+ ve Tesseract 5.

### Windows (PowerShell)

**1. Tesseract** (UB Mannheim derlemesi):

```powershell
winget install -e --id UB-Mannheim.TesseractOCR
```

winget yerine [kurulum programını](https://github.com/UB-Mannheim/tesseract/wiki) da kullanabilirsiniz. Elle kurarken
*Additional language data* altından **Turkish**'i seçin. 3. adımı uygulayacaksanız bu seçim gerekmez.

pdf2table Tesseract'ı `PATH` üzerinden bulur. Yeni bir terminalde `tesseract --version` komutu çalışmıyorsa
kurulum klasörünü kullanıcı `PATH`'ine ekleyin:

```powershell
$tess = "C:\Program Files\Tesseract-OCR"
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$tess*") { [Environment]::SetEnvironmentVariable("Path", "$userPath;$tess", "User") }
```

Ardından **yeni bir terminal açın** ve `tesseract --version` ile doğrulayın. VS Code terminali kullanıyorsanız
VS Code'u tamamen kapatıp yeniden açın.

**2. Python ortamı** (proje klasöründe; Python yoksa: `winget install -e --id Python.Python.3.12`):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt      # veya: pip install -e .   (testler için: pip install -e ".[dev]")
```

`Activate.ps1` *"running scripts is disabled on this system"* hatası verirse şu komutu bir kez çalıştırın:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**3. Önerilir: daha isabetli `tessdata_best` modelleri.** Türkçe, İngilizce ve OSD modelleri `models\tessdata`
klasörüne iner ve pdf2table bu klasörü otomatik kullanır. Bu durumda Tesseract'ın kendi Türkçe paketine gerek kalmaz.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1
```

Git Bash kullanıyorsanız `./scripts/download_models.sh` de çalışır.

**4. Deneme:**

```powershell
python -m pdf2table samples\ornek_denetim_raporu_taranmis.pdf -o cikti
```

`Tesseract dil paketi eksik: ['tur']` hatası alırsanız 3. adımı uygulayın.

### Linux / macOS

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
python -m pdf2table (Get-ChildItem *.pdf).FullName -o cikti   # Windows PowerShell: *.pdf kabukta açılmaz
python -m pdf2table rapor.pdf --pages 5-20          # yalnız belirli sayfalar
python -m pdf2table rapor.pdf --engine auto         # dijital PDF'te metin katmanını kullan (çok hızlı, %100 doğru)
```

| Seçenek | Açıklama |
|---|---|
| `--engine ocr` (vars.) | Her sayfa OCR'lanır |
| `--engine auto` | Metin katmanı sağlamsa onu kullanır, yoksa/bozuksa OCR. Dijital raporlar için önerilen mod (aşağıya bakın) |
| `--dpi 300` | Görüntüleme çözünürlüğü (küçük puntolu raporlarda 400 deneyin) |
| `--workers N` | Sayfaları paralel işler |
| `--min-rows 3` | Çizgisiz tablo sayılması için en az satır |
| `--tessdata DIR` | Farklı Tesseract model klasörü (`PDF2TABLE_TESSDATA` ortam değişkeni de olur) |
| `--debug` | `debug/sayfa_XXX.jpg`: tespit edilen tablolar sayfa üzerinde çizili |
| `--html` / `--no-html` | Doğruluk kıyas sayfasını (`rapor_kiyas.html`) üretir / üretmez. Varsayılan kapalı; `--gt` verilirse açık |
| `--gt GT.json` | Gerçek değerler: kıyas sayfasında her hücre beklenen değerle karşılaştırılır (tek PDF ile) |
| `--no-refine`, `--no-merge-header`, `--no-deskew` | İlgili adımları kapatır |

Python'dan:

```python
from pdf2table import extract_tables, ExtractOptions

if __name__ == "__main__":   # workers > 1 alt süreçleri "spawn" ile başlatır; bu koruma şart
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
├── rapor_guven_raporu.csv
├── supheli_hucreler/     # güven raporundaki hücrelerin görüntüleri
├── rapor_kiyas.html      # --html ile: doğruluk kıyas sayfası (tek dosya, görüntüler gömülü)
└── debug/sayfa_002.jpg   # --debug ile
```

### Kıyas sayfası (HTML)

`--html` ile çıktı klasörüne tek dosyalık bir `rapor_kiyas.html` yazılır. Dosya tarayıcıda açılır ve
görüntüler içine gömülü olduğundan başkasına da gönderilebilir. Her tablonun taranmış görüntüsü ile okunan
hücreler yan yana durur. Bir hücrenin üzerine gelince görüntüde yeri işaretlenir ve skoru, ham OCR, ikinci okuma
ve notlar altta görünür. Eşik altı (şüpheli) hücreler sarı çerçeveli, otomatik düzeltilenler mavi kenarlıdır.
Toplam kontrolleri de listelenir.

`--gt` ile gerçek değerler verilirse sayfa doğruluğu da ölçer. Üstte hücre doğruluğu, tablo tespiti ve hatalı
hücrelerin ne kadarının güven raporuna düştüğü yer alır. Hatalı hücreler kırmızıdır ve beklenen değeri gösterir.
Her tablonun altında "raporda mı?" sütunlu bir hata listesi bulunur. Ölçüler `tests/evaluate.py` ile aynıdır.

```powershell
python -m pdf2table rapor.pdf -o cikti --html                         # yalnız güven skorlarıyla
python -m pdf2table rapor.pdf -o cikti --gt rapor_gt.json             # GT ile kıyas (--html'i açar)
python -m pdf2table.compare cikti
apor_tablolar.json --gt rapor_gt.json   # var olan çıktıdan, OCR'ı yeniden çalıştırmadan
```

GT biçimi `samples/ornek_denetim_raporu_gt.json` ile aynıdır: `[{"page": 2, "type": "borderless", "cells":
[[başlık...], [satır...], ...]}]`. İlk satır başlıktır ve puanlanmaz. Gövde satırları ilk sütundaki etikete göre
eşleştirilir.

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

Testler için geliştirme bağımlılıkları gerekir: `pip install -e ".[dev]"`. Windows'ta `make_samples.py` adımını
atlayın, çünkü betik DejaVu fontlarını Linux yolundan (`/usr/share/fonts/...`) okur. Örnek PDF'ler `samples/`
klasöründe zaten hazır.

| Girdi | Tablo tespiti | Hücre doğruluğu |
|---|---|---|
| Taranmış örnek, tessdata_best | 5/5, yanlış pozitif yok | %100 (226 hücre) |
| Taranmış örnek, sistemdeki hızlı model | 5/5 | ~%97 |
| Dijital örnek, `--engine text` | 5/5 | %100 |

Hız: 4 çekirdekte sayfa başına ~2 sn (OCR), metin katmanıyla ~0,2 sn.

### Dijital PDF'ler (`--engine auto`)

Dijital raporlarda karakterler metin katmanından kesin olarak okunur; hatalar yalnız satır/sütun yerleşiminden
doğabilir. Bu yüzden metin katmanı şu denetimlerden geçer:

* **Bozuk glifler:** Unicode eşlemesi eksik fontlar `�` üretir (ör. kalın yazılmış `1�057�394`, `31�12�2025`).
  Rakamlar arasındaki bozuk glif, aynı fonttaki `.` / `,` genişliğiyle karşılaştırılarak ya da sayı biçiminden onarılır.
  Onarılamayan kelimeler (kalın başlıklar gibi) sayfa görüntüsünden OCR ile yeniden okunur ve güveni 90'ın altında
  tutulur, böylece güven raporunda görünürler. `%2`'den fazlası bozuk olan sayfa tamamen OCR'lanır.
* **Görünmeyen metin:** Metin katmanında olup sayfada görünmeyen yazılar atılır, ör. beyaz kutuyla örtülmüş eski bir
  ara toplam satırı. Kelime kutusunda mürekkep ölçülür.
* **Bitişik glifler:** Bazı PDF'lerde tek bir sayı parçalara bölünür (`2` + `9.617.923`, `(` + `98.870)`). Arada boşluk
  karakteri olmayan bitişik parçalar birleştirilir.
* **Sütun sınırları:** Sayfada boşluk karakterleri varsa, arada boşluk karakteri olmayan kelimeler aynı öbeğe
  katılmaz. Örneğin başlıktaki `Transfer` ile yan sütundaki `varlık değer artışı` ayrı kalır.
* **Yazı kalınlığı:** Kalın ara başlık (`Maliyet / yeniden değerlenmiş değer`), altındaki normal yazılı kalemle
  birleştirilmez. İki satıra taşan bir etiketin satırları ise aynı fontla yazıldığı için birleştirilir.
* **Yuvarlama:** Toplam kontrollerinde ±1 birim yuvarlama farkı kabul edilir. Bu yalnız metin katmanında geçerlidir;
  OCR'da son hanedeki bir okuma hatası da küçük fark ürettiği için tolerans yoktur.

GT dosyası olmayan bir raporun kalitesi `python tests/quality.py cikti/rapor_tablolar.json -v` ile ölçülür.
Komut toplam kontrollerinin başarısını, toplamla doğrulanan sayısal hücre oranını ve tutmayan kontrolleri listeler.

Bir toplam kontrolü tutmuyorsa sebep her zaman çıkarma hatası değildir. Örnek Vestel raporunda 2024 TRİK tablosunun
USD/EUR/GBP toplamları kalemlerin toplamına eşit değildir; bu, kaynak belgedeki bir tutarsızlıktır.

## Sütun başlıkları ve sayı biçimi

* **Üst başlık + alt başlık:** Üst başlık, altındaki her alt başlığa tek tek yazılır:
  `CARİ DÖNEM (31/03/2026)` → `CARİ DÖNEM (31/03/2026) TP`, `CARİ DÖNEM (31/03/2026) YP`, `CARİ DÖNEM (31/03/2026) Toplam`.
  Üst başlığın altı çiziliyse kapsadığı sütunlar çizginin uzunluğundan belirlenir.
* **Gövdede yeniden başlayan başlık:** Tablonun ortasında ikinci dönem kendi başlığıyla verilirse
  (`1 Temmuz - 30 Eylül 2026 | …`) bu satır da başlık olarak işaretlenir.
* **Bölünmüş başlık:** Birkaç satıra yayılan sütun başlığı tek hücrede birleştirilir.
* **Notlar / Dipnot:** Değer sütununa yakın dursa da ayrı sütun olarak çıkar.
* **Alt alta tablolar:** Başlığı yalnız üsttekinde olan, aynı sütun düzenindeki tabloların alttakine de başlık yazılır.
  Tekrarlanan başlık hücreleri JSON'da `repeated` ile işaretlenir ve güven raporuna girmez.
* **Virgül / nokta:** Tablodaki sayıların belirgin çoğunluğundan farklı ayraç kullanan tek tük sayı çoğunluğa uydurulur.
  Değişiklik sessiz yapılmaz: hücre "otomatik düzeltildi" olarak, eski ve yeni hâliyle güven raporunda görünür.
* **Sayısız listeler:** İçinde tutar olmayan ama sütunları hizalı listeler de tablo sayılır
  (`Bağlı Ortaklıklar | Ülke | Faaliyet konusu`). Yan yana sütunlarda akan düz yazı tablo sayılmaz.

### OCR'a özgü denetimler

* **Atlanan yazılar:** Tesseract tam sayfa okurken bazı blokları (dar bir tutar sütunu, tarih satırı, baştan sona `-`
  olan sütun) hiç döndürmez. Mürekkep olup da okunmamış yerler bulunur ve ayrıca okunur.
* **7 / 1 ayrımı:** `7.769` yerine `7.169` okunması rakamın şeklinden denetlenir. Düzeltme güven raporunda görünür.
* **Ay adları:** Tarih içindeki yanlış okunmuş ay adı düzeltilir (`30 Evlül 2026` → `30 Eylül 2026`).

## Bilinen sınırlar / ipuçları

* OCR hatası hiçbir zaman sıfır değildir: **Güven Raporu** sayfasını ve renkli hücreleri kontrol edin. Dijital
  PDF'lerde `--engine auto` en güvenilir sonucu verir.
* Çok küçük puntolu taramalarda `--dpi 400` deneyin.
* Sayfalara bölünmüş (devam eden) tablolar ayrı tablolar olarak çıkar.
* Başlıksız alt tabloya başlık yalnız **aynı sayfadaki** üst tablodan alınır; sonraki sayfaya devam eden tabloya alınmaz.
* Bir tabloda virgüllü ve noktalı yazımın hangisinin çoğunlukta olduğu belli değilse ayraçlar değiştirilmez.
* Özkaynak değişim tablosunda üst başlıkların altı çizili değilse, "Kar veya Zararda Yeniden Sınıflandırılmayacak /
  Sınıflandırılacak" grup başlıklarının
  hangi sütunları kapsadığı, sayfa çiziminden değil bankaların standart (BDDK) tablo düzeninden belirlenir.
* Yatay (landscape) döndürülmüş sayfalar için otomatik 90° döndürme henüz yok.
* Hücrelerinde çok satırlı metin bulunan, çizgisiz metin ağırlıklı tablolarda (hedef/KPI tabloları) satırlar
  bölünebilir. Sayısal tablolar bundan etkilenmez.
* Özkaynak değişim tablosundaki "Dönem Sonu = Dönem Başı + hareketler" ilişkisi henüz denetlenmiyor.
