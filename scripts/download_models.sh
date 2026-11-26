#!/usr/bin/env bash
# Daha isabetli Tesseract LSTM modellerini (tessdata_best) models/tessdata altına indirir.
# pdf2table bu klasörü otomatik kullanır.
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)/models/tessdata"
mkdir -p "$DIR"
for lang in tur eng osd; do
  repo=tessdata_best; [ "$lang" = osd ] && repo=tessdata
  echo "İndiriliyor: $lang ($repo)"
  curl -fL --retry 3 -o "$DIR/$lang.traineddata" "https://raw.githubusercontent.com/tesseract-ocr/$repo/main/$lang.traineddata"
done
echo "Tamam: $DIR"
