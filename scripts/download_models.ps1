# Daha isabetli Tesseract LSTM modellerini (tessdata_best) models\tessdata altına indirir.
# pdf2table bu klasörü otomatik kullanır. download_models.sh'in Windows (PowerShell) karşılığı.
#
# Çalıştırma:  powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Windows PowerShell 5.1'de ilerleme çubuğu indirmeyi çok yavaşlatır
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Dir = Join-Path (Split-Path -Parent $PSScriptRoot) 'models\tessdata'
New-Item -ItemType Directory -Force -Path $Dir | Out-Null

foreach ($lang in 'tur', 'eng', 'osd') {
    $repo = if ($lang -eq 'osd') { 'tessdata' } else { 'tessdata_best' }
    $url = "https://raw.githubusercontent.com/tesseract-ocr/$repo/main/$lang.traineddata"
    $out = Join-Path $Dir "$lang.traineddata"
    Write-Host "İndiriliyor: $lang ($repo)"
    for ($try = 1; ; $try++) {
        try {
            Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing
            break
        } catch {
            if ($try -ge 3) { throw }
            Write-Host "  tekrar deneniyor ($try/3): $($_.Exception.Message)"
            Start-Sleep -Seconds 2
        }
    }
}
Write-Host "Tamam: $Dir"
