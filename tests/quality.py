"""Gerçek değer (GT) dosyası olmayan raporlar için kalite ölçümü.

Dijital PDF'lerde karakterler kesin okunur; hatalar satır/sütun yerleşiminden doğar. Bir değerin yanlış hücreye
düşmesi raporun kendi toplamlarını bozar, bu yüzden toplam kontrolleri (kalem hiyerarşisi, etiketteki formüller,
'Toplam' satır/sütunları) yerleşim doğruluğunun ölçüsü olarak kullanılır.

Kullanım: python tests/quality.py cikti/rapor_tablolar.json [-v]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2table.numbers import parse_number  # noqa: E402


def quality(path: str, verbose: bool = False) -> dict:
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    checks = ok = cells = verified = broken = 0
    failing = []
    for t in meta["tables"]:
        for c in t["checks"]:
            if c["sonuç"] in ("tuttu", "TUTMADI"):
                checks += 1
                ok += c["sonuç"] == "tuttu"
                if c["sonuç"] != "tuttu":
                    failing.append((t["name"], c["açıklama"]))
        for c in t["cells"]:
            if c["col"] == 0 or parse_number(c["text"]) is None:
                continue
            cells += 1
            verified += "toplam kontrolü tuttu" in c["flags"]
            broken += any("TUTMADI" in f or "tutmadı" in f for f in c["flags"])
    res = {"tablo": len(meta["tables"]), "sayısal_hücre": cells,
           "toplam_kontrolü": f"{ok}/{checks}", "kontrol_başarısı": round(ok / checks, 4) if checks else None,
           "toplamla_doğrulanan_hücre": verified, "doğrulanan_oranı": round(verified / cells, 4) if cells else None,
           "tutmayan_toplama_bağlı_hücre": broken}
    if verbose:
        for name, desc in failing:
            print(f"  TUTMADI {name}: {desc}")
    print(res)
    return res


if __name__ == "__main__":
    quality(sys.argv[1], verbose="-v" in sys.argv)
