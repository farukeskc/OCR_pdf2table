"""Örnek rapor için doğruluk ölçümü: çıkarılan tabloları gerçek değerlerle karşılaştırır.

Kullanım: python tests/evaluate.py cikti/ornek_denetim_raporu_taranmis_tablolar.json samples/ornek_denetim_raporu_gt.json
Aynı karşılaştırmanın görsel hâli: python -m pdf2table.compare <json> --gt <gt>  (kıyas HTML sayfası)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2table.compare import compare  # noqa: E402


def evaluate(pred_path: str, gt_path: str, verbose: bool = True, threshold: float = 90.0) -> dict:
    meta = json.loads(Path(pred_path).read_text(encoding="utf-8"))
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    r = compare(meta, gt, threshold)
    for g in r["missed"]:
        print(f"[KAÇIRILDI] sayfa {g['page']} {g['type']}")
    if verbose:
        for T in r["tables"]:
            for e in T["errors"]:
                print(f"  s{T['pred']['page']} [{e['label'][:25]:25s}] sütun {e['col']}: "
                      f"beklenen {e['expected']!r} bulunan {e['found']!r} skor={e['score']}")
    print(r["metrics"])
    return r["metrics"]


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2])
