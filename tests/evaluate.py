"""Örnek rapor için doğruluk ölçümü: çıkarılan tabloları gerçek değerlerle karşılaştırır.

Kullanım: python tests/evaluate.py cikti/ornek_denetim_raporu_taranmis_tablolar.json samples/ornek_denetim_raporu_gt.json
"""
from __future__ import annotations

import difflib
import json
import sys


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def evaluate(pred_path: str, gt_path: str, verbose: bool = True) -> dict:
    pred = json.load(open(pred_path, encoding="utf-8"))["tables"]
    gt = json.load(open(gt_path, encoding="utf-8"))
    used, total_cells, ok_cells, found = set(), 0, 0, 0
    for g in gt:
        cands = [i for i, t in enumerate(pred) if t["page"] == g["page"] and i not in used]
        if not cands:
            print(f"[KAÇIRILDI] sayfa {g['page']} {g['type']}")
            total_cells += sum(len(r) for r in g["cells"][1:])
            continue
        i = cands[0]
        used.add(i)
        found += 1
        rows = pred[i]["rows"]
        # gövde satırlarını etiketle eşleştir
        labels = [norm(r[0]) for r in rows]
        for grow in g["cells"][1:]:
            m = difflib.get_close_matches(norm(grow[0]), labels, n=1, cutoff=0.6)
            prow = rows[labels.index(m[0])] if m else []
            # sütun sayısı farklıysa boş sütunları at
            prow = list(prow) + [""] * max(0, len(grow) - len(prow))
            for j, gc in enumerate(grow):
                total_cells += 1
                pc = prow[j] if j < len(prow) else ""
                if norm(pc) == norm(gc) or (gc == "" and pc == "") or (gc == "-" and pc in ("-", "—", "–")):
                    ok_cells += 1
                elif verbose:
                    print(f"  s{g['page']} [{grow[0][:25]:25s}] sütun {j}: beklenen {gc!r} bulunan {pc!r}")
    extra = len(pred) - len(used)
    res = {"gt_tables": len(gt), "found": found, "extra_tables": extra,
           "cell_accuracy": round(ok_cells / max(1, total_cells), 4), "cells": total_cells}
    print(res)
    return res


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2])
