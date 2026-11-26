"""Doğruluk kıyas sayfası (tek, kendi içinde bütün bir HTML dosyası).

Her tablonun taranmış görüntüsü ile okunan hücreler yan yana gösterilir; hücre güven skorları, otomatik
düzeltmeler ve toplam kontrolleri işaretlenir. Gerçek değerler (GT) verilirse her gövde hücresi beklenen
değerle karşılaştırılır ve hatalı hücreler beklenen değerle birlikte gösterilir.

Kullanım:
    python -m pdf2table rapor.pdf -o cikti --html                       # çıkarırken üret
    python -m pdf2table rapor.pdf -o cikti --gt rapor_gt.json           # GT ile kıyasla (--html'i açar)
    python -m pdf2table.compare cikti/rapor_tablolar.json --gt rapor_gt.json   # var olan çıktıdan üret

GT biçimi: [{"page": 2, "type": "borderless", "cells": [[başlık...], [satır...], ...]}, ...]
İlk satır başlıktır ve puanlanmaz; gövde satırları ilk sütundaki etikete göre eşleştirilir.
"""
from __future__ import annotations

import argparse
import base64
import difflib
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .confidence import MEDIUM
from .numbers import is_dash, looks_numeric

def norm(s: str) -> str:
    return " ".join((s or "").split()).lower()


def cell_ok(found: str, expected: str) -> bool:
    """Boş hücre ve tireler ('-', '--', '—') sıfır anlamında eşdeğer sayılır."""
    def empty(t: str) -> bool:
        return not t.strip() or is_dash(t)
    return norm(found) == norm(expected) or (empty(expected) and empty(found))


# --------------------------------------------------------------------------- karşılaştırma

def compare(meta: dict, gt: list | None = None, threshold: float = 90.0) -> dict:
    """Çıktı JSON'unu (meta) GT ile karşılaştırır. GT yoksa yalnız tablo listesi döner (metrics=None)."""
    pred = meta["tables"]
    tables = [{"pred": t, "gt": None, "status": {}, "errors": [], "scored": 0, "ok": 0} for t in pred]
    res = {"tables": tables, "missed": [], "has_gt": gt is not None, "threshold": threshold, "metrics": None}
    if gt is None:
        return res

    used: set[int] = set()
    total = ok = found = 0
    stats = {(g, f): 0 for g in (True, False) for f in (True, False)}  # (doğru mu, işaretli mi)
    for g in gt:
        body = g["cells"][1:]
        cands = [i for i, t in enumerate(pred) if t["page"] == g["page"] and i not in used]
        if not cands:
            res["missed"].append(g)
            total += sum(len(r) for r in body)
            continue
        i = cands[0]
        used.add(i)
        found += 1
        T = tables[i]
        T["gt"] = g
        rows = pred[i]["rows"]
        scores = {(c["row"], c["col"]): c.get("score") for c in pred[i]["cells"]}
        labels = [norm(r[0]) for r in rows]
        header = g["cells"][0] if g["cells"] else []
        for grow in body:
            m = difflib.get_close_matches(norm(grow[0]), labels, n=1, cutoff=0.6)
            ri = labels.index(m[0]) if m else None
            prow = list(rows[ri]) if ri is not None else []
            for j, gc in enumerate(grow):
                total += 1
                T["scored"] += 1
                pc = prow[j] if j < len(prow) else ""
                sc = scores.get((ri, j))
                good = cell_ok(pc, gc)
                ok += good
                T["ok"] += good
                if ri is not None and j < len(prow):
                    prev = T["status"].get((ri, j))
                    if prev is None or prev["ok"]:  # aynı hücreye birden çok GT satırı düşerse hata baskın
                        T["status"][(ri, j)] = {"ok": good, "expected": gc}
                if not good:
                    T["errors"].append({"label": grow[0], "col": j, "header": header[j] if j < len(header) else "",
                                        "expected": gc, "found": pc, "score": sc, "row": ri})
                if pc.strip():
                    stats[(good, sc is not None and sc < threshold)] += 1

    wrong = stats[(False, True)] + stats[(False, False)]
    flagged = stats[(False, True)] + stats[(True, True)]
    res["metrics"] = {
        "gt_tables": len(gt), "found": found, "extra_tables": len(pred) - len(used),
        "cell_accuracy": round(ok / max(1, total), 4), "cells": total,
        # Güven skoru başarımı: hatalı hücrelerin ne kadarı raporda (skor < eşik)?
        "wrong_cells": wrong, "wrong_flagged": stats[(False, True)],
        "flag_recall": round(stats[(False, True)] / wrong, 3) if wrong else None,
        "flagged_cells": flagged,
        "flag_precision": round(stats[(False, True)] / flagged, 3) if flagged else None,
    }
    return res


# --------------------------------------------------------------------------- HTML

def _e(s) -> str:
    return html.escape("" if s is None else str(s), quote=True)


def _num(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


def _pct(v: float | None) -> str:
    return "—" if v is None else "%" + _num(v * 100, 1).removesuffix(",0")


def _img_uri(path: Path, max_w: int = 1200) -> str | None:
    """Tablo görüntüsünü küçültülmüş JPEG olarak gömer (PNG'ler MB'larca tutar)."""
    try:
        im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # Windows'ta Türkçe yol
    except OSError:
        return None
    if im is None:
        return None
    h, w = im.shape[:2]
    if w > max_w:
        im = cv2.resize(im, (max_w, round(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def _kind(k: str) -> str:
    return {"bordered": "çizgili", "borderless": "çizgisiz"}.get(k, k)


def _cell_info(c: dict, st: dict | None, threshold: float) -> str:
    lines = [f"Satır {c['row'] + 1}, sütun {c['col'] + 1}"]
    if c.get("score") is not None:
        lvl = "yüksek" if c["score"] >= 90 else ("orta" if c["score"] >= MEDIUM else "düşük")
        lines.append(f"Güven skoru: {_num(c['score'])} ({lvl}){'  · eşik altı' if c['score'] < threshold else ''}")
    if c.get("min_conf") is not None:
        lines.append(f"OCR güveni (en düşük kelime): {_num(c['min_conf'])}")
    if st is not None:
        lines.append("GT: doğru" if st["ok"] else f"GT: HATALI · beklenen “{st['expected']}”")
    if c.get("ocr_text") not in (None, c.get("text")):
        lines.append(f"Ham OCR: “{c['ocr_text']}”")
    if c.get("alt_text") not in (None, c.get("text")):
        lines.append(f"İkinci okuma: “{c['alt_text']}”")
    if c.get("flags"):
        lines.append("Notlar: " + "; ".join(c["flags"]))
    return "\n".join(lines)


def _corrected(c: dict) -> bool:
    return c.get("ocr_text") not in (None, "", c.get("text")) or any("düzelt" in f for f in c.get("flags") or [])


def _table_section(T: dict, base_dir: Path | None, threshold: float, has_gt: bool) -> str:
    t = T["pred"]
    tx0, ty0, tx1, ty1 = t["bbox_px"]
    tw, th = max(1, tx1 - tx0), max(1, ty1 - ty0)

    # birleşik hücreler: her konumun sahibi olan kök hücre
    owner: dict[tuple[int, int], dict] = {}
    roots: dict[tuple[int, int], dict] = {}
    for c in sorted(t["cells"], key=lambda c: (c["row"], c["col"])):
        if (c["row"], c["col"]) in owner:
            continue
        roots[(c["row"], c["col"])] = c
        for dr in range(c.get("row_span") or 1):
            for dc in range(c.get("col_span") or 1):
                owner.setdefault((c["row"] + dr, c["col"] + dc), c)
    key = {pos: f"{c['row']}-{c['col']}" for pos, c in owner.items()}

    status: dict[str, dict] = {}  # kök anahtarı -> GT durumu (hata baskın)
    for pos, st in T["status"].items():
        k = key.get(pos)
        if k and (k not in status or status[k]["ok"]):
            status[k] = st

    def state(c: dict) -> list[str]:
        k = f"{c['row']}-{c['col']}"
        cls = []
        st = status.get(k)
        if st is not None:
            cls.append("ok" if st["ok"] else "bad")
        elif has_gt:
            cls.append("nogt")
        if c.get("score") is not None and c["score"] < threshold:
            cls.append("flag")
        if _corrected(c):
            cls.append("fix")
        return cls

    # tablo ızgarası
    trs = []
    for r in range(t["n_rows"]):
        tds, issue = [], False
        for col in range(t["n_cols"]):
            c = owner.get((r, col))
            if c is None:
                tds.append("<td class='c empty'></td>")
                continue
            if (c["row"], c["col"]) != (r, col):
                continue  # birleşik hücrenin kapsadığı konum
            k = f"{r}-{col}"
            cls = state(c) + (["num"] if looks_numeric(c.get("text") or "") else [])
            issue |= any(x in cls for x in ("bad", "flag", "fix"))
            st = status.get(k)
            span = ""
            if (c.get("row_span") or 1) > 1:
                span += f" rowspan='{c['row_span']}'"
            if (c.get("col_span") or 1) > 1:
                span += f" colspan='{c['col_span']}'"
            txt = c.get("text") or ""
            body = f"<span class='v'>{_e(txt) if txt else '<i class=nil>∅</i>' if st and not st['ok'] else ''}</span>"
            if st and not st["ok"]:
                body += f"<span class='exp'>beklenen: {_e(st['expected']) or '∅'}</span>"
            if c.get("score") is not None:
                body += f"<span class='sc'>{_num(c['score'], 0)}</span>"
            info = _e(_cell_info(c, st, threshold))
            tds.append(f"<td class='c {' '.join(cls)}' data-k='{k}' data-info=\"{info}\" tabindex='0'{span}>{body}</td>")
        trs.append(f"<tr class='{'issue' if issue else ''}'>{''.join(tds)}</tr>")
    grid = f"<div class='gridwrap'><table class='grid'>{''.join(trs)}</table></div>"

    # görüntü ve hücre kutuları
    img_html = ""
    uri = _img_uri(base_dir / Path(t["image"].replace("\\", "/"))) if base_dir and t.get("image") else None
    if uri:
        boxes = []
        for (r, col), c in roots.items():
            if not c.get("bbox"):
                continue
            x0, y0, x1, y1 = c["bbox"]
            style = (f"left:{(x0 - tx0) / tw * 100:.2f}%;top:{(y0 - ty0) / th * 100:.2f}%;"
                     f"width:{(x1 - x0) / tw * 100:.2f}%;height:{(y1 - y0) / th * 100:.2f}%")
            boxes.append(f"<div class='box {' '.join(state(c))}' data-k='{r}-{col}' style='{style}'></div>")
        img_html = (f"<div class='imgcol'><div class='imgwrap'><img loading='lazy' src='{uri}' alt='{_e(t['name'])} taranmış görüntü'>"
                    f"{''.join(boxes)}</div><div class='insp'>Bir hücrenin üzerine gelin: ayrıntılar burada görünür.</div></div>")

    # toplam kontrolleri
    checks = ""
    if t.get("checks"):
        items = []
        for ch in t["checks"]:
            res = ch.get("sonuç", "")
            cls = "pass" if res == "tuttu" else ("fail" if res.upper() == "TUTMADI" else "unk")
            mark = {"pass": "✓", "fail": "✗", "unk": "?"}[cls]
            cells = " ".join(key.get((a, b), f"{a}-{b}") for a, b in ch.get("hücreler", []))
            items.append(f"<li class='{cls}' data-cells='{cells}'><b>{mark}</b> {_e(ch.get('açıklama', ''))}</li>")
        decided = [ch for ch in t["checks"] if ch.get("sonuç") in ("tuttu", "TUTMADI")]
        n_pass = sum(1 for ch in decided if ch.get("sonuç") == "tuttu")
        checks = (f"<details class='checks'><summary>Toplam kontrolleri: {n_pass}/{len(decided)} tuttu</summary>"
                  f"<ul>{''.join(items)}</ul></details>")

    # hata listesi
    errs = ""
    if T["errors"]:
        rows = "".join(
            f"<tr><td>{_e(e['label'])}</td><td>{e['col'] + 1}{(' · ' + _e(e['header'])) if e['header'] else ''}</td>"
            f"<td class='mono'>{_e(e['expected']) or '∅'}</td>"
            f"<td class='mono'>{_e(e['found']) or ('<i>satır bulunamadı</i>' if e['row'] is None else '∅')}</td>"
            f"<td class='mono'>{'—' if e['score'] is None else _num(e['score'], 0)}</td>"
            f"<td>{'evet' if e['score'] is not None and e['score'] < threshold else '<b class=miss>hayır</b>'}</td></tr>"
            for e in T["errors"])
        errs = (f"<details class='errs' open><summary>Hatalı hücreler ({len(T['errors'])})</summary>"
                "<table class='list'><tr><th>Satır etiketi</th><th>Sütun</th><th>Beklenen</th><th>Okunan</th>"
                f"<th>Skor</th><th>Raporda?</th></tr>{rows}</table></details>")

    chips = [f"sayfa {t['page']}", _kind(t["kind"]), f"{t['n_rows']}×{t['n_cols']}"]
    if t.get("score") is not None:
        chips.append(f"tablo skoru {_num(t['score'])}")
    acc = ""
    if T["gt"] is not None:
        a = T["ok"] / max(1, T["scored"])
        acc = (f"<span class='acc {'good' if a == 1 else 'warnc' if a >= .95 else 'badc'}'>"
               f"{_pct(a)} doğru · {T['ok']}/{T['scored']}</span>")
    elif has_gt:
        acc = "<span class='acc badc'>GT'de karşılığı yok (fazla tablo)</span>"
    return (f"<section class='tbl' id='{_e(t['name'])}'><header><h2>{_e(t['name'])}</h2>"
            f"<span class='chips'>{''.join(f'<span>{_e(x)}</span>' for x in chips)}</span>{acc}</header>"
            f"<div class='body {'noimg' if not img_html else ''}'>{img_html}"
            f"<div class='datacol'>{grid}{checks}{errs}</div></div></section>")


def render_html(meta: dict, cmp: dict, base_dir: Path | None = None, gt_name: str | None = None) -> str:
    thr = cmp["threshold"]
    has_gt = cmp["has_gt"]
    tables = cmp["tables"]
    all_cells = [c for T in tables for c in T["pred"]["cells"] if (c.get("text") or "").strip()]
    scored = [c["score"] for c in all_cells if c.get("score") is not None]
    n_flag = sum(1 for s in scored if s < thr)
    n_fix = sum(1 for c in all_cells if _corrected(c))
    checks = [ch for T in tables for ch in T["pred"].get("checks") or [] if ch.get("sonuç") in ("tuttu", "TUTMADI")]
    n_pass = sum(1 for ch in checks if ch.get("sonuç") == "tuttu")

    def tile(label, value, sub="", cls=""):
        return f"<div class='tile {cls}'><div class='lbl'>{label}</div><div class='val'>{value}</div><div class='sub'>{sub}</div></div>"

    tiles = []
    m = cmp["metrics"]
    if m:
        acc = m["cell_accuracy"]
        tiles.append(tile("Hücre doğruluğu", _pct(acc), f"{m['cells']} hücrenin {m['wrong_cells']}'i hatalı"
                          if m["wrong_cells"] else f"{m['cells']} hücrenin tamamı doğru",
                          "good" if acc == 1 else "warnc" if acc >= .95 else "badc"))
        tiles.append(tile("Tablo tespiti", f"{m['found']}/{m['gt_tables']}",
                          f"{m['gt_tables'] - m['found']} kaçırılan · {m['extra_tables']} fazla",
                          "good" if m["found"] == m["gt_tables"] and not m["extra_tables"] else "badc"))
        tiles.append(tile("Hataların yakalanması", _pct(m["flag_recall"]),
                          f"hatalı hücrelerin {m['wrong_flagged']}/{m['wrong_cells']}'i skor &lt; {_num(thr, 0)}"
                          if m["wrong_cells"] else "yakalanacak hata yok"))
        tiles.append(tile("Gereksiz uyarı", str(m["flagged_cells"] - m["wrong_flagged"]),
                          f"{m['flagged_cells']} şüpheli hücreden doğru olanlar"))
    else:
        tiles.append(tile("Tablo", str(len(tables)), f"{len(meta.get('pages') or [])} sayfada"))
        tiles.append(tile("Ortalama hücre skoru", _num(float(np.mean(scored))) if scored else "—",
                          f"{len(all_cells)} dolu hücre"))
        tiles.append(tile("Şüpheli hücre", str(n_flag), f"skor &lt; {_num(thr, 0)}", "warnc" if n_flag else "good"))
        tiles.append(tile("Otomatik düzeltme", str(n_fix), "ikinci okuma / toplam kontrolüyle"))
    if checks:
        tiles.append(tile("Toplam kontrolleri", f"{n_pass}/{len(checks)}", "satır/sütun toplamları tuttu",
                          "good" if n_pass == len(checks) else "warnc"))

    nav = []
    for T in tables:
        t = T["pred"]
        badge = ""
        if T["gt"] is not None:
            a = T["ok"] / max(1, T["scored"])
            badge = f"<b class='{'good' if a == 1 else 'warnc' if a >= .95 else 'badc'}'>{_pct(a)}</b>"
        elif has_gt:
            badge = "<b class='badc'>fazla</b>"
        else:
            nf = sum(1 for c in t["cells"] if c.get("score") is not None and c["score"] < thr)
            badge = f"<b class='{'warnc' if nf else 'good'}'>{nf} şüpheli</b>"
        nav.append(f"<a href='#{_e(t['name'])}'>{_e(t['name'])} <small>s.{t['page']}</small>{badge}</a>")

    missed = ""
    if cmp["missed"]:
        items = "".join(f"<li>Sayfa {g['page']} · {_e(_kind(g.get('type', '')))} · {len(g['cells'])} satır — "
                        f"ilk satır: <i>{_e(' | '.join(x for x in g['cells'][1][:3] if x)) if len(g['cells']) > 1 else ''}</i></li>"
                        for g in cmp["missed"])
        missed = f"<section class='missed'><h2>Kaçırılan tablolar ({len(cmp['missed'])})</h2><ul>{items}</ul></section>"

    legend = ["<span class='lg fix'>otomatik düzeltildi</span>", f"<span class='lg flag'>şüpheli (skor &lt; {_num(thr, 0)})</span>"]
    if has_gt:
        legend = ["<span class='lg ok'>GT ile aynı</span>", "<span class='lg bad'>hatalı</span>",
                  "<span class='lg nogt'>puanlanmadı (başlık / fazla satır)</span>"] + legend
    opts = meta.get("options") or {}
    src = meta.get("source", "")
    sub = " · ".join(x for x in [
        f"GT: {_e(gt_name)}" if gt_name else "GT verilmedi: yalnız güven skorları gösteriliyor",
        f"motor: {_e(opts.get('engine', ''))}", f"{opts.get('dpi', '')} dpi",
        datetime.now().strftime("%d.%m.%Y %H:%M")] if x)

    body = "".join(_table_section(T, base_dir, thr, has_gt) for T in tables) or "<p class='none'>Hiç tablo bulunamadı.</p>"
    return (f"<!doctype html><html lang='tr'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Kıyas · {_e(src)}</title><style>{_CSS}</style></head><body>"
            f"<header class='top'><div><h1>{_e(src)} <span>doğruluk kıyası</span></h1><p>{sub}</p></div>"
            f"<div class='tiles'>{''.join(tiles)}</div></header>"
            f"<div class='bar'><nav>{''.join(nav)}</nav><div class='ctl'>"
            f"<label><input type='checkbox' id='t-issues'> Yalnız sorunlu satırlar</label>"
            f"<label><input type='checkbox' id='t-scores'> Tüm skorlar</label>"
            f"<label><input type='checkbox' id='t-boxes'> Tüm hücre kutuları</label></div>"
            f"<div class='legend'>{''.join(legend)}</div></div>"
            f"<main>{missed}{body}</main><script>{_JS}</script></body></html>")


def write_html(meta: dict, out_path: str | Path, base_dir: str | Path | None = None, gt: list | None = None,
               gt_name: str | None = None, threshold: float = 90.0) -> dict | None:
    """Kıyas sayfasını yazar; GT verildiyse doğruluk ölçülerini döndürür."""
    cmp = compare(meta, gt, threshold)
    out_path = Path(out_path)
    out_path.write_text(render_html(meta, cmp, Path(base_dir) if base_dir else out_path.parent, gt_name),
                        encoding="utf-8")
    return cmp["metrics"]


_CSS = """
:root{--bg:#f6f6f3;--panel:#fff;--ink:#1c1c1a;--muted:#6a6a64;--line:#e3e2dc;--soft:#f0efea;
--ok:#eff8f1;--okc:#1e6b36;--bad:#fde6e3;--badc:#b3261e;--warn:#fff2cc;--warnc:#8a5a00;--fix:#e3edfb;--fixc:#1f4fb8;
--hl:#ff7a00;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color-scheme:light dark}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1d1d1b;--ink:#ecebe6;--muted:#9c9b94;--line:#33322e;
--soft:#262624;--ok:#17241b;--okc:#7fd39a;--bad:#3b1a17;--badc:#ff8f85;--warn:#352a0f;--warnc:#f2c14e;--fix:#16253f;--fixc:#8fb4ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink)}
.top{padding:24px 28px 18px;display:flex;flex-wrap:wrap;gap:18px 32px;align-items:flex-end;justify-content:space-between}
h1{font-size:20px;margin:0 0 4px;font-weight:650}h1 span{color:var(--muted);font-weight:450}
.top p{margin:0;color:var(--muted);font-size:13px}
.tiles{display:flex;flex-wrap:wrap;gap:10px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:150px}
.tile .lbl{font-size:12px;color:var(--muted)}.tile .val{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums}
.tile .sub{font-size:12px;color:var(--muted)}
.tile.good .val,b.good,.acc.good{color:var(--okc)}.tile.warnc .val,b.warnc,.acc.warnc{color:var(--warnc)}
.tile.badc .val,b.badc,.acc.badc{color:var(--badc)}
.bar{position:sticky;top:0;z-index:5;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(6px);
border-block:1px solid var(--line);padding:8px 28px;display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center}
nav{display:flex;flex-wrap:wrap;gap:6px}
nav a{display:inline-flex;gap:6px;align-items:baseline;text-decoration:none;color:var(--ink);background:var(--panel);
border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:13px}
nav a:hover{border-color:var(--muted)}nav small{color:var(--muted)}nav b{font-weight:600;font-size:12px}
.ctl{display:flex;gap:14px;font-size:13px}.ctl label{display:flex;gap:5px;align-items:center;cursor:pointer}
.legend{display:flex;flex-wrap:wrap;gap:6px;font-size:12px;margin-left:auto}
.lg{padding:1px 8px;border-radius:4px;border:1px solid var(--line);background:var(--panel)}
.lg.ok{background:var(--ok)}.lg.bad{background:var(--bad);border-color:var(--badc)}.lg.nogt{background:var(--soft);color:var(--muted)}
.lg.flag{box-shadow:inset 0 0 0 2px var(--warnc)}.lg.fix{box-shadow:inset 3px 0 0 var(--fixc)}
main{padding:20px 28px 60px;display:flex;flex-direction:column;gap:22px}
.tbl,.missed{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;scroll-margin-top:70px}
.tbl>header{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin-bottom:12px}
h2{font-size:16px;margin:0;font-weight:650}
.chips{display:flex;gap:6px;flex-wrap:wrap}.chips span{font-size:12px;color:var(--muted);background:var(--soft);padding:2px 8px;border-radius:4px}
.acc{font-size:13px;font-weight:600;margin-left:auto}
.body{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:18px;align-items:start}
.body.noimg{grid-template-columns:1fr}
@media (max-width:1100px){.body{grid-template-columns:1fr}}
.imgcol{position:sticky;top:64px}
.imgwrap{position:relative;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:#fff}
.imgwrap img{display:block;width:100%;height:auto}
.box{position:absolute;border-radius:2px;pointer-events:auto}
.box.bad{outline:2px solid var(--badc);background:color-mix(in srgb,var(--badc) 14%,transparent)}
.box.flag{outline:2px dashed var(--warnc)}
body.all-boxes .box{outline:1px solid color-mix(in srgb,#1f4fb8 45%,transparent)}
body.all-boxes .box.bad{outline:2px solid var(--badc)}
.box.hl{outline:3px solid var(--hl)!important;background:color-mix(in srgb,var(--hl) 18%,transparent)}
.insp{margin-top:8px;font-size:12.5px;white-space:pre-line;color:var(--muted);background:var(--soft);border-radius:6px;padding:8px 10px;min-height:3.2em}
.gridwrap{overflow:auto;border:1px solid var(--line);border-radius:6px}
table.grid{border-collapse:collapse;width:100%;font-size:13px}
.grid td{border:1px solid var(--line);padding:4px 7px;vertical-align:top;position:relative;min-width:2.5em}
.grid td.num{text-align:right;font-variant-numeric:tabular-nums}
.grid td.ok{background:var(--ok)}.grid td.bad{background:var(--bad);color:var(--badc);box-shadow:inset 0 0 0 1.5px var(--badc)}
.grid td.nogt{background:var(--soft);color:var(--muted)}
.grid td.flag{box-shadow:inset 0 0 0 2px var(--warnc)}.grid td.bad.flag{box-shadow:inset 0 0 0 2px var(--badc)}
.grid td.fix{border-left:3px solid var(--fixc)}
.grid td.hl{outline:3px solid var(--hl);outline-offset:-3px}
.grid td:focus{outline:3px solid var(--hl);outline-offset:-3px}
.v{display:block}.nil{color:var(--badc)}
.exp{display:block;font-size:11.5px;color:var(--ink);opacity:.85}
.sc{display:none;position:absolute;top:1px;left:3px;font-size:10px;color:var(--muted)}
.grid td.flag .sc,body.show-scores .sc{display:block}.grid td.flag .sc{color:var(--warnc);font-weight:600}
.grid td.c:has(.sc){padding-top:13px}
body.only-issues .grid tr:not(.issue){display:none}
details{margin-top:12px}summary{cursor:pointer;font-weight:600;font-size:13px}
.checks ul{margin:6px 0 0;padding:0;list-style:none;font-size:13px}
.checks li{padding:3px 6px;border-radius:4px;cursor:default}.checks li:hover{background:var(--soft)}
.checks li.pass b{color:var(--okc)}.checks li.fail b{color:var(--badc)}.checks li.unk b{color:var(--muted)}
table.list{border-collapse:collapse;width:100%;font-size:13px;margin-top:6px}
.list th,.list td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left}.list th{color:var(--muted);font-weight:500}
.mono{font-variant-numeric:tabular-nums}.miss{color:var(--badc)}
.missed ul{margin:8px 0 0;padding-left:18px}.none{color:var(--muted)}
"""

_JS = """
const tog=(id,cls)=>{const el=document.getElementById(id);el.addEventListener('change',()=>document.body.classList.toggle(cls,el.checked));};
tog('t-issues','only-issues');tog('t-scores','show-scores');tog('t-boxes','all-boxes');
document.querySelectorAll('.tbl').forEach(sec=>{
  const insp=sec.querySelector('.insp'),def=insp&&insp.textContent;
  const mark=(keys,v)=>keys.forEach(k=>sec.querySelectorAll('[data-k="'+k+'"]').forEach(e=>e.classList.toggle('hl',v)));
  const enter=e=>{const el=e.target.closest('[data-k],[data-cells]');if(!el)return;
    mark(el.dataset.cells?el.dataset.cells.split(' '):[el.dataset.k],true);
    if(insp){const td=el.dataset.info?el:sec.querySelector('td[data-k="'+el.dataset.k+'"]');if(td&&td.dataset.info)insp.textContent=td.dataset.info;}};
  const leave=e=>{const el=e.target.closest('[data-k],[data-cells]');if(!el)return;
    mark(el.dataset.cells?el.dataset.cells.split(' '):[el.dataset.k],false);};
  sec.addEventListener('mouseover',enter);sec.addEventListener('mouseout',leave);
  sec.addEventListener('focusin',enter);sec.addEventListener('focusout',leave);
});
"""


# --------------------------------------------------------------------------- komut satırı

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdf2table.compare",
                                 description="Var olan pdf2table çıktısından doğruluk kıyas sayfası (HTML) üretir.")
    ap.add_argument("json", help="pdf2table çıktısı: <ad>_tablolar.json")
    ap.add_argument("--gt", help="Gerçek değerler (GT) JSON dosyası")
    ap.add_argument("-o", "--out", help="HTML dosyası (vars. JSON'un yanında <ad>_kiyas.html)")
    ap.add_argument("--threshold", type=float, help="Şüpheli hücre skor eşiği (vars. çıkarımdaki eşik, yoksa 90)")
    a = ap.parse_args(argv)

    jp = Path(a.json)
    meta = json.loads(jp.read_text(encoding="utf-8"))
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8")) if a.gt else None
    thr = a.threshold if a.threshold is not None else (meta.get("options") or {}).get("report_threshold", 90.0)
    out = Path(a.out) if a.out else jp.with_name(jp.stem.removesuffix("_tablolar") + "_kiyas.html")
    m = write_html(meta, out, jp.parent, gt, Path(a.gt).name if a.gt else None, thr)
    if m:
        print(f"Hücre doğruluğu {_pct(m['cell_accuracy'])} ({m['cells']} hücre, {m['wrong_cells']} hatalı), "
              f"tablo {m['found']}/{m['gt_tables']}")
    print(f"Kıyas sayfası: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
