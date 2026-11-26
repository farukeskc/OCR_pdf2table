"""Etiket hücrelerinde Türkçe karakter / yazım kontrolü (finansal terim kökleri sözlüğüyle).

* 'techizat' -> 'teçhizat', 'Donen' -> 'Dönen', 'FAALIYET' -> 'FAALİYET': katlanmış (aksansız)
  biçimi bir köke birebir uyan kelimeler otomatik düzeltilir.
* 'Demirbaglar' (kök 'demirbaş' ile 1 harf farklı): düzeltilmez, öneri olarak raporlanır.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

_FOLD = str.maketrans("çşğıöüâîûÇŞĞİÖÜÂÎÛI", "csgiouaiuCSGIOUAIUI")
_WORD = re.compile(r"[A-Za-zÇŞĞİÖÜÂÎÛçşğıöüâîû]+")


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


def fold(s: str) -> str:
    return tr_lower(s).translate(_FOLD)


@lru_cache(maxsize=1)
def stems() -> tuple[list[str], dict[str, str]]:
    path = Path(__file__).parent / "data" / "tr_finans_kokler.txt"
    words = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.extend(line.split())
    uniq = sorted(set(words), key=len, reverse=True)
    folded: dict[str, str] = {}
    for w in uniq:
        folded.setdefault(fold(w), w)
    return uniq, folded


def _restore_case(orig: str, new: str) -> str:
    if orig.isupper():
        return tr_upper(new)
    if orig[:1].isupper():
        return tr_upper(new[:1]) + new[1:]
    return new


def _edit1(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def check_word(word: str) -> tuple[str | None, str | None]:
    """(otomatik düzeltme, öneri) döndürür; kelime doğruysa (None, None)."""
    if len(word) < 3:
        return None, None
    low = tr_lower(word)
    words, folded = stems()
    if any(low.startswith(s) for s in words if len(s) >= 3):
        return None, None
    f = fold(word)
    for s in words:  # uzun kökten kısaya
        fs = fold(s)
        if len(s) >= 4 and f.startswith(fs):
            fixed = s + low[len(s):]
            if fold(fixed) == f:
                return _restore_case(word, fixed), None
    for s in words:
        fs = fold(s)
        if len(s) >= 6 and len(f) >= len(fs) and _edit1(f[:len(fs)], fs):
            return None, _restore_case(word, s + low[len(s):])
    return None, None


def check_label(text: str) -> tuple[str, list[str], str | None]:
    """Etiket metnini kontrol eder: (düzeltilmiş metin, notlar, öneri metni)."""
    notes: list[str] = []
    suggestion = text
    fixed_text = text
    for m in reversed(list(_WORD.finditer(text))):
        w = m.group(0)
        fix, sugg = check_word(w)
        if fix and fix != w:
            fixed_text = fixed_text[:m.start()] + fix + fixed_text[m.end():]
            suggestion = suggestion[:m.start()] + fix + suggestion[m.end():]
            notes.append(f"Türkçe karakter düzeltildi: {w!r} → {fix!r}")
        elif sugg and sugg != w:
            suggestion = suggestion[:m.start()] + sugg + suggestion[m.end():]
            notes.append(f"olası yazım hatası: {w!r} (öneri: {sugg!r})")
    notes.reverse()
    return fixed_text, notes, (suggestion if suggestion != fixed_text else None)
