"""
Custom-word correction for engines without prompt/hotword support (e.g. Parakeet).

After transcription, any run of 1-3 words that is spelled similarly to a custom
word (letters only, case-insensitive) is replaced with the custom word. Pure
Python (difflib), microseconds per segment.
"""
import re
from difflib import SequenceMatcher

THRESH = 0.72      # similarity needed to replace
REAL_WORDS_THRESH = 0.95  # needed when every word in the span is an ordinary English word
MIN_LEN = 5        # custom words shorter than this are only case-fixed on exact match

try:
    with open("/usr/share/dict/words", encoding="utf-8", errors="ignore") as _f:
        _DICT = {w.strip().lower() for w in _f if w.strip().islower()}
except OSError:
    _DICT = set()


def _is_word(w):
    w = w.lower().replace("'s", "")
    if w in _DICT:
        return True
    for suf, add in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("ly", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2 and (w[: -len(suf)] + add) in _DICT:
            return True
    return False


def _all_real(span_words):
    return bool(_DICT) and all(_is_word(w) for w in span_words if w)


def _key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def fix(text, vocab):
    if not vocab:
        return text
    toks = text.split()
    words = [re.match(r"^(\W*)(.*?)(\W*)$", t).groups() for t in toks]   # (lead, core, trail)
    taken = [False] * len(toks)
    repl = {}   # start index -> (end index, new text)
    for v in sorted(vocab, key=len, reverse=True):
        key, nv = _key(v), len(v.split())
        if not key:
            continue
        best = None
        for n in sorted({max(1, nv - 1), nv, nv + 1}):
            for i in range(0, len(toks) - n + 1):
                if any(taken[i:i + n]):
                    continue
                ck = _key("".join(w[1] for w in words[i:i + n]))
                if not ck or abs(len(ck) - len(key)) > 0.4 * len(key):
                    continue
                r = 1.0 if ck == key else (SequenceMatcher(None, ck, key).ratio() if len(key) >= MIN_LEN else 0)
                need = REAL_WORDS_THRESH if _all_real([w[1] for w in words[i:i + n]]) else THRESH
                if r >= need and (best is None or r > best[0]):
                    best = (r, i, n)
        if best:
            _, i, n = best
            for k in range(i, i + n):
                taken[k] = True
            repl[i] = (i + n, words[i][0] + v + words[i + n - 1][2])
    out, i = [], 0
    while i < len(toks):
        if i in repl:
            j, t = repl[i]; out.append(t); i = j
        else:
            out.append(toks[i]); i += 1
    return " ".join(out)


if __name__ == "__main__":
    V = ["Prathamesh Bende", "The Mentalist", "Kubernetes", "PostgreSQL"]
    for t in ["My name is Grathama Shmand, and I am watching The Mentalist Season 2.",
              "My name is Prathe Mashmand, and I am watching the mental list season 2.",
              "The Kubernetes cluster cannot reach the poster SQL database.",
              "I posted it on the poster board yesterday.",
              "The mentor said the meant list was fine."]:
        print(f"{t}\n  -> {fix(t, V)}")
