"""Does custom-word correction damage normal transcripts? Runs Parakeet (sherpa) over the
whole set, applies vocab_fix with a realistic custom-word list, and lists every change."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import load_dataset, edits, CACHE
from vocab_fix import fix
import sherpa_onnx

VOCAB = ["Prathamesh Bende", "The Mentalist", "Kubernetes", "PostgreSQL", "Docker", "GitHub",
         "Fedora", "GNOME", "Wayland", "Claude", "faster-whisper", "Parakeet", "sayd", "Mumbai", "Dubai"]
d = f"{CACHE}/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=f"{d}/encoder.int8.onnx", decoder=f"{d}/decoder.int8.onnx", joiner=f"{d}/joiner.int8.onnx",
    tokens=f"{d}/tokens.txt", num_threads=6, model_type="nemo_transducer")
tot = {}
changes = 0
for x in load_dataset():
    s = rec.create_stream(); s.accept_waveform(16000, x["audio"]); rec.decode_stream(s)
    raw = s.result.text; fixed = fix(raw, VOCAB)
    e0, n = edits(x["ref"], raw); e1, _ = edits(x["ref"], fixed)
    t = tot.setdefault(x["set"], [0, 0, 0]); t[0] += e0; t[1] += e1; t[2] += n
    if raw != fixed:
        changes += 1
        print(f"[{x['set']}] {'BETTER' if e1 < e0 else 'WORSE' if e1 > e0 else 'same'}\n   raw:   {raw}\n   fixed: {fixed}")
for k, (a, b, n) in tot.items():
    print(f"{k:10s} WER raw {100*a/n:.2f}%  with correction {100*b/n:.2f}%")
print("segments changed:", changes)
