"""Print results.jsonl as a markdown table (latest run per name), sorted by typical-segment latency."""
import json, os
rows = {}
for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")):
    r = json.loads(line); rows[r["name"]] = r
print("| Config | Clean WER % | Noisy WER % | Dictation WER % | Latency, 3–10 s segment (median / p90) | RTF | Load s | VRAM Δ MB |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in sorted(rows.values(), key=lambda r: r["lat_typ_median"] or 9):
    w = r["wer"]
    print(f"| {r['name']} | {w.get('clean','')} | {w.get('noisy','')} | {w.get('dictation','')} | "
          f"{r['lat_typ_median']:.2f} / {r['lat_typ_p90']:.2f} s | {r['rtf']} | {r.get('load_s','')} | {r.get('gpu_delta_mb') or ''} |")
