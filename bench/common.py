"""Shared helpers: dataset loading, text normalisation, WER, timing, result logging."""
import json, os, re, subprocess, time
import numpy as np

CACHE = os.path.expanduser("~/.cache/sayd-bench")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")
SR = 16000


def load_dataset(sets=("clean", "noisy", "dictation")):
    d = np.load(f"{CACHE}/dataset.npz", allow_pickle=True)
    out = []
    for i, s, r, a in zip(d["ids"], d["sets"], d["refs"], d["audio"]):
        if s in sets:
            out.append(dict(id=str(i), set=str(s), ref=str(r), audio=a.astype(np.float32)))
    return out


# --- normalisation (so "3" == "three", "6am" == "6 am", "it's" == "it's") ---------
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num(n):
    if n < 20: return _ONES[n]
    if n < 100: return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000: return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num(n % 100))
    if n < 1_000_000: return _num(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _num(n % 1000))
    return str(n)


def normalize(t):
    t = t.lower()
    t = re.sub(r"\bmr\.?(?=\s)", "mister", t); t = re.sub(r"\bmrs\.?(?=\s)", "missus", t)
    t = re.sub(r"\bdr\.?(?=\s)", "doctor", t); t = re.sub(r"\bst\.(?=\s)", "saint", t)
    t = t.replace("okay", "ok")
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)            # 1,249 -> 1249
    t = t.replace("%", " percent ").replace("$", " ")
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)        # 15th -> 15
    t = re.sub(r"\b([ap])\.m\.", r"\1m", t)
    t = re.sub(r"(\d)([a-z])", r"\1 \2", t)              # 6am -> 6 am
    t = re.sub(r"(\d)[:.](\d)", r"\1 \2", t)             # 3:30 -> 3 30
    t = re.sub(r"\d+", lambda m: " " + _num(int(m.group())) + " ", t)
    t = t.replace("-", " ")
    t = re.sub(r"[^a-z' ]", " ", t)
    t = re.sub(r"\b(favou?rite|colou?r)\b", lambda m: m.group().replace("ou", "o"), t)
    return t.split()


def edits(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def gpu_mem_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024


def run(name, transcribe, data, meta, warmup=2, dump_errors=0):
    """transcribe(audio) -> text. Logs one JSON line to results.jsonl and prints a summary."""
    for x in data[:warmup]:
        transcribe(x["audio"])
    per = {}
    lat_typ = []   # latency on 3-10 s clips = typical dictation segment
    cpu_typ = []   # CPU-seconds burned (all threads) on those clips
    all_lat, all_audio = 0.0, 0.0
    errs = []
    for x in data:
        t0 = time.perf_counter(); c0 = time.process_time()
        hyp = transcribe(x["audio"])
        dt = time.perf_counter() - t0; dc = time.process_time() - c0
        dur = len(x["audio"]) / SR
        e, n = edits(x["ref"], hyp)
        p = per.setdefault(x["set"], [0, 0])
        p[0] += e; p[1] += n
        all_lat += dt; all_audio += dur
        if 3 <= dur <= 10:
            lat_typ.append(dt); cpu_typ.append(dc)
        if e and len(errs) < dump_errors:
            errs.append((x["ref"], hyp))
    res = dict(name=name, **meta,
               wer={k: round(100 * v[0] / max(v[1], 1), 2) for k, v in per.items()},
               lat_typ_median=round(float(np.median(lat_typ)), 3) if lat_typ else None,
               lat_typ_p90=round(float(np.percentile(lat_typ, 90)), 3) if lat_typ else None,
               rtf=round(all_lat / all_audio, 4),
               cpu_typ_median=round(float(np.median(cpu_typ)), 3) if cpu_typ else None,
               rss_mb=rss_mb(), gpu_mb=gpu_mem_mb(), t=time.strftime("%F %T"))
    with open(RESULTS, "a") as f:
        f.write(json.dumps(res) + "\n")
    w = res["wer"]
    print(f"{name:42s} WER clean {w.get('clean', '-'):>5} noisy {w.get('noisy', '-'):>5} dict {w.get('dictation', '-'):>5} | "
          f"5s-seg median {res['lat_typ_median']}s p90 {res['lat_typ_p90']}s CPU {res['cpu_typ_median']}s | RTF {res['rtf']} | "
          f"RAM {res['rss_mb']}MB GPU {res['gpu_mb']}MB", flush=True)
    for r, h in errs:
        print("    REF:", r, "\n    GOT:", h)
    return res
