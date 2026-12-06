"""faster-whisper benchmarks. Usage: run_whisper.py MODEL DEVICE COMPUTE [key=value ...]
e.g.  run_whisper.py small.en cuda int8_float16 beam=1 vad=1"""
import sys, time, gc
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import load_dataset, run, gpu_mem_mb
from faster_whisper import WhisperModel

model_name, device, compute = sys.argv[1:4]
opts = dict(a.split("=", 1) for a in sys.argv[4:])
beam = int(opts.get("beam", 1))
vad = opts.get("vad", "1") == "1"
threads = int(opts.get("threads", 0))
sets = tuple(opts.get("sets", "clean,noisy,dictation").split(","))
tag = opts.get("tag", "")

g0 = gpu_mem_mb()
t0 = time.perf_counter()
m = WhisperModel(model_name, device=device, compute_type=compute, cpu_threads=threads)
load_s = time.perf_counter() - t0

def tr(a):
    segs, _ = m.transcribe(a, language="en", beam_size=beam, vad_filter=vad,
                           vad_parameters=dict(min_silence_duration_ms=300),
                           condition_on_previous_text=False, without_timestamps=True)
    return "".join(s.text for s in segs)

name = f"whisper {model_name} {device} {compute} b{beam}{'' if vad else ' novad'}{f' t{threads}' if threads else ''} {tag}".strip()
r = run(name, tr, load_dataset(sets),
        dict(engine="faster-whisper", model=model_name, device=device, compute=compute, beam=beam,
             vad=vad, threads=threads, load_s=round(load_s, 2), gpu_delta_mb=(gpu_mem_mb() or 0) - (g0 or 0)),
        dump_errors=int(opts.get("errors", 0)))
