"""onnx-asr benchmarks (NVIDIA Parakeet / Canary). Usage: run_onnx_asr.py MODEL [quant=int8] [device=cpu|cuda] [threads=N]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import load_dataset, run, gpu_mem_mb
import onnx_asr, onnxruntime as ort

model = sys.argv[1]
opts = dict(a.split("=", 1) for a in sys.argv[2:])
quant = opts.get("quant") or None
device = opts.get("device", "cpu")
threads = int(opts.get("threads", 0))
if device == "cuda":
    ort.preload_dlls()   # load the CUDA/cuDNN libs shipped as pip packages
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
so = ort.SessionOptions()
if threads:
    so.intra_op_num_threads = threads

g0 = gpu_mem_mb()
t0 = time.perf_counter()
m = onnx_asr.load_model(model, opts.get("path"), quantization=quant, providers=providers, sess_options=so)
load_s = time.perf_counter() - t0

def tr(a):
    return m.recognize(a, sample_rate=16000)

name = f"onnx-asr {model} {device}{' ' + quant if quant else ''}{f' t{threads}' if threads else ''}"
run(name, tr, load_dataset(), dict(engine="onnx-asr", model=model, device=device, compute=quant or "fp32",
    threads=threads, load_s=round(load_s, 2), gpu_delta_mb=(gpu_mem_mb() or 0) - (g0 or 0)),
    dump_errors=int(opts.get("errors", 0)))
