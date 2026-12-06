"""sherpa-onnx benchmarks. Usage: run_sherpa.py {moonshine-tiny|moonshine-base|zipformer-stream[-fp32]} [threads=N]

For the streaming zipformer, audio is fed in 0.1 s blocks as a mic would; the
reported latency is the time from the end of the audio to the final text
(the "after you stop talking" wait), and RTF is total compute / audio length."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import load_dataset, run, CACHE
import sherpa_onnx

kind = sys.argv[1]
opts = dict(a.split("=", 1) for a in sys.argv[2:])
threads = int(opts.get("threads", 4))
D = f"{CACHE}/sherpa"
t0 = time.perf_counter()

if kind == "parakeet":
    d = f"{D}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    hw = opts.get("hotwords_file", "")
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{d}/encoder.int8.onnx", decoder=f"{d}/decoder.int8.onnx", joiner=f"{d}/joiner.int8.onnx",
        tokens=f"{d}/tokens.txt", num_threads=threads, model_type="nemo_transducer",
        decoding_method=opts.get("decoding", "greedy_search"),
        hotwords_file=hw, hotwords_score=float(opts.get("hotwords_score", 1.5)))

    def tr(a):
        s = rec.create_stream(); s.accept_waveform(16000, a); rec.decode_stream(s)
        return s.result.text
elif kind.startswith("moonshine"):
    d = f"{D}/sherpa-onnx-{kind}-en-int8"
    rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
        preprocessor=f"{d}/preprocess.onnx", encoder=f"{d}/encode.int8.onnx",
        uncached_decoder=f"{d}/uncached_decode.int8.onnx", cached_decoder=f"{d}/cached_decode.int8.onnx",
        tokens=f"{d}/tokens.txt", num_threads=threads)

    def tr(a):
        s = rec.create_stream(); s.accept_waveform(16000, a); rec.decode_stream(s)
        return s.result.text
else:
    d = f"{D}/sherpa-onnx-streaming-zipformer-en-2023-06-26"
    q = "" if kind.endswith("fp32") else ".int8"
    base = "epoch-99-avg-1-chunk-16-left-128"
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=f"{d}/tokens.txt", encoder=f"{d}/encoder-{base}{q}.onnx",
        decoder=f"{d}/decoder-{base}{q}.onnx", joiner=f"{d}/joiner-{base}{q}.onnx",
        num_threads=threads, decoding_method="greedy_search")
    TAILS = []

    def tr(a):
        # Feed in 0.1 s blocks; decode as we go (that compute overlaps speech).
        s = rec.create_stream()
        for i in range(0, len(a), 1600):
            s.accept_waveform(16000, a[i:i + 1600])
            while rec.is_ready(s):
                rec.decode_stream(s)
        t = time.perf_counter()
        s.accept_waveform(16000, np.zeros(8000, np.float32)); s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        if 3 * 16000 <= len(a) <= 10 * 16000:
            TAILS.append(time.perf_counter() - t)
        return rec.get_result(s)

load_s = time.perf_counter() - t0
name = f"sherpa {kind} cpu t{threads}" + (f" {opts['decoding']}" if "decoding" in opts else "")
res = run(name, tr, load_dataset(), dict(engine="sherpa-onnx", model=kind, device="cpu", compute="int8",
          threads=threads, load_s=round(load_s, 2)), dump_errors=int(opts.get("errors", 0)))
if kind.startswith("zipformer"):
    print(f"    streaming: text is final {np.median(TAILS[2:]):.3f}s (median) after the speech ends; "
          f"partial text appears while speaking")
