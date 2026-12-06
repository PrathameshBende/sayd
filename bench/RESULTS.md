# Speech-to-text engine comparison for sayd

Measured 2026-12-06 on the dev laptop: AMD Ryzen 5 4600H (6 cores / 12 threads), 16 GB RAM,
NVIDIA GTX 1650 4 GB, Fedora 44.

## Recommendation

**Switch to NVIDIA Parakeet TDT 0.6B v2 (int8), run with sherpa-onnx on the CPU with 6 threads, and
add a correction step for custom words.**

| | Whisper small.en, GPU (current) | **Parakeet TDT 0.6B v2, CPU** |
|---|---:|---:|
| Word errors, clean speech | 5.6 % | **2.9 %** |
| Word errors, noisy speech | 8.3 % | **3.6 %** |
| Word errors, dictation | 3.2 % | **2.1 %** (1.4 % with custom words) |
| Latency per 3–10 s segment (median) | 0.47 s | **0.39 s** |
| Needs an NVIDIA GPU / CUDA | yes, for this speed (1.9 s on CPU) | **no** |
| Install size | ~460 MB model + 2–3 GB CUDA libs | **~660 MB model**, no CUDA |
| RAM while loaded | ~0.8 GB + ~0.35 GB VRAM | ~1.8 GB, no VRAM |
| Custom words | prompt hotwords (strong) | correction after transcription (good for near-misses) |
| Languages | English | English (v2) |

That's about half the errors, a little faster, and no GPU dependency. Without CUDA, an NVIDIA driver
update can no longer silently push sayd onto a slow CPU fallback. The cost is about 1 GB more RAM
while the model is loaded (sayd unloads it after the idle timeout anyway). Custom words also become
a post-correction step.

**If you stay on Whisper:** keep small.en with int8_float16 on the GPU, but turn off faster-whisper's
`vad_filter`. sayd already does its own speech detection, and the extra filter clips word edges.
Turning it off took clean errors from 5.6 % to 4.9 % at the same speed.

## Parakeet on the GPU (follow-up)

The int8 and fp16 results above were the wrong way to put Parakeet on a GTX 1650. What works is
**8-bit weight-only quantization** (onnxruntime `MatMulNBits`, block size 32, symmetric): the
weights are stored in 8 bits but all maths runs in float32 on the GPU, so nothing falls back to the
CPU. Also required: cuDNN `HEURISTIC` algorithm search (the default `EXHAUSTIVE` re-benchmarks
every new clip length, which made earlier GPU runs look slow) and `kSameAsRequested` memory growth.
"CPU s" is CPU time used per 3–10 s segment, across all cores: how much it slows Firefox down.

| Config | Clean | Noisy | Dictation | Latency median | CPU s / segment | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **Parakeet 8-bit weights, GPU** | 2.87 | 3.39 | 2.14 | **0.13 s** | **0.17** | 1.9 GB |
| Parakeet fp32, GPU | 2.87 | 3.13 | 2.14 | 0.12 s | 0.15 | 3.4 GB |
| Parakeet 4-bit weights, GPU | 2.96 | 3.39 | 1.43 | 0.14 s | 0.18 | 1.6 GB |
| Parakeet int8, sherpa-onnx CPU t6 (current) | 2.87 | 3.57 | 2.14 | 0.37 s | 2.63 | – |
| Parakeet 8-bit weights, CPU t6 | 2.87 | 3.39 | 2.14 | 0.80 s | 5.53 | – |

8-bit on the GPU is 3× faster than the CPU engine and uses **15× less CPU**, with the same
accuracy. fp32 is marginally faster but takes 3.4 of the 4 GB VRAM; 4-bit saves little more memory.
Word timestamps (needed for sayd's hold-back) come from `onnx-asr`'s `with_timestamps()`.

## Method

* **Test set** (`make_dataset.py`), 17.6 minutes in total:
  * **clean**: 73 real human recordings from LibriSpeech (`hf-internal-testing/librispeech_asr_dummy`), 8 min, 1.6–29 s each
  * **noisy**: the same 73 with fan/laptop-like noise at 10 dB SNR
  * **dictation**: 16 dictation-style sentences (times, money, percentages, tech words, contractions)
    spoken by espeak-ng in US and UK voices. The voice is robotic, so absolute errors are pessimistic;
    use this set for ranking only.
* **Word error rate (WER)** after normalisation, so formatting differences don't count as errors
  ("3" = "three", "Mr." = "mister", "6am" = "6 am", punctuation and case ignored).
* **Latency** is the median and 90th percentile of wall-clock transcription time for clips of
  3–10 s, the typical length of a sayd segment, after warm-up. In sayd, the time you actually wait
  is 0.6 s of pause detection plus this number.
* Every config transcribes every clip, greedy decoding unless noted, English only.

## All results

Sorted by latency. Lower is better everywhere. "Load s" includes the first download for some rows.

| Config | Clean WER % | Noisy WER % | Dictation WER % | Latency, 3–10 s segment (median / p90) | RTF | Load s | VRAM Δ MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| whisper tiny.en cuda int8_float16 b1 | 10.78 | 21.39 | 17.5 | 0.11 / 0.12 s | 0.018 | 10.14 | 116 |
| sherpa moonshine-tiny cpu t4 | 9.22 | 16.26 | 26.07 | 0.13 / 0.19 s | 0.0245 | 0.78 |  |
| whisper base.en cuda int8_float16 b1 | 10.61 | 14.87 | 8.57 | 0.18 / 0.19 s | 0.0279 | 18.5 | 148 |
| sherpa moonshine-base cpu t4 | 7.13 | 12.0 | 10.71 | 0.20 / 0.31 s | 0.0395 | 1.34 |  |
| sherpa zipformer-stream cpu t4 ¹ | 5.3 | 8.96 | 62.5 | 0.38 / 0.55 s | 0.0647 | 2.78 |  |
| **sherpa parakeet cpu t6** | **2.87** | **3.57** | **2.14** | **0.39 / 0.57 s** | 0.0695 | 2.69 |  |
| onnx-asr nemo-parakeet-ctc-0.6b cpu int8 | 3.57 | 6.52 | 11.79 | 0.39 / 0.53 s | 0.0684 | 66.51 |  |
| onnx-asr nemo-parakeet-tdt-0.6b-v2 cuda int8 ² | 2.87 | 3.65 | 2.14 | 0.40 / 0.54 s | 0.0672 | 2.77 | 308 |
| sherpa parakeet cpu t4 | 2.87 | 3.57 | 2.14 | 0.42 / 0.62 s | 0.0757 | 2.73 |  |
| whisper distil-small.en cuda int8_float16 b1 | 7.22 | 9.65 | 9.29 | 0.43 / 0.45 s | 0.0667 | 42.81 | 244 |
| whisper small.en cuda int8_float16 b1 novad | 4.87 | 8.17 | 3.21 | 0.46 / 0.49 s | 0.0724 | 1.47 | 354 |
| whisper small.en cuda int8_float16 b1 (current sayd) | 5.57 | 8.26 | 3.21 | 0.47 / 0.49 s | 0.073 | 1.49 | 340 |
| whisper small.en cuda int8 b1 | 5.57 | 8.26 | 3.21 | 0.48 / 0.51 s | 0.074 | 1.79 | 340 |
| whisper small.en cuda int8_float16 b5 | 5.48 | 8.43 | 2.5 | 0.54 / 0.59 s | 0.0854 | 1.53 | 340 |
| onnx-asr nemo-parakeet-tdt-0.6b-v2 cuda fp16 ³ | 322.61 | 322.78 | 2.14 | 0.59 / 0.65 s | 0.107 | 0.96 | 2288 |
| onnx-asr nemo-parakeet-tdt-0.6b-v2 cpu int8 | 2.87 | 3.57 | 2.14 | 0.62 / 0.83 s | 0.1101 | 70.93 |  |
| whisper base.en cpu int8 b1 t6 | 11.39 | 14.87 | 8.57 | 0.72 / 0.76 s | 0.1115 | 0.82 |  |
| onnx-asr nemo-parakeet-tdt-0.6b-v2 cpu fp32 | 2.87 | 3.13 | 2.14 | 0.78 / 1.00 s | 0.1322 | 256.94 |  |
| whisper distil-medium.en cuda int8_float16 b1 | 8.17 | 9.48 | 3.57 | 1.05 / 1.11 s | 0.1629 | 78.92 | 532 |
| whisper medium.en cuda int8_float16 b1 | 5.04 | 6.96 | 0.71 | 1.25 / 1.36 s | 0.1927 | 146.97 | 948 |
| whisper distil-large-v3.5 cuda int8_float16 b1 | 4.52 | 6.09 | 2.5 | 1.77 / 1.80 s | 0.2721 | 146.89 | 1012 |
| whisper large-v3-turbo cuda int8 b1 | 3.74 | 5.13 | 1.43 | 1.79 / 1.81 s | 0.2742 | 4.26 | 1108 |
| whisper large-v3-turbo cuda int8_float16 b1 | 3.74 | 5.13 | 1.43 | 1.79 / 1.81 s | 0.2746 | 158.0 | 1108 |
| whisper small.en cpu int8 b1 t6 | 6.52 | 8.87 | 3.57 | 1.92 / 1.99 s | 0.296 | 1.5 |  |

¹ True word-by-word streaming: text is final 0.04 s after speech ends. It was trained only on
audiobooks, so on dictation it drops whole phrases ("Their team said they're going to fix it…" came
out as "THE INSTANT"), and it outputs no punctuation or capitals. Not usable for dictation.
² The int8 model on the GPU: many operators fall back to the CPU, so there's no gain over CPU-only.
³ fp32 doesn't fit in 4 GB of VRAM. Converted to fp16, it's slower than int8, because the GTX 1650 has
weak float16 maths, and it breaks on clips longer than about 10 s.

## Findings

1. **Parakeet TDT beats every Whisper model on accuracy**, including large-v3-turbo, and does it on
   the CPU in a quarter of turbo's GPU time. It holds up much better in noise (3.6 % vs 8.3 %).
2. **The GPU doesn't help Parakeet on a GTX 1650.** int8 kernels partly fall back to the CPU, and
   float16 is slow on this card. sherpa-onnx on the CPU is the fastest way to run it.
3. **sherpa-onnx runs Parakeet about 40 % faster than onnx-asr** with identical output (0.39 s vs 0.62 s).
   6 threads is the sweet spot (4 threads: 0.42 s).
4. **Whisper: small.en is the only size that fits the latency budget with acceptable accuracy.**
   tiny and base are fast but make about twice the errors. medium, distil-large-v3.5 and turbo are
   more accurate but take 1.25–1.8 s per segment. distil-small and distil-medium were worse than
   small.en here.
5. **Whisper settings:** int8 and int8_float16 are identical on this GPU (both about 3× faster than
   float16). Beam size 5 costs 15 % more time for no real gain. Turning off `vad_filter` improves
   accuracy for free. Whisper on the CPU is 4× slower than on the GPU.
6. **Moonshine** (tiny/base) is very fast and light but makes 2–4× Parakeet's errors.

## Custom words with Parakeet

Parakeet has no prompt input, and sherpa-onnx's hotword biasing had no effect on the NeMo transducer
(the output was identical with and without it). `vocab_fix.py` handles custom words after
transcription instead. A run of 1–3 words that is spelled similarly to a custom word (difflib ratio
0.72 or more) is replaced by it. If every word in that run is an ordinary English word, including
plurals and -ed/-ing forms (checked against `/usr/share/dict/words`), the bar is 0.95 instead.

* It fixes the real misrecognitions from live testing: "Pratamish", "Pratam Vish" → "Prathamesh";
  "Pratamesh Benday" → "Prathamesh Bende"; "Mentorist", "mental list" → "The Mentalist";
  "poster SQL" → "PostgreSQL".
* It leaves real phrases alone: "pasta mesh", "poster board", "gnomes", "dockers", "the meant list".
* Across all 162 test recordings with a 15-entry custom-word list, it changed exactly one segment,
  and that was a fix. Dictation WER went from 2.14 % to 1.43 %, and clean and noisy WER were unchanged.
* Limitation: it can't rescue a name that was heard as something completely different
  (espeak's "Prathamesh Bende" → "Grathama Shmand"). Whisper's prompt hotwords can.

## Re-running

```bash
~/.cache/sayd-bench/venv/bin/python bench/make_dataset.py         # once
bench/fw.sh small.en cuda int8_float16 [beam=5] [vad=0]            # any faster-whisper model
~/.cache/sayd-bench/venv/bin/python bench/run_sherpa.py parakeet threads=6
~/.cache/sayd-bench/venv/bin/python bench/run_onnx_asr.py nemo-parakeet-tdt-0.6b-v2 quant=int8
~/.cache/sayd-bench/venv/bin/python bench/vocab_eval.py            # custom-word safety check
python3 bench/report.py                                            # table from results.jsonl
```

The benchmark venvs, models and dataset live in `~/.cache/sayd-bench` (`venv` for the CPU engines,
`venv-gpu` for onnxruntime-gpu). sherpa models are downloaded from the k2-fsa/sherpa-onnx GitHub
releases into `~/.cache/sayd-bench/sherpa`.
