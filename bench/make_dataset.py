"""
Build the benchmark set -> ~/.cache/sayd-bench/dataset.npz

  clean     : 73 real human LibriSpeech clips (hf-internal-testing/librispeech_asr_dummy)
  noisy     : the same clips with pink-ish noise at 10 dB SNR (laptop mic / fan)
  dictation : 16 dictation-style sentences (numbers, names, tech words) via espeak-ng,
              2 voices. Robotic, so absolute error is pessimistic; useful for relative ranking.
"""
import io, os, subprocess, tempfile, wave
import numpy as np, pyarrow.parquet as pq, soundfile as sf

OUT = os.path.expanduser("~/.cache/sayd-bench")
SR = 16000
rng = np.random.default_rng(0)

def to16k(a, sr):
    if sr == SR: return a.astype(np.float32)
    n = int(len(a) * SR / sr)
    return np.interp(np.arange(n) / SR, np.arange(len(a)) / sr, a).astype(np.float32)

ids, sets, refs, audios = [], [], [], []
rows = pq.read_table(f"{OUT}/librispeech_dummy/clean/validation-00000-of-00001.parquet").to_pylist()
for row in rows:
    a, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    a = to16k(a, sr)
    ids.append(str(row["id"])); sets.append("clean"); refs.append(row["text"]); audios.append(a)
    # pink-ish noise at 10 dB SNR
    w = rng.normal(0, 1, len(a)).astype(np.float32)
    pink = np.cumsum(w); pink -= np.convolve(pink, np.ones(400) / 400, "same"); pink /= pink.std() + 1e-9
    noise = 0.6 * pink + 0.4 * w / w.std()
    p_sig = np.mean(a ** 2); p_n = np.mean(noise ** 2)
    ids.append(str(row["id"]) + "-noisy"); sets.append("noisy"); refs.append(row["text"])
    audios.append((a + noise * np.sqrt(p_sig / (p_n * 10 ** (10 / 10)))).astype(np.float32))

DICT = [
    "Hey Sam, can we move the meeting to Thursday at 3:30 pm? I have a dentist appointment on Wednesday.",
    "The invoice total is $1,249.50, including 18% GST, and it's due on March 15th.",
    "I deployed the new Docker container, but the PostgreSQL connection keeps timing out after thirty seconds.",
    "Their team said they're going to fix it, but there's no way it'll be ready by tomorrow.",
    "Please write a function that takes a list of integers and returns the second largest value.",
    "Honestly, I think the first approach is better because it's simpler, faster, and easier to maintain.",
    "My flight from Mumbai to Dubai leaves at 6 am, so I need to be at the airport by four.",
    "Could you summarize the main points of this article in three short bullet points?",
]
for v in ("en-us", "en-gb"):
    for i, s in enumerate(DICT):
        f = tempfile.mktemp(suffix=".wav")
        subprocess.run(["espeak-ng", "-v", v, "-s", "165", "-w", f, s], check=True)
        w = wave.open(f); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        ids.append(f"dict-{v}-{i}"); sets.append("dictation"); refs.append(s); audios.append(to16k(a, w.getframerate()) * 0.7)
        os.unlink(f)

lens = np.array([len(a) / SR for a in audios])
np.savez_compressed(f"{OUT}/dataset.npz", ids=np.array(ids), sets=np.array(sets), refs=np.array(refs),
                    audio=np.array(audios, dtype=object), allow_pickle=True)
for s in ("clean", "noisy", "dictation"):
    m = np.array(sets) == s
    print(f"{s:10s} {m.sum():3d} clips, {lens[m].sum()/60:.1f} min, {lens[m].min():.1f}-{lens[m].max():.1f} s each")
