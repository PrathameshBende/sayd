"""
End-to-end test of sayd-daemon without a microphone or typing.

A fake mic plays two espeak-ng sentences separated by a 1 s pause through the
real daemon code and the real speech model; typed text is captured instead of
sent to ydotool. Custom words are set so the correction step is exercised too.

  tests/run.sh                    # Parakeet on GPU (fails instead of falling back to CPU)
  tests/run.sh parakeet-cpu       # Parakeet on CPU
  tests/run.sh parakeet-fallback  # GPU hidden: Parakeet must fall back to CPU by itself
  tests/run.sh whisper            # Whisper on GPU (fails instead of falling back to CPU)
  tests/run.sh whisper-cpu   # Whisper on CPU
"""
import importlib.util, os, subprocess, sys, tempfile, threading, time, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = sys.argv[1] if len(sys.argv) > 1 else "parakeet"
if MODE == "parakeet-fallback":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""     # what a broken driver looks like to CUDA
spec = importlib.util.spec_from_file_location("sayd", os.path.join(HERE, "..", "sayd-daemon.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def load(p):
    w = wave.open(p); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return m._resample(a, w.getframerate(), 16000) * 0.5

tmp = tempfile.mkdtemp()
S1 = "The quick brown fox jumps over the lazy dog. I am testing whether context carries across segments."
S2 = "Speech recognition should keep the sentence going after a short pause."
for name, text in (("a", S1), ("b", S2)):
    subprocess.run(["espeak-ng", "-v", "en-us", "-s", "160", "-w", f"{tmp}/{name}.wav", text], check=True)
clip = np.concatenate([load(f"{tmp}/a.wav"), np.zeros(16000, np.float32), load(f"{tmp}/b.wav"), np.zeros(8000, np.float32)])
noise = np.random.default_rng(0).normal(0, 0.001, clip.size).astype(np.float32)
clip = clip + noise
SPEED = 4.0
FAIL = {"on": False}

class FakeStream:
    def __init__(self, samplerate, callback, **kw):
        if FAIL["on"]:
            raise RuntimeError("simulated mic failure")
        self.cb, self.run = callback, False
    def start(self):
        self.run = True
        def feed():
            i = 0
            while self.run and i < clip.size:
                blk = clip[i:i + 512]; i += 512
                self.cb(blk.reshape(-1, 1), len(blk), None, None)
                time.sleep(512 / 16000 / SPEED)
            while self.run:   # silence after clip
                self.cb(np.zeros((512, 1), np.float32), 512, None, None); time.sleep(512 / 16000 / SPEED)
        self.t = threading.Thread(target=feed, daemon=True); self.t.start()
    def stop(self): self.run = False; self.t.join()
    def close(self): pass

m.sd.InputStream = FakeStream
typed = []
m.inject_text = lambda t: typed.append(t.strip())
m._config.update(model="small.en", chunk_seconds=12, vocabulary="Speech recognition, Docker")
m._config["engine"] = ("whisper" if MODE.startswith("whisper") else
                       "parakeet-cpu" if MODE == "parakeet-cpu" else "parakeet")
if MODE in ("whisper", "parakeet"):
    m._config["cpu_fallback"] = False   # fail loudly instead of silently using CPU
elif MODE == "whisper-cpu":
    m.WhisperEngine.__init__ = lambda self: (setattr(self, "model", __import__("faster_whisper").WhisperModel(
        "small.en", device="cpu", compute_type="int8")), setattr(self, "device", "cpu"))[0]

d = m.SaydDaemon()
d.start_model_load()
while d.get_state() != "idle":
    if d.shutdown_event.is_set():
        sys.exit("model failed to load")
    time.sleep(0.2)
print("ENGINE:", type(d.model).__name__, "on", d.device_used)
want = {"parakeet": "cuda", "whisper": "cuda", "parakeet-fallback": "cpu"}.get(MODE)
assert want is None or d.device_used == want, f"expected {want}, got {d.device_used}"

# 1. normal session
d.toggle_recording(); assert d.get_state() == "recording"
time.sleep(clip.size / 16000 / SPEED + 2)
t0 = time.time(); d.toggle_recording()
print("state right after stop:", d.get_state(), f"(toggle returned in {time.time()-t0:.3f}s)")
while d.get_state() != "idle": time.sleep(0.05)
print(f"idle {time.time()-t0:.2f}s after stop")
print("TYPED:", typed)

# 2. stop mid-speech, then immediately restart: old session must not type into new one
typed.clear()
d.toggle_recording(); time.sleep(1.0); d.toggle_recording()
print("toggle while stopping ->", d.get_state()); d.toggle_recording(); print("  (ignored, state)", d.get_state())
while d.get_state() != "idle": time.sleep(0.05)
print("mid-speech stop typed:", typed)

# 3. mic failure returns to idle
FAIL["on"] = True
d.toggle_recording(); time.sleep(0.5)
print("after mic failure:", d.get_state())
FAIL["on"] = False

# 4. rapid toggles never block
t0 = time.time()
for _ in range(20): d.toggle_recording()
print(f"20 toggles in {time.time()-t0:.3f}s, state {d.get_state()}")
d.request_shutdown(); print("shutdown ok")
