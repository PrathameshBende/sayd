#!/usr/bin/env python3
"""
sayd-daemon.py - Speech-to-text background daemon for GNOME/Wayland.

Reads config from ~/.config/sayd/config.json (written by the GNOME
extension's preferences page).

Speech-to-text engine: NVIDIA Parakeet TDT 0.6B v2 on the GPU via
onnxruntime-gpu, falling back to the same model on the CPU via sherpa-onnx
(default); Parakeet on CPU only; or faster-whisper. See bench/RESULTS.md for the comparison.

Audio is split into segments at natural pauses (not at fixed intervals). With
Whisper, the tail of the text already typed is passed as a prompt so context
carries across segments. Custom words are applied as Whisper hotwords and, for
both engines, as a spelling correction after transcription.

Protocol (newline-delimited plain text over Unix socket):
  Commands:
    toggle        - start/stop recording
    quit          - shut down, free GPU/CPU
    status        - report current state
    reload-config - reload config from disk without restarting
    log-start     - start streaming log lines to this connection (stays open)
    list-devices  - return JSON array of input device names

  Responses:
    loading / idle / recording / stopping / ok / unknown
"""

import os
import sys
import json
import socket
import socketserver
import threading
import time
import queue
import subprocess
import signal
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import sounddevice as sd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

XDG_DATA_HOME   = Path(os.environ.get("XDG_DATA_HOME",   Path.home() / ".local" / "share"))
XDG_CONFIG_HOME = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))

APP_DIR     = XDG_DATA_HOME   / "sayd"
CONFIG_PATH = XDG_CONFIG_HOME / "sayd" / "config.json"
SOCKET_PATH = APP_DIR / "control.sock"

APP_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULTS = {
    "model":           "small.en",  # Whisper model (engine = whisper)
    "input_device":    "",          # "" = system default
    "chunk_seconds":   12,          # max segment length; segments normally end at pauses
    "engine":          "parakeet",  # "parakeet" (GPU, CPU fallback), "parakeet-cpu" or "whisper"
    "cpu_threads":     0,           # 0 = auto (physical cores, max 6)
    "vocabulary":      "",          # names/terms to bias recognition, e.g. "Prathamesh, The Mentalist"
    "idle_timeout":    900,         # seconds; 0 = never
    "cpu_fallback":    True,        # fall back to CPU if the GPU is unavailable
    "color_idle":      "#ffffff",
    "color_recording": "#ff5050",
    "color_loading":   "#d0a000",
}

_config_lock = threading.Lock()
_config = dict(DEFAULTS)


def load_config():
    global _config
    try:
        with open(CONFIG_PATH) as f:
            data = json.load(f)
        with _config_lock:
            _config = {**DEFAULTS, **data}
    except FileNotFoundError:
        with _config_lock:
            _config = dict(DEFAULTS)
    except Exception as exc:
        log.warning("Failed to load config: %s", exc)


def cfg(key):
    with _config_lock:
        return _config.get(key, DEFAULTS.get(key))


# ---------------------------------------------------------------------------
# Logging — stdout only + live streaming; NO file logging
# ---------------------------------------------------------------------------

class _LiveStreamHandler(logging.Handler):
    """Sends log records to registered streaming sockets."""
    def __init__(self):
        super().__init__()
        self._sinks = []
        self._lock  = threading.Lock()

    def add_sink(self, sock):
        sock.settimeout(0.5)  # a stalled reader must never block logging
        with self._lock:
            self._sinks.append(sock)

    def remove_sink(self, sock):
        with self._lock:
            self._sinks = [s for s in self._sinks if s is not sock]

    def emit(self, record):
        line = self.format(record) + "\n"
        data = line.encode("utf-8", errors="replace")
        with self._lock:
            dead = []
            for s in self._sinks:
                try:
                    s.sendall(data)
                except Exception:
                    dead.append(s)
            for s in dead:
                self._sinks = [x for x in self._sinks if x is not s]


_live_handler = _LiveStreamHandler()
_live_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        _live_handler,
    ],
)
log = logging.getLogger("sayd")


# ---------------------------------------------------------------------------
# Speech-to-text engines
#
# Both engines expose transcribe(audio, context, hotwords, want_words) ->
# (text, words) where words is a list of (start_seconds, word) or None.
# See bench/RESULTS.md for why Parakeet is the default.
# ---------------------------------------------------------------------------

PARAKEET_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
PARAKEET_URL  = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
                 f"{PARAKEET_NAME}.tar.bz2")
MODELS_DIR    = APP_DIR / "models"


def _default_threads():
    # Physical cores, capped at 6 (benchmarked sweet spot); leave headroom on small CPUs.
    return max(1, min(6, (os.cpu_count() or 2) // 2))


class ParakeetEngine:
    """NVIDIA Parakeet TDT 0.6B v2 (int8) on CPU via sherpa-onnx. No CUDA needed."""
    device = "cpu"

    def __init__(self):
        import sherpa_onnx
        d = self._ensure_model()
        threads = int(cfg("cpu_threads") or 0) or _default_threads()
        log.info("Loading Parakeet TDT 0.6B v2 (int8, CPU, %d threads)...", threads)
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            num_threads=threads, model_type="nemo_transducer", decoding_method="greedy_search")
        log.info("Parakeet loaded.")

    @staticmethod
    def _ensure_model():
        d = MODELS_DIR / PARAKEET_NAME
        if (d / "encoder.int8.onnx").exists() and (d / "tokens.txt").exists():
            return d
        import tarfile, tempfile, urllib.request
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        log.info("Downloading Parakeet model (~640 MB, first run only)...")
        with tempfile.TemporaryDirectory(dir=MODELS_DIR) as tmp:
            arc = Path(tmp) / "model.tar.bz2"
            urllib.request.urlretrieve(PARAKEET_URL, arc)
            log.info("Extracting Parakeet model...")
            with tarfile.open(arc, "r:bz2") as tf:
                tf.extractall(tmp, filter="data")
            (Path(tmp) / PARAKEET_NAME).rename(d)
        return d

    def transcribe(self, audio, context, hotwords, want_words):
        s = self.rec.create_stream()
        s.accept_waveform(SAMPLE_RATE, audio)
        self.rec.decode_stream(s)
        r = s.result
        words = None
        if want_words:
            # Tokens that start with a space begin a new word; timings are free.
            words = []
            for tok, ts in zip(r.tokens, r.timestamps):
                if tok.startswith(" ") or not words:
                    words.append([ts, tok.strip()])
                else:
                    words[-1][1] += tok
            words = [(t, w) for t, w in words]
        return r.text.strip(), words


class WhisperEngine:
    """faster-whisper; CUDA (int8_float16) with optional CPU fallback."""

    def __init__(self):
        from faster_whisper import WhisperModel
        name = cfg("model")
        try:
            # int8 weights + float16 activations: ~3x faster than pure float16 on
            # GPUs without fast FP16 (e.g. GTX 16xx), same accuracy, less VRAM.
            log.info("Loading Whisper '%s' on CUDA (int8_float16)...", name)
            self.model = WhisperModel(name, device="cuda", compute_type="int8_float16")
            self.device = "cuda"
        except Exception as exc:
            if not cfg("cpu_fallback"):
                log.error("CUDA load failed and cpu_fallback=false: %s", exc)
                raise
            log.warning("CUDA load failed (%s). Falling back to CPU.", exc)
            self.model = WhisperModel(name, device="cpu", compute_type="int8",
                                      cpu_threads=int(cfg("cpu_threads") or 0) or _default_threads())
            self.device = "cpu"
        log.info("Whisper loaded on %s.", self.device)

    def transcribe(self, audio, context, hotwords, want_words):
        segments, _info = self.model.transcribe(
            audio, language="en", beam_size=1,
            vad_filter=False,          # sayd segments speech itself; the filter clips word edges
            condition_on_previous_text=False,
            initial_prompt=context or None,
            hotwords=hotwords or None,
            without_timestamps=True,
            word_timestamps=want_words,
            no_speech_threshold=0.6,
        )
        kept = [
            seg for seg in segments
            if (getattr(seg, "no_speech_prob", 0) or 0) <= 0.6
            and (getattr(seg, "avg_logprob", 0) or 0) >= -1.0
        ]
        words = [(w.start, w.word.strip()) for seg in kept for w in (seg.words or [])] if want_words else None
        return "".join(seg.text for seg in kept).strip(), words


# The same Parakeet model with 8-bit weights for the GPU, built by setup.sh
# from istupakov/parakeet-tdt-0.6b-v2-onnx. Weights are 8-bit, maths is fp32,
# so every op runs on the GPU (int8/fp16 variants fall back to CPU or break on
# a GTX 16xx). ~1.9 GB VRAM, ~0.12 s per segment, ~0.15 s of CPU time.
PARAKEET_GPU_DIR = MODELS_DIR / "parakeet-tdt-0.6b-v2-w8"


class ParakeetGpuEngine:
    """Parakeet TDT 0.6B v2 on an NVIDIA GPU via onnxruntime-gpu + onnx-asr.
    CUDA comes from pip packages in sayd's venv; only the driver is external."""
    device = "cuda"

    def __init__(self):
        if not (PARAKEET_GPU_DIR / "encoder-model.onnx").exists():
            raise RuntimeError(f"GPU model not found in {PARAKEET_GPU_DIR} (run setup.sh)")
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("onnxruntime-gpu is not installed (run setup.sh)")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()          # load CUDA/cuDNN from the venv's nvidia packages
        # Ask the CUDA runtime first: cheap, and onnxruntime would otherwise
        # quietly load the whole model on the CPU before we could tell.
        import ctypes
        n = ctypes.c_int(0)
        try:
            rc = ctypes.CDLL("libcudart.so.12").cudaGetDeviceCount(ctypes.byref(n))
        except OSError as exc:
            raise RuntimeError(f"CUDA runtime not found ({exc}); run setup.sh")
        if rc != 0 or n.value < 1:
            raise RuntimeError(f"no usable NVIDIA GPU (CUDA error {rc}; "
                               "after a driver update, reboot)")
        import onnx_asr
        so = ort.SessionOptions()
        so.log_severity_level = 3       # hide the harmless "Memcpy nodes added" warning
        cuda = {
            "cudnn_conv_algo_search": "HEURISTIC",       # EXHAUSTIVE re-tunes per clip length
            "arena_extend_strategy": "kSameAsRequested",  # don't over-reserve VRAM
        }
        log.info("Loading Parakeet TDT 0.6B v2 (8-bit weights, GPU)...")
        model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", str(PARAKEET_GPU_DIR),
                                    sess_options=so,
                                    providers=[("CUDAExecutionProvider", cuda)])
        # onnxruntime silently drops to CPU if CUDA can't start (e.g. driver
        # updated without a reboot). That would be slow, so treat it as failure.
        sessions = [v for v in vars(model.asr).values() if isinstance(v, ort.InferenceSession)]
        if not sessions or any("CUDAExecutionProvider" not in x.get_providers() for x in sessions):
            raise RuntimeError("CUDA could not be initialised (driver problem? try rebooting)")
        self.model = model.with_timestamps()
        log.info("Parakeet loaded on GPU.")

    def transcribe(self, audio, context, hotwords, want_words):
        r = self.model.recognize(audio, sample_rate=SAMPLE_RATE)
        words = None
        if want_words:
            # A token starting with a space begins a new word; a bare " "
            # token can come before the word's first letters.
            words, new = [], True
            for tok, ts in zip(r.tokens or [], r.timestamps or []):
                new = new or tok.startswith(" ")
                t = tok.strip()
                if not t:
                    continue
                if new or not words:
                    words.append([ts, t])
                    new = False
                else:
                    words[-1][1] += t
            words = [(t, w) for t, w in words]
        return (r.text or "").strip(), words


class ParakeetAutoEngine:
    """Parakeet on the GPU, falling back to the CPU build of the same model
    (identical text) if the GPU can't be used or fails mid-session. The GPU is
    tried again the next time the model loads (e.g. after the idle timeout)."""

    def __init__(self):
        self.impl = None
        try:
            self.impl = ParakeetGpuEngine()
            self.impl.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "", None, True)
        except Exception as exc:
            self.impl = None
            if not cfg("cpu_fallback"):
                log.error("GPU unavailable and cpu_fallback=false: %s", exc)
                raise
            log.warning("GPU unavailable (%s). Using Parakeet on the CPU instead; "
                        "the GPU will be tried again next time the model loads.", exc)
            self.impl = ParakeetEngine()
        self.device = self.impl.device

    def transcribe(self, audio, context, hotwords, want_words):
        try:
            return self.impl.transcribe(audio, context, hotwords, want_words)
        except Exception:
            if self.device != "cuda" or not cfg("cpu_fallback"):
                raise
            log.exception("GPU transcription failed. Switching to Parakeet on the CPU.")
            self.impl = None
            self.impl = ParakeetEngine()
            self.device = "cpu"
            return self.impl.transcribe(audio, context, hotwords, want_words)


def load_engine():
    engine = cfg("engine") or "parakeet"
    if engine == "whisper":
        return WhisperEngine()
    if engine == "parakeet-cpu":
        return ParakeetEngine()
    return ParakeetAutoEngine()


# ---------------------------------------------------------------------------
# Custom-word correction (bench/vocab_fix.py)
#
# After transcription, a run of 1-3 words spelled similarly to a custom word
# is replaced with it ("Pratamish" -> "Prathamesh", "poster SQL" ->
# "PostgreSQL"). Spans made only of ordinary English words need a near-exact
# match, so "pasta mesh" or "poster board" are left alone.
# ---------------------------------------------------------------------------

_FIX_THRESH = 0.72
_FIX_REAL_WORDS_THRESH = 0.95
_FIX_MIN_LEN = 5
try:
    with open("/usr/share/dict/words", encoding="utf-8", errors="ignore") as _f:
        _DICT = {w.strip().lower() for w in _f if w.strip().islower()}
except OSError:
    _DICT = set()
    _FIX_THRESH = 0.85          # no word list: be stricter everywhere


def _is_word(w):
    w = w.lower().replace("'s", "")
    if w in _DICT:
        return True
    for suf, add in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"),
                     ("ing", ""), ("ing", "e"), ("ly", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2 and (w[: -len(suf)] + add) in _DICT:
            return True
    return False


def _fix_key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def vocab_fix(text, vocab):
    if not vocab or not text:
        return text
    toks = text.split()
    words = [re.match(r"^(\W*)(.*?)(\W*)$", t).groups() for t in toks]   # (lead, core, trail)
    taken = [False] * len(toks)
    repl = {}
    for v in sorted(vocab, key=len, reverse=True):
        key, nv = _fix_key(v), len(v.split())
        if not key:
            continue
        best = None
        for n in sorted({max(1, nv - 1), nv, nv + 1}):
            for i in range(0, len(toks) - n + 1):
                if any(taken[i:i + n]):
                    continue
                span = [w[1] for w in words[i:i + n]]
                ck = _fix_key("".join(span))
                if not ck or abs(len(ck) - len(key)) > 0.4 * len(key):
                    continue
                if ck == key:
                    r = 1.0
                elif len(key) >= _FIX_MIN_LEN:
                    r = SequenceMatcher(None, ck, key).ratio()
                else:
                    continue
                need = _FIX_REAL_WORDS_THRESH if _DICT and all(_is_word(w) for w in span if w) else _FIX_THRESH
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
            j, t = repl[i]
            out.append(t)
            i = j
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def vocab_list():
    return [w.strip() for w in (cfg("vocabulary") or "").split(",") if w.strip()]


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

SAMPLE_RATE = 16000


def _resample(audio, orig_rate, target_rate=SAMPLE_RATE):
    """Fallback only: used when the device refuses to open at 16 kHz."""
    if orig_rate == target_rate or audio.size == 0:
        return audio
    target_len = int(round(audio.shape[0] * target_rate / orig_rate))
    if target_len <= 0:
        return audio[:0]
    orig_x   = np.arange(audio.shape[0]) / orig_rate
    target_x = np.arange(target_len) / target_rate
    return np.interp(target_x, orig_x, audio).astype(np.float32)


def resolve_device():
    name_or_idx = cfg("input_device") or ""
    if not name_or_idx:
        return None
    if str(name_or_idx).isdigit():
        return int(name_or_idx)
    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0 and name_or_idx.lower() in dev["name"].lower():
            log.info("Matched input_device '%s' -> [%d] %s", name_or_idx, idx, dev["name"])
            return idx
    log.warning("input_device '%s' not found; using system default.", name_or_idx)
    return None


def list_input_devices():
    """Return list of (index, name) for all input-capable devices."""
    result = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            result.append({"index": idx, "name": dev["name"]})
    return result


# ---------------------------------------------------------------------------
# Text injection
# ---------------------------------------------------------------------------

def inject_text(text):
    text = text.strip()
    if not text:
        return
    try:
        # Read from stdin: no backslash-escape interpretation, and a short
        # key delay/hold (ydotool's defaults of 12ms + 20ms per key feel sluggish).
        subprocess.run(
            ["ydotool", "type", "--key-delay", "2", "--key-hold", "2", "--file", "-"],
            input=(text + " ").encode("utf-8"), check=True, timeout=30,
        )
    except FileNotFoundError:
        log.error("ydotool not found. Install: sudo dnf install ydotool")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        log.error("ydotool failed: %s", exc)


# ---------------------------------------------------------------------------
# Daemon
# ---------------------------------------------------------------------------

class SaydDaemon:
    STATE_LOADING   = "loading"
    STATE_IDLE      = "idle"
    STATE_RECORDING = "recording"
    STATE_STOPPING  = "stopping"

    def __init__(self):
        self.state       = self.STATE_LOADING
        self._state_lock = threading.Lock()
        self.model       = None
        self.device_used = None
        self.session     = None          # current _Session, if any
        self.last_activity_time = time.time()
        self.shutdown_event     = threading.Event()

    def set_state(self, s):
        with self._state_lock:
            self.state = s
        log.info("State -> %s", s)

    def get_state(self):
        with self._state_lock:
            return self.state

    # -- model ---------------------------------------------------------------

    def start_model_load(self):
        def _load():
            try:
                engine = load_engine()
                # Warm-up pass so the first real dictation doesn't pay for
                # kernel/graph initialisation.
                try:
                    engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "", None, False)
                except Exception:
                    pass
                self.model, self.device_used = engine, engine.device
                self.set_state(self.STATE_IDLE)
                self.last_activity_time = time.time()
            except Exception:
                log.exception("Failed to load model")
                self.shutdown_event.set()
        threading.Thread(target=_load, daemon=True, name="model-loader").start()

    def _engine_key(self):
        return (cfg("engine") or "parakeet", cfg("model") if cfg("engine") == "whisper" else None,
                cfg("cpu_threads"))

    def reload_config(self):
        """Re-read config; if the engine/model changed, reload it once idle."""
        before = self._engine_key()
        load_config()
        if self._engine_key() != before:
            self._reload_engine_pending = True
            self._maybe_reload_engine()

    def _maybe_reload_engine(self):
        with self._state_lock:
            if not getattr(self, "_reload_engine_pending", False) or self.state != self.STATE_IDLE:
                return
            self._reload_engine_pending = False
            self.state = self.STATE_LOADING
        log.info("Engine settings changed; reloading model.")
        self.unload_model()
        self.start_model_load()

    def unload_model(self):
        if self.model is not None:
            log.info("Unloading model...")
            self.model = None
            import gc
            gc.collect()

    # -- recording -----------------------------------------------------------

    def toggle_recording(self):
        """Never blocks: only flips state/flags and starts threads."""
        with self._state_lock:
            prev = self.state
            if prev == self.STATE_RECORDING:
                self.state = self.STATE_STOPPING
            elif prev == self.STATE_IDLE:
                self.state = self.STATE_RECORDING
            else:
                log.info("Toggle ignored in state=%s", prev)
                return
            if prev == self.STATE_IDLE:
                self.session = _Session(self)
            sess = self.session
        log.info("State -> %s", self.get_state())
        if prev == self.STATE_RECORDING:
            sess.stop()
        else:
            sess.start()

    def stop_recording(self):
        """Used during daemon shutdown: abort and wait briefly."""
        sess = self.session
        if sess is not None:
            sess.cancel()
            sess.worker.join(timeout=5)

    def session_finished(self, sess):
        """Called by a session's worker thread once it has fully wound down
        (user stop, mic error, or crash) so the state always returns to idle."""
        with self._state_lock:
            if sess is self.session and self.state in (self.STATE_RECORDING, self.STATE_STOPPING):
                self.state = self.STATE_IDLE
                changed = True
            else:
                changed = False
        if changed:
            log.info("State -> %s", self.STATE_IDLE)
        self.last_activity_time = time.time()
        log.info("Recording stopped.")
        self._maybe_reload_engine()

    # -- shutdown / watchdog -------------------------------------------------

    def request_shutdown(self):
        self.set_state(self.STATE_STOPPING)
        self.stop_recording()
        self.unload_model()
        self.shutdown_event.set()

    def watchdog_loop(self):
        while not self.shutdown_event.is_set():
            time.sleep(5)
            timeout = cfg("idle_timeout")
            if timeout <= 0:
                continue  # never
            if self.get_state() == self.STATE_IDLE:
                idle_for = time.time() - self.last_activity_time
                if idle_for >= timeout:
                    log.info("Idle for %.0fs (limit %.0fs). Auto-shutting down.", idle_for, timeout)
                    self.request_shutdown()
                    break


class _Session:
    """
    One Super+H press-to-press dictation session.

    Threads:
      record - owns the audio stream (opened AND closed only here) and pushes
               raw blocks into this session's private queue.
      worker - splits audio into segments at pauses, transcribes, types text.

    Each session has its own queue and flags, so a slow session can never
    steal audio from, or type into, a newer one.
    """

    FRAME_MS      = 30
    PAUSE_MS      = 600     # silence that ends a segment
    SHORT_GAP_MS  = 180     # accepted pause once a segment is near the limit
    MIN_SPEECH_MS = 250     # ignore blips shorter than this
    PREROLL_MS    = 300     # keep a little audio from before speech starts
    PROMPT_CHARS  = 200     # context carried into the next segment

    def __init__(self, daemon):
        self.d = daemon
        self.q = queue.Queue()
        self.stop_event   = threading.Event()   # finish: transcribe what's left
        self.cancel_event = threading.Event()   # abort: drop everything
        self.rate = SAMPLE_RATE
        self.context = ""
        self.after_hold = False
        self.record = threading.Thread(target=self._record_loop, daemon=True, name="record")
        self.worker = threading.Thread(target=self._worker_loop, daemon=True, name="transcribe")

    def start(self):
        self.record.start()
        self.worker.start()

    def stop(self):
        self.stop_event.set()

    def cancel(self):
        self.cancel_event.set()
        self.stop_event.set()

    # -- audio capture -------------------------------------------------------

    def _record_loop(self):
        q = self.q

        def callback(indata, frames, time_info, status):
            q.put(indata[:, 0].copy())

        stream = None
        try:
            device_idx = resolve_device()
            # Ask for 16 kHz directly: PipeWire/Pulse resample properly and
            # it saves us the work.
            try:
                stream = sd.InputStream(device=device_idx, samplerate=SAMPLE_RATE, channels=1,
                                        dtype="float32", callback=callback)
                self.rate = SAMPLE_RATE
            except Exception:
                info = sd.query_devices(device_idx if device_idx is not None else sd.default.device[0], "input")
                self.rate = int(info["default_samplerate"])
                stream = sd.InputStream(device=device_idx, samplerate=self.rate, channels=1,
                                        dtype="float32", callback=callback)
            stream.start()
            log.info("Recording started (device_idx=%s, rate=%s)", device_idx, self.rate)
            while not self.stop_event.wait(0.05):
                pass
        except Exception as exc:
            log.error("Error in recording stream: %s", exc)
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            q.put(None)  # sentinel

    # -- segmentation + transcription ----------------------------------------

    def _worker_loop(self):
        try:
            self._segment_loop()
        except Exception:
            log.exception("Worker crashed")
        finally:
            self.d.session_finished(self)

    def _segment_loop(self):
        frame_len = SAMPLE_RATE * self.FRAME_MS // 1000
        pause_fr  = self.PAUSE_MS // self.FRAME_MS
        min_sp_fr = self.MIN_SPEECH_MS // self.FRAME_MS
        pre_fr    = self.PREROLL_MS // self.FRAME_MS
        try:
            max_sec = float(cfg("chunk_seconds"))
        except (TypeError, ValueError):
            max_sec = 12.0
        max_sec = min(max(max_sec, 4.0), 28.0)   # Whisper's window is 30 s
        max_fr  = int(max_sec * 1000 / self.FRAME_MS)

        pending  = np.zeros(0, dtype=np.float32)   # samples not yet framed
        frames   = []      # frames of the current segment (incl. pre-roll)
        energies = []
        speech_fr = 0
        silence_run = 0
        in_speech = False
        noise = 0.003      # adaptive noise floor (RMS)

        def flush(carry=False):
            """Transcribe the current segment. With carry=True (hard limit hit
            with no real pause, so the cut may be mid-word) the last word is held back and its audio becomes
            the start of the next segment, so a word split by the cut gets
            transcribed whole, with context."""
            nonlocal frames, energies, speech_fr, silence_run, in_speech
            held = None
            if in_speech and speech_fr >= min_sp_fr:
                held = self._transcribe(np.concatenate(frames), carry)
            frames, energies, speech_fr, silence_run, in_speech = [], [], 0, 0, False
            if held is not None and held.size >= frame_len:
                n = held.size // frame_len
                frames = list(held[: n * frame_len].reshape(n, frame_len))
                energies = [float(np.sqrt(np.mean(f * f))) for f in frames]
                in_speech, speech_fr = True, n

        while True:
            block = self.q.get()
            if self.cancel_event.is_set():
                return
            if block is None:
                break
            if self.rate != SAMPLE_RATE:
                block = _resample(block, self.rate)
            pending = np.concatenate((pending, block))
            n = len(pending) // frame_len
            if n == 0:
                continue
            chunk = pending[: n * frame_len].reshape(n, frame_len)
            pending = pending[n * frame_len:]

            for fr in chunk:
                rms = float(np.sqrt(np.mean(fr * fr)))
                is_speech = rms > max(noise * 3.0, 0.006)
                # Noise floor follows the quietest frames: drops fast, rises
                # very slowly and is capped, so quiet syllables in continuous
                # speech can't drag it up until speech counts as silence.
                if rms < noise:
                    noise = 0.8 * noise + 0.2 * rms
                elif not in_speech and not is_speech:
                    noise = min(noise * 1.01, 0.01)
                frames.append(fr)
                energies.append(rms)

                if not in_speech:
                    if is_speech:
                        in_speech = True
                        speech_fr, silence_run = 1, 0
                    elif len(frames) > pre_fr:
                        frames.pop(0)
                        energies.pop(0)
                    continue

                if is_speech:
                    speech_fr += 1
                    silence_run = 0
                else:
                    silence_run += 1

                # The longer the segment gets, the shorter a pause we accept,
                # so fast continuous talkers still get cut between words
                # instead of hitting the hard limit.
                seg_fr = len(frames)
                if seg_fr < max_fr * 0.5:
                    need = pause_fr                     # 600 ms
                elif seg_fr < max_fr * 0.8:
                    need = pause_fr // 2                # 300 ms
                else:
                    need = self.SHORT_GAP_MS // self.FRAME_MS   # 180 ms
                if silence_run >= need:
                    # A 180+ ms silence is a real gap between words: cheap
                    # path, no hold-back (word timings cost ~0.9 s/segment).
                    flush()
                elif seg_fr >= max_fr:
                    # Hard limit with no usable pause: cut in the middle of
                    # the longest quiet stretch in the last ~3 s. A single
                    # quiet frame is often a consonant inside a word (the
                    # "t" in "Mentalist"); a run of them is a word gap.
                    look = min(100, seg_fr - 1)
                    tail = energies[-look:]
                    thresh = max(noise * 3.0, 0.006, float(np.percentile(tail, 20)))
                    best_len, best_mid, run = 0, None, 0
                    for k, e in enumerate(tail):
                        run = run + 1 if e <= thresh else 0
                        if run > best_len:
                            best_len, best_mid = run, k - run // 2
                    if best_mid is None:
                        best_mid = int(np.argmin(tail))
                    cut = seg_fr - look + best_mid
                    rest_f, rest_e = frames[cut:], energies[cut:]
                    frames, energies = frames[:cut], energies[:cut]
                    flush(carry=True)
                    frames, energies = frames + rest_f, energies + rest_e
                    in_speech, speech_fr, silence_run = True, len(frames), 0

        if pending.size:
            frames.append(pending)
        flush()

    HOLD_MAX_S = 3.0    # never carry more than this much audio forward

    def _transcribe(self, audio, carry=False):
        """Transcribe and type a segment. If carry, hold back the last word
        and return its audio (from just before the word) for the next segment."""
        if self.cancel_event.is_set():
            return None
        engine = self.d.model
        if engine is None:
            return None
        t0 = time.time()
        held = None
        vocab = vocab_list()
        try:
            text, words = engine.transcribe(audio, self.context, ", ".join(vocab), carry)
            if carry and words and len(words) >= 2:
                start = max(0.0, words[-1][0] - 0.05)
                if len(audio) / SAMPLE_RATE - start <= self.HOLD_MAX_S:
                    held = audio[int(start * SAMPLE_RATE):]
                    text = " ".join(w for _, w in words[:-1]).strip()
        except Exception:
            log.exception("Transcription error")
            return None
        text = vocab_fix(text, vocab)
        # Word timings are approximate, so audio held back after a hard cut
        # can include the tail of the previous word; drop it if it repeats.
        if self.after_hold and text:
            first, _, rest = text.partition(" ")
            if _fix_key(first) and _fix_key(first) == _fix_key(self.context.rsplit(" ", 1)[-1]):
                log.info("Dropped repeated word after hold-back: %s", first)
                text = rest
        self.after_hold = held is not None
        # Models capitalise the start of every segment; mid-sentence, lowercase
        # an ordinary word ("...last / Night was" -> "night was"), keep names and "I".
        if text and self.context and self.context.rstrip()[-1:] not in ".?!":
            first, sep, rest = text.partition(" ")
            core = first.rstrip(",.;:!?")
            if core[:1].isupper() and core[1:].islower() and core != "I" and core.lower() in _DICT:
                text = first[:1].lower() + first[1:] + sep + rest
        if not text or self.cancel_event.is_set():
            return held
        # Whisper occasionally just echoes the end of its prompt; drop that.
        if self.context and self.context.endswith(text):
            log.info("Dropped prompt echo: %s", text)
            return held
        log.info("Transcribed (%.1fs audio in %.2fs%s): %s", len(audio) / SAMPLE_RATE,
                 time.time() - t0, ", last word held" if held is not None else "", text)
        inject_text(text)
        self.context = (self.context + " " + text)[-self.PROMPT_CHARS:]
        self.d.last_activity_time = time.time()
        return held


# ---------------------------------------------------------------------------
# Socket server
# ---------------------------------------------------------------------------

class ControlHandler(socketserver.BaseRequestHandler):
    def handle(self):
        daemon = self.server.sayd_daemon
        try:
            self.request.settimeout(2.0)
            data = self.request.recv(4096)
            if not data:
                return
            cmd = data.decode("utf-8", errors="replace").strip().lower()
            log.debug("Command: %s", cmd)

            if cmd == "toggle":
                if daemon.get_state() == daemon.STATE_LOADING:
                    self._respond(daemon.STATE_LOADING)
                    return
                daemon.toggle_recording()   # never blocks
                self._respond(daemon.get_state())

            elif cmd == "quit":
                self._respond("ok")
                threading.Thread(target=daemon.request_shutdown, daemon=True).start()

            elif cmd == "status":
                self._respond(daemon.get_state())

            elif cmd == "reload-config":
                daemon.reload_config()
                self._respond("ok")

            elif cmd == "list-devices":
                self._respond(json.dumps(list_input_devices()))

            elif cmd == "log-start":
                # Keep this connection open and stream log lines to it.
                # Logs are NOT stored anywhere — only live-streamed here.
                self._respond("ok")
                _live_handler.add_sink(self.request)
                try:
                    while True:
                        try:
                            r = self.request.recv(1)
                        except socket.timeout:
                            continue
                        if not r:
                            break
                except Exception:
                    pass
                finally:
                    _live_handler.remove_sink(self.request)

            else:
                self._respond("unknown")
        except Exception:
            log.exception("Error handling command")

    def _respond(self, text):
        try:
            self.request.sendall((text + "\n").encode("utf-8"))
        except Exception:
            pass


class ControlServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True
    daemon_threads      = True

    def __init__(self, path, sayd_daemon):
        self.sayd_daemon = sayd_daemon
        super().__init__(str(path), ControlHandler)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def remove_stale_socket():
    if SOCKET_PATH.exists():
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.5)
            s.connect(str(SOCKET_PATH))
            s.close()
            log.error("Another sayd-daemon instance is running. Exiting.")
            sys.exit(1)
        except (ConnectionRefusedError, FileNotFoundError, socket.timeout, OSError):
            try:
                SOCKET_PATH.unlink()
            except FileNotFoundError:
                pass


def main():
    load_config()
    remove_stale_socket()

    daemon = SaydDaemon()
    server = ControlServer(SOCKET_PATH, daemon)
    threading.Thread(target=server.serve_forever, daemon=True, name="control-server").start()
    log.info("Socket: %s", SOCKET_PATH)

    daemon.start_model_load()
    threading.Thread(target=daemon.watchdog_loop, daemon=True, name="watchdog").start()

    def _sig(signum, _):
        log.info("Signal %s received, shutting down.", signum)
        threading.Thread(target=daemon.request_shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT,  _sig)

    try:
        while not daemon.shutdown_event.is_set():
            time.sleep(0.5)
    finally:
        server.shutdown()
        server.server_close()
        try:
            SOCKET_PATH.unlink()
        except FileNotFoundError:
            pass
        log.info("Daemon exited cleanly.")


if __name__ == "__main__":
    main()
