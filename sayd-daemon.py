#!/usr/bin/env python3
"""
sayd-daemon.py - Speech-to-text background daemon for GNOME/Wayland.

Reads config from ~/.config/sayd/config.json (written by the GNOME
extension's preferences page).

Audio is split into segments at natural pauses (not at fixed intervals), and
the tail of the text already typed in this session is passed to Whisper as a
prompt, so context carries across segments.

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
    "model":           "small.en",
    "input_device":    "",          # "" = system default
    "chunk_seconds":   12,          # max segment length; segments normally end at pauses
    "vocabulary":      "",          # names/terms to bias recognition, e.g. "Prathamesh, The Mentalist"
    "idle_timeout":    900,         # seconds; 0 = never
    "cpu_fallback":    True,        # fall back to CPU if CUDA unavailable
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
# Model loading
# ---------------------------------------------------------------------------

def load_model():
    from faster_whisper import WhisperModel
    model_name = cfg("model")
    cpu_fallback = cfg("cpu_fallback")

    try:
        # int8 weights + float16 activations: ~3x faster than pure float16 on
        # GPUs without fast FP16 (e.g. GTX 16xx), same accuracy, less VRAM.
        log.info("Loading model '%s' on CUDA (int8_float16)...", model_name)
        model = WhisperModel(model_name, device="cuda", compute_type="int8_float16")
        log.info("Model loaded on CUDA.")
        return model, "cuda"
    except Exception as exc:
        if not cpu_fallback:
            log.error("CUDA load failed and cpu_fallback=false. Exiting: %s", exc)
            raise
        log.warning("CUDA load failed (%s). Falling back to CPU.", exc)

    log.info("Loading model '%s' on CPU (int8)...", model_name)
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    log.info("Model loaded on CPU.")
    return model, "cpu"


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
                self.model, self.device_used = load_model()
                # Warm-up pass so the first real dictation doesn't pay for
                # kernel/graph initialisation.
                try:
                    segs, _ = self.model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")
                    list(segs)
                except Exception:
                    pass
                self.set_state(self.STATE_IDLE)
                self.last_activity_time = time.time()
            except Exception:
                log.exception("Failed to load model")
                self.shutdown_event.set()
        threading.Thread(target=_load, daemon=True, name="model-loader").start()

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
        model = self.d.model
        if model is None:
            return None
        t0 = time.time()
        held = None
        try:
            segments, _info = model.transcribe(
                audio, language="en", beam_size=1,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=300),
                condition_on_previous_text=False,
                initial_prompt=self.context or None,
                hotwords=(cfg("vocabulary") or "").strip() or None,
                without_timestamps=True,
                word_timestamps=carry,
                no_speech_threshold=0.6,
            )
            kept = [
                seg for seg in segments
                if (getattr(seg, "no_speech_prob", 0) or 0) <= 0.6
                and (getattr(seg, "avg_logprob", 0) or 0) >= -1.0
            ]
            if carry:
                words = [w for seg in kept for w in (seg.words or [])]
                if len(words) >= 2:
                    start = max(0.0, words[-1].start - 0.05)
                    if len(audio) / SAMPLE_RATE - start <= self.HOLD_MAX_S:
                        held = audio[int(start * SAMPLE_RATE):]
                        text = "".join(w.word for w in words[:-1]).strip()
                    else:
                        text = "".join(w.word for w in words).strip()
                else:
                    text = "".join(w.word for w in words).strip()
            else:
                text = "".join(seg.text for seg in kept).strip()
        except Exception:
            log.exception("Transcription error")
            return None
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
                load_config()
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
