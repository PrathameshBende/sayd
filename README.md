# sayd

**Win+H-style speech-to-text for Fedora GNOME Wayland.**

Press **Super+H**, speak, press **Super+H** again — transcribed text appears in whatever window has focus. Powered by NVIDIA's [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) speech model (on the GPU via [onnxruntime](https://onnxruntime.ai) + [onnx-asr](https://github.com/istupakov/onnx-asr), on the CPU via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)), or [faster-whisper](https://github.com/SYSTRAN/faster-whisper), running entirely on your machine. No cloud, no subscription.

---

## Features

- **Super+H** hotkey to toggle recording from anywhere
- Fully offline transcription — no data leaves your machine
- **Parakeet engine (default)**: roughly half the errors of Whisper small.en (see [bench/RESULTS.md](bench/RESULTS.md)). Runs on an NVIDIA GPU (~0.12 s per segment, leaves the CPU free) and switches to the CPU by itself if the GPU is unavailable; works on machines without a GPU too
- Pinned package versions and pip-installed CUDA: system updates can't break it
- Whisper engine still available, switchable live in Settings
- Splits speech at natural pauses (not fixed time slices) and carries context between segments, so words and sentences aren't chopped up
- **Custom words**: teach it names and terms (your name, show titles, project names)
- Never freezes the desktop: the extension talks to the daemon asynchronously with a 1.5 s timeout
- Top-bar mic indicator with live status (idle / loading / recording)
- Types directly into the focused window via `ydotool`
- Auto-shuts down after inactivity to free memory
- Configurable engine, model, mic device, custom words, colors, and idle timeout via GSettings

---

## Requirements

- Fedora 40+ (tested on Fedora 44)
- GNOME Shell 47–50 on Wayland
- Python 3.10+
- `ydotool` (in the default Fedora repos)

Optional, recommended:
- NVIDIA GPU with 2+ GB VRAM and driver 525 or newer (no CUDA toolkit needed)

---

## Installation

```bash
git clone https://github.com/PrathameshBende/sayd.git
cd sayd
chmod +x setup.sh
./setup.sh
```

The script will:
1. Offer to install missing system packages (`ydotool`, `python3`) via `dnf`
2. Create a Python venv at `~/.local/share/sayd/venv` (reused if it already exists)
3. Install the exact package versions in `requirements.txt` into the venv and download the Parakeet CPU model (~640 MB)
4. If an NVIDIA GPU is present: install `requirements-gpu.txt` (onnxruntime-gpu and the CUDA 12 libraries, ~2.5 GB) and build the 8-bit GPU model (~2.5 GB download, ~1 GB on disk, one time)
5. Set up `/dev/uinput` access and the `input` group for `ydotool` (skipped if already done, so re-running needs no sudo)
6. Install and enable the GNOME Shell extension

Re-run `./setup.sh` any time to install an updated version.

Then **log out and back in** — Wayland requires a Shell restart to load new extensions.

---

## Usage

| Action | How |
|---|---|
| Start / stop recording | **Super+H** or left-click the mic icon |
| Open settings | Right-click icon → **Settings** |
| Shut down daemon + free GPU | Right-click icon → **Quit & Free GPU** |

Loading the model takes 2–3 seconds when you first press Super+H. If `setup.sh` didn't download the Parakeet CPU model, the first launch downloads it (~640 MB). With the Whisper engine, the first launch downloads the chosen Whisper model.

### Engines

Choose under **Settings → General → Transcription Engine**. The change applies within a few seconds; the daemon doesn't need restarting.

| | Parakeet (GPU) — default | Parakeet (CPU only) | Whisper small.en |
|---|---|---|---|
| Runs on | NVIDIA GPU, CPU if unavailable | CPU (6 threads) | NVIDIA GPU, CPU if unavailable |
| Errors on clean / noisy speech | 2.9 % / 3.4 % | 2.9 % / 3.6 % | 5.6 % / 8.3 % |
| Time per segment | ~0.12 s | ~0.4 s | ~0.5 s |
| CPU time per segment | ~0.15 s | ~2.6 s (all cores busy) | — |
| Memory while loaded | ~1.1 GB RAM + ~1.9 GB VRAM | ~1.8 GB RAM | ~0.8 GB RAM + ~0.35 GB VRAM |
| Custom words | spelling correction | spelling correction | prompt hotwords + spelling correction |

Measured on a Ryzen 5 4600H + GTX 1650. [bench/RESULTS.md](bench/RESULTS.md) has all the configurations compared.

### Custom words

Speech models often misspell names. Open **Settings → General → Custom Words** and enter names and terms separated by commas, spelled exactly as you want them typed, then click ✓:

```
Prathamesh Bende, The Mentalist, Kubernetes, PostgreSQL
```

After each segment is transcribed, anything spelled similarly to a custom word is replaced with it: "Pratamish" → "Prathamesh", "poster SQL" → "PostgreSQL", "mental list" → "The Mentalist". A run of ordinary English words needs a near-exact match, so phrases like "pasta mesh" are left alone (checked against `/usr/share/dict/words`). With Whisper, the words are also passed to the model as hotwords, which can rescue names it hears very differently.

Keep it to a few dozen entries.

### How dictation is split up

Parakeet and Whisper transcribe finished clips rather than streaming word by word, so sayd decides where to cut:

1. A segment normally ends when you pause for **0.6 s**; the text is typed about half a second later.
2. If you keep talking, it accepts shorter pauses as the segment grows: **0.3 s** past half the maximum length, **0.18 s** near it. Gaps that long fall between words, not inside them.
3. If there is no pause at all before the **maximum segment length** (default 12 s), it cuts in the middle of the longest quiet stretch of the last 3 s, holds back the last word, and transcribes it with the next segment so it's never split.
4. With Whisper, the last ~200 characters already typed are passed as context. With both engines, a segment that continues a sentence starts in lowercase.

### Icon states

| Icon | Meaning |
|---|---|
| Dim grey | Daemon not running |
| Yellow (pulsing) | Model loading |
| Solid grey | Idle, ready |
| Red (pulsing) | Recording |

---

## GPU and reliability

With the default engine, sayd runs Parakeet on the NVIDIA GPU and keeps the CPU free for everything else:

- **Model**: the official ONNX export of Parakeet TDT 0.6B v2, with its weights stored in 8 bits and all maths done in float32. Every operation runs on the GPU, so it is fast even on cards with weak float16 support like the GTX 16xx. Accuracy is the same as the full model. `setup.sh` builds it once (`build-gpu-model.py`) from a pinned revision of the export.
- **No system CUDA**: CUDA 12 comes from pip packages inside sayd's venv, and every package version is pinned in `requirements.txt` and `requirements-gpu.txt`. A system or package update can't change them. The only thing outside the venv is the NVIDIA driver (525 or newer).
- **Automatic fallback**: before loading, sayd checks that the GPU actually works. If it doesn't, for example after a driver update that hasn't been followed by a reboot, sayd loads the CPU build of the same model, so you get identical text, just with more CPU load. The same happens if the GPU fails mid-dictation, without losing the segment. The GPU is tried again the next time the model loads (after the idle timeout or a restart). The log says which one is in use.
- **VRAM** (~1.9 GB) is released when the daemon shuts down after the idle timeout or via **Quit & Free GPU**.

After a driver update, reboot to get the GPU back (`nvidia-smi` reports "Driver/library version mismatch" until then). sayd keeps working on the CPU meanwhile.

To upgrade packages deliberately, change the versions in the requirements files, re-run `./setup.sh` and run `tests/run.sh`.

The Whisper engine uses the same CUDA libraries (`int8_float16` on the GPU, about 0.5 s per segment on a GTX 1650, ~2 s on the CPU).

---

## Configuration

Settings are stored in GSettings under `org.gnome.shell.extensions.sayd` and written to `~/.config/sayd/config.json` when changed via the extension preferences.

You can also edit `config.json` directly and send `reload-config` to the socket:

```bash
echo "reload-config" | socat - UNIX-CONNECT:~/.local/share/sayd/control.sock
```

| Key | Default | Description |
|---|---|---|
| `engine` | `parakeet` | `parakeet` (GPU, CPU fallback), `parakeet-cpu` or `whisper` |
| `cpu_threads` | `0` | CPU threads for Parakeet / CPU Whisper (0 = auto: physical cores, max 6) |
| `model` | `small.en` | Whisper model (`tiny.en`, `base.en`, `small.en`, `medium.en`, `distil-large-v3.5`, `large-v3-turbo`) |
| `input_device` | `""` | Mic name substring or numeric index. Empty = system default |
| `vocabulary` | `""` | Comma-separated custom words/names to bias recognition |
| `chunk_seconds` | `12` | Maximum segment length. Speech is transcribed at each pause; this caps a segment when you talk without pausing |
| `idle_timeout` | `900` | Seconds idle before auto-shutdown (0 = never) |
| `cpu_fallback` | `true` | Use the CPU if the GPU is unavailable; if `false`, the daemon exits instead |

---

## File layout

```
~/.local/share/sayd/
  sayd-daemon.py        # the daemon
  launch-daemon.sh      # wrapper that sets LD_LIBRARY_PATH for CUDA pip libs
  models/               # Parakeet for CPU (~640 MB) and GPU (~1 GB)
  venv/                 # Python virtualenv
  control.sock          # Unix socket (no log file is written)

~/.config/sayd/
  config.json           # persisted settings

~/.local/share/gnome-shell/extensions/sayd@local/
                        # GNOME Shell extension
```

---

## Uninstall

```bash
gnome-extensions disable sayd@local
rm -rf ~/.local/share/sayd
rm -rf ~/.local/share/gnome-shell/extensions/sayd@local
rm -rf ~/.config/sayd
```

---

## Troubleshooting

**Transcription works but nothing is typed**
- `ydotoold` must be running. It's started automatically by `launch-daemon.sh`; if it's missing, run `sudo dnf install ydotool`.
- Text is typed into whatever window has focus; click into a text field before you finish speaking.

**`libcublas.so.12` not found**
```bash
~/.local/share/sayd/venv/bin/pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

**Extension not appearing after login**
```bash
gnome-extensions enable sayd@local
```

**Names or jargon come out wrong**
Add them under **Settings → Custom Words** (see above).

**Words still get cut off mid-sentence**
Raise **Settings → Audio → Maximum segment length**. Segments still end at your pauses; this only matters when you talk without pausing.

**Check logs**
Logs are not written to disk. Open **Settings → Logs** and press Start to watch them live, or quit sayd from the tray menu and run the daemon in a terminal:
```bash
~/.local/share/sayd/launch-daemon.sh
```

---

## Testing

`tests/run.sh` plays synthetic speech (needs `espeak-ng`) through the real daemon code and the real speech model, with a fake microphone and no typing. It checks segmentation, stop latency, recovery from a microphone failure, and rapid toggling:

```bash
tests/run.sh               # Parakeet on GPU (default); fails instead of falling back to CPU
tests/run.sh parakeet-cpu  # Parakeet on CPU
tests/run.sh whisper       # Whisper on GPU; fails instead of silently falling back to CPU
tests/run.sh whisper-cpu   # Whisper on CPU
```

`bench/` holds the engine comparison: scripts, raw results and [RESULTS.md](bench/RESULTS.md).

---

## License

MIT — see [LICENSE](LICENSE).
