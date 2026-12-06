# sayd

**Win+H-style speech-to-text for Fedora GNOME Wayland.**

Press **Super+H**, speak, press **Super+H** again — transcribed text appears in whatever window has focus. Powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) running entirely on your machine. No cloud, no subscription.

---

## Features

- **Super+H** hotkey to toggle recording from anywhere
- Local Whisper transcription — fully offline, no data leaves your machine
- Splits speech at natural pauses (not fixed time slices) and carries context between segments, so words and sentences aren't chopped up
- **Custom words**: teach it names and terms (your name, show titles, project names)
- GPU acceleration (CUDA) with automatic CPU fallback — about 0.5 s per segment on a GTX 1650
- Never freezes the desktop: the extension talks to the daemon asynchronously with a 1.5 s timeout
- Top-bar mic indicator with live status (idle / loading / recording)
- Types directly into the focused window via `ydotool`
- Auto-shuts down after inactivity to free GPU memory
- Configurable model, mic device, custom words, colors, and idle timeout via GSettings

---

## Requirements

- Fedora 40+ (tested on Fedora 44)
- GNOME Shell 47–50 on Wayland
- Python 3.10+
- `ydotool` (in the default Fedora repos)

Optional for GPU transcription:
- NVIDIA GPU with CUDA support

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
3. Install `faster-whisper`, `sounddevice`, and `numpy` into the venv, plus the CUDA libraries if an NVIDIA GPU is present
4. Set up `/dev/uinput` access and the `input` group for `ydotool` (skipped if already done, so re-running needs no sudo)
5. Install and enable the GNOME Shell extension

Re-run `./setup.sh` any time to install an updated version.

Then **log out and back in** — Wayland requires a Shell restart to load new extensions.

---

## Usage

| Action | How |
|---|---|
| Start / stop recording | **Super+H** or left-click the mic icon |
| Open settings | Right-click icon → **Settings** |
| Shut down daemon + free GPU | Right-click icon → **Quit & Free GPU** |

**First launch** downloads the Whisper `small.en` model (~250 MB) and loads it — this takes 20–30 seconds. Subsequent launches are fast (model is cached).

### Custom words

Whisper often misspells names. Open **Settings → General → Custom Words** and enter names and terms separated by commas, spelled exactly as you want them typed, then click ✓:

```
Prathamesh Bende, The Mentalist, Kubernetes, PostgreSQL
```

Keep it to a few dozen entries; a very long list can make the model force those words in where they don't belong.

### How dictation is split up

Whisper isn't a streaming model — it transcribes finished clips — so sayd decides where to cut:

1. A segment normally ends when you pause for **0.6 s**; the text is typed about half a second later.
2. If you keep talking, it accepts shorter pauses as the segment grows: **0.3 s** past half the maximum length, **0.18 s** near it. Gaps that long fall between words, not inside them.
3. If there is no pause at all before the **maximum segment length** (default 12 s), it cuts in the middle of the longest quiet stretch of the last 3 s, holds back the last word, and transcribes it with the next segment so it's never split.
4. The last ~200 characters already typed are passed to Whisper as context, so sentences continue naturally across segments.

### Icon states

| Icon | Meaning |
|---|---|
| Dim grey | Daemon not running |
| Yellow (pulsing) | Model loading |
| Solid grey | Idle, ready |
| Red (pulsing) | Recording |

---

## GPU acceleration

The daemon tries CUDA first and falls back to CPU automatically if CUDA is unavailable (configurable via the "Fall back to CPU" setting).

On the GPU the model runs as `int8_float16` (int8 weights, float16 maths). On cards without fast float16, such as the GTX 16xx series, that is about 3× faster than pure float16 with the same accuracy, and it uses about 420 MB of VRAM with `small.en`. Measured on a GTX 1650: about 0.5 s per segment. On CPU (`int8`), expect about 2 s per segment.

`setup.sh` installs the CUDA libraries automatically when it finds an NVIDIA GPU. To add them by hand:

```bash
~/.local/share/sayd/venv/bin/pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

If CUDA suddenly stops working after a system update, reboot: a new NVIDIA driver doesn't take effect until the kernel module is reloaded (`nvidia-smi` reports "Driver/library version mismatch" until then).

---

## Configuration

Settings are stored in GSettings under `org.gnome.shell.extensions.sayd` and written to `~/.config/sayd/config.json` when changed via the extension preferences.

You can also edit `config.json` directly and send `reload-config` to the socket:

```bash
echo "reload-config" | socat - UNIX-CONNECT:~/.local/share/sayd/control.sock
```

| Key | Default | Description |
|---|---|---|
| `model` | `small.en` | Whisper model (`tiny.en`, `base.en`, `small.en`, `medium.en`, `large-v3`) |
| `input_device` | `""` | Mic name substring or numeric index. Empty = system default |
| `vocabulary` | `""` | Comma-separated custom words/names to bias recognition |
| `chunk_seconds` | `12` | Maximum segment length. Speech is transcribed at each pause; this caps a segment when you talk without pausing |
| `idle_timeout` | `900` | Seconds idle before auto-shutdown (0 = never) |
| `cpu_fallback` | `true` | Fall back to CPU if CUDA unavailable |

---

## File layout

```
~/.local/share/sayd/
  sayd-daemon.py        # the daemon
  launch-daemon.sh      # wrapper that sets LD_LIBRARY_PATH for CUDA pip libs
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

`tests/run.sh` plays synthetic speech (needs `espeak-ng`) through the real daemon code and the real Whisper model, with a fake microphone and no typing. It checks segmentation, stop latency, recovery from a microphone failure, and rapid toggling:

```bash
tests/run.sh        # GPU, fails instead of silently falling back to CPU
tests/run.sh cpu    # CPU
```

---

## License

MIT — see [LICENSE](LICENSE).
