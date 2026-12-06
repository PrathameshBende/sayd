#!/usr/bin/env bash
# Run run_whisper.py inside sayd's venv with its CUDA libs on the path.
VENV="$HOME/.local/share/sayd/venv"
PYLIB=$("$VENV/bin/python3" -c 'import site; print(site.getsitepackages()[0])')
for pkg in cublas cudnn cuda_nvrtc cuda_runtime; do
    [ -d "$PYLIB/nvidia/$pkg/lib" ] && LD_LIBRARY_PATH="$PYLIB/nvidia/$pkg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export LD_LIBRARY_PATH HF_HUB_DISABLE_PROGRESS_BARS=1
exec "$VENV/bin/python3" -I "$(dirname "$0")/run_whisper.py" "$@" 2>&1 | grep -vE 'Warning|warn\(|^\s*$|HTTP Request'
