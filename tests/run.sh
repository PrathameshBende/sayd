#!/usr/bin/env bash
# Runs offline_test.py with sayd's venv and the same CUDA library path as launch-daemon.sh.
set -euo pipefail
VENV="$HOME/.local/share/sayd/venv"
PYLIB=$("$VENV/bin/python3" -c 'import site; print(site.getsitepackages()[0])')
for pkg in cuda_runtime cublas cudnn cufft curand cuda_nvrtc nvjitlink; do
    [ -d "$PYLIB/nvidia/$pkg/lib" ] && LD_LIBRARY_PATH="$PYLIB/nvidia/$pkg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export LD_LIBRARY_PATH
exec "$VENV/bin/python3" -I "$(dirname "$0")/offline_test.py" "${1:-parakeet}" 2>&1 | grep -vE '^\S+ \S+ \[INFO\] (Toggle ignored|Processing audio|VAD filter)'
