#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon or Intel). Uses your Anaconda install.
set -e
cd "$(dirname "$0")"

# Find conda even if it is not on PATH
CONDA=""
for c in "$(command -v conda 2>/dev/null)" "$HOME/anaconda3/bin/conda" "$HOME/opt/anaconda3/bin/conda" \
         "$HOME/miniconda3/bin/conda" "/opt/anaconda3/bin/conda" "/opt/homebrew/anaconda3/bin/conda"; do
  if [ -n "$c" ] && [ -x "$c" ]; then CONDA="$c"; break; fi
done
if [ -z "$CONDA" ]; then
  echo "Could not find conda. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html and re-run."
  exit 1
fi
echo "Using conda at $CONDA"
eval "$("$CONDA" shell.bash hook)"

# Open3D on macOS needs Homebrew's libusb
if command -v brew >/dev/null; then brew list libusb >/dev/null 2>&1 || brew install libusb; else echo "Install Homebrew, then: brew install libusb"; fi

conda create -y -n hangar python=3.11
conda activate hangar
pip install -r requirements.txt
python run.py --check

# Make 'conda' available in new zsh Terminal windows
"$CONDA" init zsh >/dev/null 2>&1 || true
echo
echo "Done. Open a NEW Terminal window, then run:  conda activate hangar"
