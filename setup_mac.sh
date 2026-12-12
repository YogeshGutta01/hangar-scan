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

conda create -y -n hangar python=3.11
conda activate hangar
pip install -r requirements.txt
# Optional: Embree makes raycasting about 10x faster. Skip if it fails to install.
pip install embreex || echo "embreex not available on this Mac - trimesh will use its slower raycaster"
python run.py --check

# Make 'conda' available in new zsh Terminal windows
"$CONDA" init zsh >/dev/null 2>&1 || true
echo
echo "Done. Open a NEW Terminal window, then run:  conda activate hangar"
