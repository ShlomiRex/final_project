#!/usr/bin/env bash
# Launch the shared Gradio interface for experiments 1–4 on one A100.
# Submit from the project root with: sbatch slurm/gradio_experiments.sh
# Connect from your workstation with: ssh -N -L 7860:<compute-node>:7860 <user>@login8.openu.ac.il
# Then open http://localhost:7860
# Set CONDA_ENV_NAME / CONDA_SH_PATH / GRADIO_PORT before sbatch to override defaults.
#SBATCH --job-name=experiments_gradio
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=slurm/logs/gradio_%j.out
#SBATCH --error=slurm/logs/gradio_%j.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_ROOT"

# Adjust these defaults to the Python environment that contains this project's
# torch, diffusers, transformers, and gradio packages.
CONDA_ENV_NAME="${CONDA_ENV_NAME:-shlomid_conda_12_11_2025}"
CONDA_SH_PATH="${CONDA_SH_PATH:-/prefix/software/Anaconda3/2022.05/etc/profile.d/conda.sh}"
GRADIO_PORT="${GRADIO_PORT:-7860}"

if [[ -f "$CONDA_SH_PATH" ]]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH_PATH"
    conda activate "$CONDA_ENV_NAME"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
    echo "Using active virtualenv: $VIRTUAL_ENV"
else
    echo "Could not find conda setup at $CONDA_SH_PATH and no VIRTUAL_ENV is active." >&2
    echo "Set CONDA_SH_PATH and CONDA_ENV_NAME, or submit from an activated venv." >&2
    exit 1
fi

echo "Job: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Python: $(command -v python) ($(python --version 2>&1))"
echo "Project: $PROJECT_ROOT"
echo "Port: $GRADIO_PORT"
python - <<'PY'
import torch
print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for this Gradio job")
print(f"GPU: {torch.cuda.get_device_name(0)}")
PY

export GRADIO_PORT
exec python -u gradio_experiments.py
