#!/bin/bash
# Install packages, run the tests, download and convert both models. No GPU: downloading in a
# GPU job would leave the GPU idle, and NYU cancels such jobs.
#   sbatch --account=<your account> scripts/slurm/prepare.sbatch
#SBATCH --job-name=talkie-prepare
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80GB
#SBATCH --time=04:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh

command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install -r requirements.txt
$PY -m pytest -q
$PY src/eval_humaneval.py --check                     # downloads HumanEval; every reference solution must pass
bash scripts/run_experiments.sh baselines
$PY -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-Coder-7B')"
for m in talkie-1930 talkie-web; do
  $PY -c "from talkie_model import load_talkie; load_talkie('$m', 'cpu'); print('$m is ready')"
done
