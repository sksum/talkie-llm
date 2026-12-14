#!/bin/bash
# Run one stage for one model on one GPU, after prepare.sbatch has finished.
#   sbatch --account=<your account> scripts/slurm/gpu.sbatch check       talkie-1930
#   sbatch --account=<your account> scripts/slurm/gpu.sbatch feasibility talkie-1930
#   LR=3e-4 sbatch --account=<your account> scripts/slurm/gpu.sbatch sft talkie-1930
#   sbatch --account=<your account> scripts/slurm/gpu.sbatch reference hf:Qwen/Qwen2.5-Coder-7B
# Stages: check, or any GPU stage in scripts/run_experiments.sh. Submit one job per model to run them side by side,
# but never the same stage and model twice at once: both jobs would write to the same files.
#SBATCH --job-name=talkie
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
# Also allow idle GPUs owned by other groups. Such a job may be stopped and queued again; it then
# continues, because finished outputs and finished adapters are kept.
#SBATCH --comment="preemption=yes;requeue=true"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
stage=${1:?give a stage}
model=${2:?give talkie-1930, talkie-web or an hf: model}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Stop here rather than run for hours on the CPU. Test batch size depends on GPU memory.
# BATCH_OVERRIDE=32 sbatch ... forces a smaller test batch (e.g. after running out of memory).
BATCH=${BATCH_OVERRIDE:-}
[ -n "$BATCH" ] || BATCH=$($PY -c "
import torch
assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'
gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(64 if gb > 100 else 32 if gb > 70 else 16)")
export BATCH MODELS=$model
echo "stage $stage, model $model, batch size $BATCH"

if [ "$stage" = check ]; then
  $PY src/smoke_test_model.py --model "$model" --batch-size "$BATCH"
else
  bash scripts/run_experiments.sh "$stage"
fi
