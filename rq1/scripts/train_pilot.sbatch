#!/bin/bash
#SBATCH --job-name=talkie_train
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -e

cd /scratch/ml10092/talkie-programming
source .venv/bin/activate

export HF_HOME=/scratch/ml10092/hf_cache
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

date
hostname
nvidia-smi

echo "========== VINTAGE TRAINING =========="

python -u src/train_pilot.py \
    --model vintage \
    --output outputs/pilot_${SLURM_JOB_ID}/vintage

echo "========== MODERN TRAINING =========="

python -u src/train_pilot.py \
    --model modern \
    --output outputs/pilot_${SLURM_JOB_ID}/modern

echo "========== TRAINING COMPLETED =========="
date
