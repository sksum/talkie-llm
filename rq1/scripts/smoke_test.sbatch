#!/bin/bash
#SBATCH --job-name=talkie_smoke
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err

set -e

cd /scratch/ml10092/talkie-programming
source .venv/bin/activate

export HF_HOME=/scratch/ml10092/hf_cache
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "========== JOB INFORMATION =========="
date
hostname
nvidia-smi

echo "========== VINTAGE TALKIE =========="
python -u src/inference.py --model vintage

echo "========== MODERN TALKIE =========="
python -u src/inference.py --model modern

echo "========== COMPLETED =========="
date
