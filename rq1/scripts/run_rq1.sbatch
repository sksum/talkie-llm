#!/bin/bash
#SBATCH --job-name=talkie_rq1
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/rq1_%j.out
#SBATCH --error=logs/rq1_%j.err

set -e

cd /scratch/ml10092/talkie-programming
source .venv/bin/activate

export HF_HOME=/scratch/ml10092/hf_cache
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

MODEL="$1"

date
hostname
nvidia-smi

for BUDGET in 0 50 200 500
do
    echo "===== MODEL: $MODEL | BUDGET: $BUDGET ====="

    python -u src/run_rq1.py \
        --model "$MODEL" \
        --budget "$BUDGET" \
        --output "outputs/rq1_${SLURM_JOB_ID}/${MODEL}_${BUDGET}"
done

echo "===== ALL EXPERIMENTS COMPLETED ====="
date
