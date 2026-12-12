#!/bin/bash
#SBATCH --job-name=listlang_smoke
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err

set -euo pipefail

cd /scratch/ml10092/talkie-listlang
source /scratch/ml10092/talkie-programming/.venv/bin/activate

export HF_HOME=/scratch/ml10092/hf_cache
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

VINTAGE="$HF_HOME/hub/models--xlr8harder--talkie-1930-13b-base-tf/snapshots/7cf020702ef7fd68ac16c85aaea389206ded519e"
MODERN="$HF_HOME/hub/models--xlr8harder--talkie-web-13b-base-tf/snapshots/963f2bba0c3fceacb69f57f671015ca3eb162808"

date
nvidia-smi

for MODEL in vintage modern
do
    if [ "$MODEL" = "vintage" ]; then
        MD="$VINTAGE"
    else
        MD="$MODERN"
    fi

    OUT="outputs/smoke_${SLURM_JOB_ID}/${MODEL}"

    echo "===== TRAINING: $MODEL ====="

    python -u scripts/run_sft.py \
        --model-dir "$MD" \
        --vocab "$MD/vocab.txt" \
        --suite data/iid_s0 \
        --budget 8 \
        --epochs 1 \
        --dialect pythonic \
        --seed 0 \
        --bsz 1 \
        --grad-accum 8 \
        --out "$OUT/adapter"

    echo "===== EVALUATING: $MODEL ====="

    python -u scripts/run_icl_eval.py \
        --model-dir "$MD" \
        --vocab "$MD/vocab.txt" \
        --suite data/iid_s0 \
        --part train \
        --dialect pythonic \
        --shots 0 \
        --sft-format \
        --adapter "$OUT/adapter" \
        --limit 4 \
        --no-atoms \
        --batch-size 2 \
        --out "$OUT/eval"
done

echo "===== LISTLANG SMOKE TEST COMPLETED ====="
date
