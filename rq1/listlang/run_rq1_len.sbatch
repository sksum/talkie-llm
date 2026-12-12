#!/bin/bash
#SBATCH --job-name=rq1_len
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/len_%j.out
#SBATCH --error=logs/len_%j.err

set -eo pipefail

cd /scratch/ml10092/talkie-listlang
source /scratch/ml10092/talkie-programming/.venv/bin/activate

export HF_HOME=/scratch/ml10092/hf_cache
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

MODEL="${1:?Specify vintage or modern}"
shift
if [ "$#" -eq 0 ]; then set -- 0 50 200; fi

case "$MODEL" in
    vintage)
        MD="$HF_HOME/hub/models--xlr8harder--talkie-1930-13b-base-tf/snapshots/7cf020702ef7fd68ac16c85aaea389206ded519e"
        ;;
    modern)
        MD="$HF_HOME/hub/models--xlr8harder--talkie-web-13b-base-tf/snapshots/963f2bba0c3fceacb69f57f671015ca3eb162808"
        ;;
    *)
        echo "Unknown model: $MODEL"
        exit 2
        ;;
esac

ROOT="outputs/len_${SLURM_JOB_ID}/${MODEL}"
mkdir -p "$ROOT"

date
nvidia-smi

python -u scripts/run_rq1_eval.py \
    --check-data \
    --vocab "$MD/vocab.txt" \
    --suite data/len_s0 \
    --manifest "$ROOT/training_manifest.json"

for BUDGET in "$@"; do
    case "$BUDGET" in
        0|50|200|500) ;;
        *) echo "Invalid budget"; exit 2 ;;
    esac

    OUT="$ROOT/b${BUDGET}"
    mkdir -p "$OUT"

    echo "===== $MODEL LEN budget $BUDGET ====="

    AD=""
    if [ "$BUDGET" -ne 0 ]; then
        AD="$OUT/adapter"

        python -u scripts/run_sft.py \
            --model-dir "$MD" \
            --vocab "$MD/vocab.txt" \
            --suite data/len_s0 \
            --budget "$BUDGET" \
            --dialect pythonic \
            --seed 0 \
            --lr 0.0001 \
            --lora-r 16 \
            --bsz 1 \
            --grad-accum 8 \
            --out "$AD"
    fi

    python - "$MD" "$AD" "$OUT" "$BUDGET" <<'PY'
import json
import sys
from pathlib import Path

md, ad, out, budget = sys.argv[1:]
root = Path(out)

base = dict(
    model_dir=md,
    vocab=md + "/vocab.txt",
    adapter=ad or None,
    suite="data/len_s0",
    dialect="pythonic",
    shots=0,
    sft_format=True,
    seed=0,
    batch_size=24,
    max_new_tokens=96,
    temperature=0.0
)

jobs = [
    dict(
        base,
        part=part,
        limit=lim,
        no_atoms=not atoms,
        atoms_limit=100,
        out=str(root / part)
    )
    for part, lim, atoms in [
        ("test_id", 150, False),
        ("test_ood", 300, True)
    ]
]

(root / "jobs.json").write_text(
    json.dumps(jobs, indent=2)
)

(root / "rq1_config.json").write_text(
    json.dumps(dict(
        budget=int(budget),
        eval_precision="BF16",
        decoder="EOS cutoff; preserve token zero; equal-length batches up to 8",
        training_microbatch=1,
        gradient_accumulation=8,
        seed=0
    ), indent=2)
)
PY

    python -u scripts/run_rq1_eval.py \
        --jobs "$OUT/jobs.json"
done

echo "===== LEN RQ1 COMPLETED ====="
date
