#!/bin/bash
# Run the experiments in priority order. Each stage can be rerun safely: finished work is skipped.
#   bash scripts/run_experiments.sh baselines       no GPU needed
#   bash scripts/run_experiments.sh feasibility     then: python analyze_results.py, and decide before going on
#   bash scripts/run_experiments.sh tune            choose the fine-tuning learning rate on the dev split
#   bash scripts/run_experiments.sh fewshot | sft | matched | renamed | humaneval | seeds
#   MODELS=hf:Qwen/Qwen2.5-Coder-7B bash scripts/run_experiments.sh reference
# One model only (e.g. one GPU per model):  MODELS=talkie-web bash scripts/run_experiments.sh fewshot
# Bigger test batches on a bigger GPU:      BATCH=64 bash scripts/run_experiments.sh fewshot
# Learning rate chosen by "tune":           LR=3e-4 bash scripts/run_experiments.sh sft
# Second benchmark (LISTLANG), same code, results in results/listlang:
#   bash scripts/run_experiments.sh ll_curve | ll_splits | ll_rq3 | ll_seeds
# Follow-up checks from review (one job per model): bash scripts/run_experiments.sh extra
#   header    header ablation: Python keywords + plain header, renamed keywords + "Python" header (k=8)
#   seeds200  main benchmark, fine-tuned on 200, seeds 1 and 2 (3 seeds at every size)
#   ll_lr     LISTLANG len, fine-tuned on 200 at learning rate 1e-4 (seeds 0-2), results/listlang_lr1e-4
# Seeds 1 and 2 for everything a seed can change (one job per model; Qwen: stage reference_seeds):
#   bash scripts/run_experiments.sh seeds_all
# Fine-tuning: the seed changes LoRA initialisation and batch order. Covering prompts: the seed changes
# which demonstrations are drawn. Zero-shot and fixed prompts (the first k examples) are deterministic
# under greedy decoding, so they have one run by construction.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
MODELS=${MODELS:-"talkie-1930 talkie-web"}
BATCH=${BATCH:-16}
LR=${LR:-1e-4}
PY=${PY:-python}
stage=${1:?give a stage}

if [ "$stage" = baselines ]; then
  $PY src/run_inference.py --model copy --k 2 4 8 --mode covering fixed
  $PY src/run_inference.py --model copy_edit --k 2 4 8 --mode covering fixed
  $PY src/run_inference.py --model copy_edit --k 2 4 8 --mode covering fixed --dialect renamed
  for s in len cdc sco cno aof; do
    $PY src/run_inference.py --model copy_edit --k 8 --benchmark listlang-$s --out-dir results/listlang/raw
  done
  $PY src/run_inference.py --model copy_edit --k 2 4 8 --mode fixed --benchmark listlang-cdc --out-dir results/listlang/raw
  exit
fi

for m in $MODELS; do
  run="$PY src/run_inference.py --model $m --batch-size $BATCH"
  train="$PY src/train_lora.py --model $m --batch-size $BATCH --lr $LR"
  case "$stage" in
    feasibility)  # can it do single operations at all?
      $run --splits single --task answer --k 0 8
      $run --splits single --task echo --k 4
      $run --splits single --k 0 2 4 8
      $run --splits new_combo --limit 50 --k 8 ;;
    tune)  # dev split only, kept apart from the test results
      for lr in 3e-5 1e-4 3e-4; do
        $PY src/train_lora.py --model "$m" --batch-size "$BATCH" --lr $lr --sizes 50 500 \
          --splits dev dev_combo --out-dir results/tune/lr$lr/raw
      done
      for lr in 3e-5 1e-4 3e-4; do
        echo "== learning rate $lr"
        $PY src/analyze_results.py --raw results/tune/lr$lr/raw --out results/tune/lr$lr | grep "$m"
      done ;;
    fewshot) $run --k 0 2 4 8 ;;
    sft)     $train --sizes 50 500 200 ;;
    matched) # RQ3: the same first 2/4/8 training examples, in the prompt or by fine-tuning
      $run --mode fixed --k 2 4 8
      $train --sizes 2 4 8
      $run --mode fixed --k 2 4 8 --dialect renamed
      $train --sizes 2 4 8 --dialect renamed ;;
    renamed) # RQ3: does it survive renamed keywords?
      $run --dialect renamed --k 2 4 8
      $train --dialect renamed --sizes 50 500 ;;
    humaneval) $PY src/eval_humaneval.py --model "$m" --k 0 3 --batch-size "$BATCH" ;;
    reference) # a modern code model, few-shot only, as an upper reference
      $run --k 0 2 4 8
      $run --mode fixed --k 2 4 8
      $run --dialect renamed --mode covering fixed --k 2 4 8
      $PY src/eval_humaneval.py --model "$m" --k 0 3 --batch-size "$BATCH" ;;
    seeds)   $train --sizes 50 500 --seed 1 2 ;;
    ll_curve)  # RQ1 on LISTLANG: zero-shot, then fine-tuned on 50/200/500 (len split)
      $run --benchmark listlang-len --k 0 --out-dir results/listlang/raw
      $train --benchmark listlang-len --sizes 50 200 500 --out-dir results/listlang/raw ;;
    ll_splits) # RQ2 on LISTLANG: every composition split, 8 examples in the prompt vs fine-tuned on 500
      $run --benchmark listlang-len --k 8 --out-dir results/listlang/raw
      for s in cdc sco cno aof; do
        $run --benchmark listlang-$s --k 8 --out-dir results/listlang/raw
        $train --benchmark listlang-$s --sizes 500 --out-dir results/listlang/raw
      done ;;
    ll_rq3)    # RQ3 on LISTLANG (cdc): the same first 2/4/8 examples, in the prompt or by fine-tuning
      for d in python renamed; do
        $run --benchmark listlang-cdc --mode fixed --k 2 4 8 --dialect $d --out-dir results/listlang/raw
        $train --benchmark listlang-cdc --sizes 2 4 8 --dialect $d --out-dir results/listlang/raw
      done ;;
    ll_seeds)  $train --benchmark listlang-len --sizes 50 200 --seed 1 2 --out-dir results/listlang/raw ;;
    header)    $run --k 8 --mode covering fixed --dialect python-plainheader renamed-pyheader ;;
    seeds200)  $PY src/train_lora.py --model "$m" --batch-size "$BATCH" --lr 3e-4 --sizes 200 --seed 1 2 ;;
    ll_lr)     $PY src/train_lora.py --model "$m" --batch-size "$BATCH" --lr 1e-4 --benchmark listlang-len \
                 --sizes 200 --seed 0 1 2 --out-dir results/listlang_lr1e-4/raw ;;
    extra)     MODELS=$m bash "$0" header && MODELS=$m bash "$0" seeds200 && MODELS=$m bash "$0" ll_lr ;;
    seeds_all) # most important first: RQ3 and renamed fine-tuning, then prompts, then LISTLANG
      train3="$PY src/train_lora.py --model $m --batch-size $BATCH --lr 3e-4"
      $train3 --sizes 2 4 8 --dialect python renamed --seed 1 2
      $train3 --sizes 50 500 --dialect renamed --seed 1 2
      for s in 1 2; do
        $run --k 2 4 8 --mode covering --dialect python renamed --seed $s
        $run --k 8 --mode covering --dialect python-plainheader renamed-pyheader --seed $s
        $run --splits single --task answer --k 8 --seed $s
        $run --splits single --task echo --k 4 --seed $s
        $PY src/eval_humaneval.py --model "$m" --k 3 --seed $s --batch-size "$BATCH"
      done
      $train3 --benchmark listlang-cdc --sizes 2 4 8 --dialect python renamed --seed 1 2 --out-dir results/listlang/raw
      for b in len cdc sco cno aof; do
        for s in 1 2; do $run --benchmark listlang-$b --k 8 --seed $s --out-dir results/listlang/raw; done
        $train3 --benchmark listlang-$b --sizes 500 --seed 1 2 --out-dir results/listlang/raw
      done ;;
    reference_seeds) # Qwen: covering prompts and HumanEval k=3, seeds 1 and 2
      for s in 1 2; do
        $run --k 2 4 8 --mode covering --dialect python renamed --seed $s
        $PY src/eval_humaneval.py --model "$m" --k 3 --seed $s --batch-size "$BATCH"
      done ;;
    *) echo "unknown stage $stage"; exit 1 ;;
  esac
done
