#!/usr/bin/env bash
# Week-1 prove-out matrix. Run after bootstrap.sh. Writes results/<run>/summary.json.
# Lane A (leakage probe): zero-shot, both models, pythonic+neutral, iid test_id.
# Lane B (atom calibration): 2/4/8-shot atoms, both models, all dialects.
# Lane C (first compositional taste): 8-shot mixed demos, cdc test_ood, pythonic.
set -uo pipefail
REPO=/workspace/talkie-compgen
CK=/workspace/ckpts
RES=$REPO/results
mkdir -p $RES
cd $REPO

declare -a JOBS=()
add() { JOBS+=("$*"); }

for M in 1930 web; do
  MD=$CK/talkie-$M-hf; VO=$MD/vocab.txt
  # Lane A: zero-shot leakage probe (no demos, with preamble)
  for D in pythonic neutral; do
    add --model-dir $MD --vocab $VO --suite data/iid_s0 --part test_id --dialect $D \
        --shots 0 --limit 120 --atoms-limit 60 --out $RES/${M}_zeroshot_${D}
  done
  # Lane B: atom calibration curves (atoms only as the eval set)
  for S in 2 4 8; do
    for D in pythonic neutral renamed; do
      add --model-dir $MD --vocab $VO --suite data/iid_s0 --part atoms_eval --dialect $D \
          --shots $S --policy atoms_only --limit 160 --no-atoms \
          --out $RES/${M}_atoms_${D}_${S}shot
    done
  done
  # Lane C: first compositional split
  add --model-dir $MD --vocab $VO --suite data/cdc_s0 --part test_ood --dialect pythonic \
      --shots 8 --policy mixed --limit 150 --atoms-limit 100 \
      --out $RES/${M}_cdc_ood_pythonic_8shot
done

NGPU=$(python -c "import torch;print(torch.cuda.device_count())")
echo "${#JOBS[@]} jobs across $NGPU GPUs"
# simple round-robin scheduler: one worker per GPU pulls jobs from the list
for g in $(seq 0 $((NGPU - 1))); do
  (
    i=$g
    while [ $i -lt ${#JOBS[@]} ]; do
      echo "[gpu$g] job $i: ${JOBS[$i]}" | tr '\n' ' '; echo
      python scripts/run_icl_eval.py ${JOBS[$i]} --device cuda:$g \
        > $RES/job_${i}_gpu${g}.log 2>&1
      i=$((i + NGPU))
    done
  ) &
done
wait
echo "ALL PILOT JOBS DONE"
python - <<'EOF'
import json, glob
rows = []
for p in sorted(glob.glob("/workspace/talkie-compgen/results/*/summary.json")):
    s = json.load(open(p))
    name = p.split("/")[-2]
    part = s["part"]
    rows.append((name, part.get("n"), part.get("syntax_valid"), part.get("exec_pass")))
print(f"{'run':42s} {'n':>4s} {'syntax':>7s} {'pass':>6s}")
for n, c, sv, ep in rows:
    print(f"{n:42s} {c or 0:4d} {sv or 0:7.3f} {ep or 0:6.3f}")
EOF
