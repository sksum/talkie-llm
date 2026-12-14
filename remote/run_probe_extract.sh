#!/usr/bin/env bash
# Probe feature extraction driver (GPU box). Applies every ISSUES.md guard:
# pytest gate, padfixed templates (defense in depth; bs=1 makes padding moot),
# fp32 extraction, manifests. Run after remote/run_d2.sh env+models phases.
set -uo pipefail
REPO=/root/talkie-compgen
CK=/root/ckpts
cd $REPO
pip install -q scikit-learn numpy || exit 1
python -m pytest tests -q || { echo "PREFLIGHT FAILED"; exit 1; }
[ -d data/cdc_s0 ] || python scripts/build_benchmark.py || exit 1

for M in 1930 web; do
  MD=$CK/talkie-$M-hf
  # guard #1: ensure padfixed modeling in the HF dir (idempotent)
  python remote/patches/make_padfix.py $MD/modeling_talkie.py $MD/modeling_talkie.py 2>/dev/null || true
  # phase 1: fp32 hidden-state features, forward-only (fast)
  python scripts/extract_features.py --model-dir $MD --vocab $MD/vocab.txt \
      --mode features --dtype float32 --out results/probes_$M \
      2>&1 | tee /root/probe_feat_$M.log || exit 1
  # phase 2: bf16 bs=1 greedy regen of the cdc cells (D2-matched dtype ->
  # isolates padding as the only variable; slow: model has no KV cache)
  python scripts/extract_features.py --model-dir $MD --vocab $MD/vocab.txt \
      --mode generate --dtype bfloat16 --cells cdc --out results/probes_$M \
      2>&1 | tee /root/probe_gen_$M.log || exit 1
done
echo "EXTRACTION DONE"
# local next step (no GPU): scripts/run_probes.py --features results/probes_<m>
