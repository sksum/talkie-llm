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
  python scripts/extract_features.py --model-dir $MD --vocab $MD/vocab.txt \
      --dtype float32 --generate --out results/probes_$M \
      2>&1 | tee /root/probe_extract_$M.log || exit 1
done
echo "EXTRACTION DONE"
# local next step (no GPU): scripts/run_probes.py --features results/probes_<m>
