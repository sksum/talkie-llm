#!/usr/bin/env bash
# D2 driver for the Lor GPU VM (paths under /root). Idempotent; phases:
#   env -> models -> icl (gates + D2-ICL matrix) -> sft -> collect
set -uo pipefail
STEP="${1:-all}"
REPO=/root/talkie-compgen
CK=/root/ckpts
RES=$REPO/results
mkdir -p $CK $RES
cd $REPO
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

if [[ "$STEP" == "all" || "$STEP" == "env" ]]; then
  log "env"
  pip list --format=freeze | grep -E "^(torch|torchvision|torchaudio)==" > /root/constraints.txt
  pip install -q "transformers==4.57.3" accelerate tiktoken "peft>=0.13" bitsandbytes \
      datasets hf_transfer "huggingface_hub[cli]" pytest -c /root/constraints.txt || exit 1
  python -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__,torch.cuda.get_device_name(0))"
  python -m pytest tests -q || exit 1
  [ -d data/cdc_s0 ] || python scripts/build_benchmark.py || exit 1
fi

export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/root/hf
if [[ "$STEP" == "all" || "$STEP" == "models" ]]; then
  if [ ! -f $CK/talkie-1930-hf/config.json ]; then
    log "templates"
    hf download ricdomolm/talkie-1930-coder --local-dir $CK/template-1930 --exclude "model.safetensors" || exit 1
    hf download ricdomolm/talkie-web-coder  --local-dir $CK/template-web  --exclude "model.safetensors" || exit 1
    log "padfix: correct position_ids + mask padding in batched generate (tests/test_padfix.py)"
    python $REPO/remote/patches/make_padfix.py $CK/template-1930/modeling_talkie.py $CK/template-1930/modeling_talkie.py || exit 1
    python $REPO/remote/patches/make_padfix.py $CK/template-web/modeling_talkie.py  $CK/template-web/modeling_talkie.py  || exit 1
    log "talkie-1930: download 53GB"
    hf download talkie-lm/talkie-1930-13b-base --local-dir $CK/raw-1930 || exit 1
    log "talkie-1930: convert"
    python remote/convert_to_hf.py --ckpt $CK/raw-1930/final.ckpt \
        --template-dir $CK/template-1930 --dst $CK/talkie-1930-hf || exit 1
    cp $CK/raw-1930/vocab.txt $CK/talkie-1930-hf/ && rm -rf $CK/raw-1930
  fi
  if [ ! -f $CK/talkie-web-hf/config.json ]; then
    log "talkie-web: download 53GB"
    hf download talkie-lm/talkie-web-13b-base --local-dir $CK/raw-web || exit 1
    log "talkie-web: convert"
    python remote/convert_to_hf.py --ckpt $CK/raw-web/base.ckpt \
        --template-dir $CK/template-web --dst $CK/talkie-web-hf || exit 1
    cp $CK/raw-web/vocab.txt $CK/talkie-web-hf/ && rm -rf $CK/raw-web
  fi
  log "smoke"
  python - <<'EOF' || exit 1
import torch, sys
sys.path.insert(0, "/root/talkie-compgen/scripts")
from run_icl_eval import load_enc
from transformers import AutoModelForCausalLM
for name in ("talkie-1930-hf", "talkie-web-hf"):
    d = f"/root/ckpts/{name}"
    enc = load_enc(f"{d}/vocab.txt")
    m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16,
                                             trust_remote_code=True).to("cuda:0").eval()
    ids = torch.tensor([enc.encode("The list of numbers was")], device="cuda:0")
    out = m.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=0)
    print(name, "=>", repr(enc.decode(out[0, ids.shape[1]:].tolist())), flush=True)
    del m; torch.cuda.empty_cache()
EOF
fi

if [[ "$STEP" == "all" || "$STEP" == "icl" ]]; then
  log "D2-ICL matrix"
  python remote/make_d2_jobs.py $CK $REPO || exit 1
  python scripts/run_many.py --jobs remote/d2_jobs.json || exit 1
fi

if [[ "$STEP" == "all" || "$STEP" == "sft" ]]; then
  log "D2-SFT: budget-500 QLoRA per model x split, then eval"
  for M in 1930 web; do
    MD=$CK/talkie-$M-hf; VO=$MD/vocab.txt
    for SP in cdc len cno; do  # cost trim: SFT on 3 informative splits; sco/aof SFT on Greene later
      AD=$RES/sft_${M}_${SP}_b500_s0
      if [ ! -f $AD/adapter_config.json ]; then
        python scripts/run_sft.py --model-dir $MD --vocab $VO --suite data/${SP}_s0 \
            --budget 500 --dialect pythonic --seed 0 --bsz 8 --out $AD || exit 1
      fi
      python - <<EOF || exit 1
import json, pathlib
jobs = []
for part, lim, atoms in (("test_id",150,False), ("test_ood",300,True)):
    out = "$RES/eval_sft_${M}_${SP}_" + part
    jobs.append(dict(model_dir="$MD", vocab="$VO", adapter="$AD",
        suite="$REPO/data/${SP}_s0", part=part, dialect="pythonic", shots=0,
        sft_format=True, limit=lim, no_atoms=not atoms, atoms_limit=100, out=out))
pathlib.Path("$RES/jobs_sft_${M}_${SP}.json").write_text(json.dumps(jobs))
EOF
      python scripts/run_many.py --jobs $RES/jobs_sft_${M}_${SP}.json || exit 1
    done
  done
fi

if [[ "$STEP" == "all" || "$STEP" == "collect" ]]; then
  python scripts/collect_results.py || exit 1
fi
log "D2 driver '$STEP' complete"
