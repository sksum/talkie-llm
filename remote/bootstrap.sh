#!/usr/bin/env bash
# Idempotent setup for the GPU box (pytorch/pytorch:2.8.0-cuda12.8 image).
# Usage: bash remote/bootstrap.sh [step]   (default: all)
set -uo pipefail
STEP="${1:-all}"
ROOT=/workspace
REPO=$ROOT/talkie-compgen
CK=$ROOT/ckpts
mkdir -p $ROOT $CK
cd $ROOT

log() { echo "[$(date +%H:%M:%S)] $*"; }

if [[ "$STEP" == "all" || "$STEP" == "env" ]]; then
  log "env: apt + pip"
  (apt-get update -y && apt-get install -y -q git tmux rsync curl) >/dev/null 2>&1 || true
  pip install -q -U pip
  pip install -q "transformers==4.57.3" accelerate tiktoken "peft>=0.13" bitsandbytes \
      datasets hf_transfer "huggingface_hub[cli]" liger-kernel pytest || exit 1
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"
fi

export HF_HUB_ENABLE_HF_TRANSFER=1

if [[ "$STEP" == "all" || "$STEP" == "template" ]]; then
  log "template: HF-format config/code files (no weights)"
  hf download ricdomolm/talkie-1930-coder --local-dir $CK/template-1930 \
      --exclude "model.safetensors" || exit 1
  hf download ricdomolm/talkie-web-coder --local-dir $CK/template-web \
      --exclude "model.safetensors" || exit 1
fi

if [[ "$STEP" == "all" || "$STEP" == "m1930" ]]; then
  if [[ ! -f $CK/talkie-1930-hf/model.safetensors.index.json && ! -f $CK/talkie-1930-hf/model-00001-of-00011.safetensors ]]; then
    log "download talkie-1930 raw ckpt (53GB)"
    hf download talkie-lm/talkie-1930-13b-base --local-dir $CK/raw-1930 || exit 1
    log "convert talkie-1930 -> HF bf16"
    python $REPO/remote/convert_to_hf.py --ckpt $CK/raw-1930/final.ckpt \
        --template-dir $CK/template-1930 --dst $CK/talkie-1930-hf || exit 1
    cp $CK/raw-1930/vocab.txt $CK/talkie-1930-hf/vocab.txt
    rm -rf $CK/raw-1930
  fi
fi

if [[ "$STEP" == "all" || "$STEP" == "mweb" ]]; then
  if [[ ! -f $CK/talkie-web-hf/model.safetensors.index.json && ! -f $CK/talkie-web-hf/model-00001-of-00011.safetensors ]]; then
    log "download talkie-web raw ckpt (53GB)"
    hf download talkie-lm/talkie-web-13b-base --local-dir $CK/raw-web || exit 1
    log "convert talkie-web -> HF bf16"
    python $REPO/remote/convert_to_hf.py --ckpt $CK/raw-web/base.ckpt \
        --template-dir $CK/template-web --dst $CK/talkie-web-hf || exit 1
    cp $CK/raw-web/vocab.txt $CK/talkie-web-hf/vocab.txt
    rm -rf $CK/raw-web
  fi
fi

if [[ "$STEP" == "all" || "$STEP" == "smoke" ]]; then
  log "smoke: 20-token greedy completion from each model"
  python - <<'EOF'
import torch, sys
sys.path.insert(0, "/workspace/talkie-compgen/scripts")
from run_icl_eval import load_enc
from transformers import AutoModelForCausalLM
for name, dev in (("talkie-1930-hf", "cuda:0"), ("talkie-web-hf", "cuda:1")):
    d = f"/workspace/ckpts/{name}"
    enc = load_enc(f"{d}/vocab.txt")
    m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16,
                                             trust_remote_code=True).to(dev).eval()
    ids = torch.tensor([enc.encode("The list of numbers was")], device=dev)
    out = m.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=0)
    print(name, "=>", repr(enc.decode(out[0, ids.shape[1]:].tolist())))
    del m; torch.cuda.empty_cache()
EOF
fi
log "bootstrap step '$STEP' complete"
