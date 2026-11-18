#!/usr/bin/env python3
"""Convert a raw talkie checkpoint (final.ckpt / base.ckpt, fp32 state dict)
into an HF-loadable dir. Adapted from RicardoDominguez/talkie-coder
sft/convert_base_to_hf.py (same remap/pad logic), parametrized.

Template dir supplies config.json + configuration_talkie.py + modeling_talkie.py
(+ tokenizer files); use ricdomolm/talkie-1930-coder with --exclude model.safetensors.
"""
import argparse
import os
import shutil

import torch
from transformers import AutoConfig, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--template-dir", required=True)
ap.add_argument("--dst", required=True)
args = ap.parse_args()

cfg = AutoConfig.from_pretrained(args.template_dir, trust_remote_code=True)
print("config:", cfg)

print(f"loading {args.ckpt} ...")
ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
    sd = ckpt["model_state_dict"]
elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
    sd = ckpt["model"]
else:
    sd = ckpt
sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}

print("casting to bf16 ...")
sd = {k: v.to(torch.bfloat16) if hasattr(v, "to") else v for k, v in sd.items()}

target_vocab, hidden = cfg.vocab_size, cfg.hidden_size
for k in ("embed.weight", "lm_head"):
    t = sd[k]
    cur_v = t.shape[0]
    if cur_v < target_vocab:
        pad_n = target_vocab - cur_v
        mean_row = t.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
        sd[k] = torch.cat([t, mean_row.expand(pad_n, hidden).contiguous().clone()], dim=0)
        print(f"padded {k}: {cur_v} -> {sd[k].shape[0]}")
    elif cur_v > target_vocab:
        raise ValueError(f"{k} has {cur_v} > target {target_vocab}")

TOP_LEVEL = {"lm_head", "lm_head_gain"}
remap = {}
for k, v in sd.items():
    head = k.split(".")[0]
    remap[k if head in TOP_LEVEL else f"model.{k}"] = v

print("instantiating TalkieForCausalLM ...")
model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
missing, unexpected = model.load_state_dict(remap, strict=False)
assert not unexpected, f"unexpected keys: {unexpected}"
hard = [k for k in missing if "_rope_" not in k]
assert not hard, f"hard-missing keys: {hard}"
print(f"OK ({len(missing)} benign misses)")

os.makedirs(args.dst, exist_ok=True)
model = model.to(torch.bfloat16)
model.save_pretrained(args.dst)
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "configuration_talkie.py", "modeling_talkie.py", "config.json",
          "generation_config.json", "special_tokens_map.json"):
    src = os.path.join(args.template_dir, f)
    if os.path.exists(src):
        shutil.copy(src, os.path.join(args.dst, f))
        print(f"copied {f}")
print("DONE", args.dst)
