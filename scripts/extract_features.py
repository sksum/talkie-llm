#!/usr/bin/env python3
"""Extract hidden states for linear probes (GPU box).

Guards from ISSUES.md baked in: bs=1 (no padding can exist, #1/#2), fp32 by
default (#9), prompts byte-identical to the D2 ICL cells (same suites, demo
policy, per-item rng), manifest records dtype/seed/cells. Optionally also
regenerates greedy outputs at bs=1 (--generate) so (a) probe P4 labels match
these exact states and (b) we get a measured bs=1-vs-batched A/B against the
archived D2 numbers.

Output per model: features_<model>.npz with
  X_last   (N, L, H) fp16: hidden state at final prompt token, layers 0,4,..,40
  X_mean   (N, L, H) fp16: mean over the test-instruction token span
  labels.json rows: item_id, cell, ops, families, first_family, depth,
                    ood flag, nl, gen (if --generate), exec_pass (if --generate)
"""
import argparse
import json
import pathlib
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_icl_eval import load_enc, cut_generation, read_jsonl  # noqa: E402
from listlang.prompts import build_prompt, select_demos  # noqa: E402
from listlang.metrics import score_output  # noqa: E402

CELLS = [  # (suite, part, limit, ood) — prompts identical to D2 cells
    ("cdc_s0", "test_id", 150, 0),
    ("cdc_s0", "test_ood", 300, 1),
    ("len_s0", "test_id", 150, 0),
    ("len_s0", "test_ood", 300, 1),
    ("iid_s0", "atoms_eval", 160, 0),
]
LAYERS = list(range(0, 41, 4))  # embeddings-out + every 4th block, 11 taps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--policy", default="mixed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="features", choices=["features", "generate"],
                    help="features: fp32 hidden states, no generation. "
                         "generate: bs=1 greedy regen+score (use bf16 to match D2 "
                         "conditions; no-KV-cache model makes this the slow phase)")
    ap.add_argument("--cells", default=None,
                    help="substring filter on suite name (e.g. cdc) for generate mode")
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    enc = load_enc(args.vocab)
    dt = torch.float32 if args.dtype == "float32" else torch.bfloat16
    print(f"loading {args.model_dir} dtype={args.dtype}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=dt, trust_remote_code=True).to(args.device).eval()

    cells = [c for c in CELLS if args.cells is None or args.cells in c[0]]
    feats = {}
    if args.mode == "features":
        # Forward hooks: tap 0 = embedding output, tap k = output of block k.
        def tap(idx):
            def fn(_m, _i, out):
                feats[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return fn
        inner = model.model
        inner.embed.register_forward_hook(tap(0))
        for li in LAYERS[1:]:
            inner.blocks[li - 1].register_forward_hook(tap(li))
    X_last, X_mean, rows = [], [], []
    t0 = time.time()
    for suite, part, limit, ood in cells:
        sdir = pathlib.Path(args.data) / suite
        train = read_jsonl(sdir / "train.jsonl")
        items = read_jsonl(sdir / f"{part}.jsonl")[:limit]
        for it in items:
            demos = select_demos(args.policy, args.shots, it, train,
                                 random.Random(f"{args.seed}-{it['item_id']}")) \
                if args.shots > 0 else []
            prompt = build_prompt(it, demos, "pythonic")
            ids = enc.encode(prompt)
            t = torch.tensor([ids], device=args.device)
            row = dict(item_id=it["item_id"], cell=f"{suite}/{part}", ood=ood,
                       ops=[o["name"] for o in it["ops"]],
                       families=list(it["concepts"]), first_family=it["concepts"][0],
                       depth=it["depth"], nl=it["nl"])
            if args.mode == "features":
                tail = f"Instruction: {it['nl']}\nProgram:\n"
                span = len(enc.encode(tail))
                with torch.no_grad():
                    model(input_ids=t)  # hooks fill `feats` (ISSUES.md #13:
                # talkie's custom forward ignores output_hidden_states)
                taps = [feats[l][0] for l in LAYERS]
                X_last.append(torch.stack([h[-1] for h in taps]).to(torch.float16).cpu().numpy())
                X_mean.append(torch.stack([h[-span:].mean(0) for h in taps]).to(torch.float16).cpu().numpy())
            else:
                with torch.no_grad():
                    g = model.generate(t, max_new_tokens=args.max_new_tokens,
                                       do_sample=False, pad_token_id=0,
                                       eos_token_id=65535)
                gen_ids = g[0, t.shape[1]:].tolist()
                if 65535 in gen_ids:
                    gen_ids = gen_ids[:gen_ids.index(65535)]
                text = cut_generation(enc.decode(gen_ids))
                r = score_output(it, text, "pythonic")
                row["gen"], row["exec_pass"], row["error"] = text, r["exec_pass"], r["error"]
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"  {len(rows)} prompts ({time.time()-t0:.0f}s)", flush=True)

    outd = pathlib.Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)
    if args.mode == "features":
        np.savez_compressed(outd / "features.npz",
                            X_last=np.stack(X_last), X_mean=np.stack(X_mean),
                            layers=np.array(LAYERS))
        with open(outd / "labels.json", "w") as f:
            json.dump(rows, f)
    else:
        with open(outd / "bs1_generations.json", "w") as f:
            json.dump(rows, f)
        for suite, part, limit, ood in cells:
            cell = f"{suite}/{part}"
            sub = [r for r in rows if r["cell"] == cell and "exec_pass" in r]
            if sub:
                print(f"bs1 pass@1 {cell}: {sum(r['exec_pass'] for r in sub)/len(sub):.3f} (n={len(sub)})")
    with open(outd / f"manifest_{args.mode}.json", "w") as f:
        json.dump({**vars(args), "n": len(rows), "cells": cells,
                   "runtime_s": round(time.time() - t0, 1)}, f, indent=2)
    print("saved", outd)


if __name__ == "__main__":
    main()
