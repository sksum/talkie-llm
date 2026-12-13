#!/usr/bin/env python3
"""Run many eval cells from a jobs JSON, loading each model once.

Job fields (see run_icl_eval.py flags): model_dir, vocab|hf_tokenizer, adapter,
suite, part, dialect, shots, policy, limit, atoms_limit, no_atoms, sft_format,
batch_size, max_new_tokens, temperature, seed, out. Missing fields use defaults.
Jobs run in file order; models are cached by (model_dir, adapter).
"""
import argparse
import json
import pathlib
import random
import sys
import time
import types

import torch
from transformers import AutoModelForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_icl_eval import (load_enc, HfEnc, read_jsonl, run_part)  # noqa: E402
from listlang.metrics import aggregate, atom_mastery, atom_accuracy  # noqa: E402

DEFAULTS = dict(adapter=None, dialect="pythonic", shots=8, policy="mixed",
                limit=300, atoms_limit=100, no_atoms=False, sft_format=False,
                batch_size=48, max_new_tokens=72, temperature=0.0, seed=0,
                vocab=None, hf_tokenizer=None, part="test_ood")


def load_model(model_dir, adapter, device):
    m = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", default=None, help="substring filter on out name")
    args = ap.parse_args()
    jobs = json.load(open(args.jobs))
    if args.only:
        jobs = [j for j in jobs if args.only in j["out"]]

    cur_key, model, enc_cache = None, None, {}
    for ji, j in enumerate(jobs):
        cfg = {**DEFAULTS, **j}
        out = pathlib.Path(cfg["out"])
        if (out / "summary.json").exists():
            print(f"[{ji+1}/{len(jobs)}] skip (done): {out.name}", flush=True)
            continue
        key = (cfg["model_dir"], cfg.get("adapter"))
        if key != cur_key:
            model = None
            torch.cuda.empty_cache()
            print(f"[{ji+1}/{len(jobs)}] loading model {key} ...", flush=True)
            model = load_model(cfg["model_dir"], cfg.get("adapter"), args.device)
            cur_key = key
        ekey = cfg.get("vocab") or cfg.get("hf_tokenizer")
        if ekey not in enc_cache:
            enc_cache[ekey] = load_enc(cfg["vocab"]) if cfg.get("vocab") else HfEnc(cfg["hf_tokenizer"])
        enc = enc_cache[ekey]

        suite = pathlib.Path(cfg["suite"])
        train = read_jsonl(suite / "train.jsonl")
        items = read_jsonl(suite / f"{cfg['part']}.jsonl")[: cfg["limit"]]
        atoms = read_jsonl(suite / "atoms_eval.jsonl")[: cfg["atoms_limit"]]
        ns = types.SimpleNamespace(**cfg)
        t0 = time.time()
        print(f"[{ji+1}/{len(jobs)}] {out.name}: {cfg['part']} n={len(items)}", flush=True)
        rows, gens = run_part(items, train, model, enc, ns, args.device, random.Random(cfg["seed"]))
        atom_rows = []
        if not cfg["no_atoms"]:
            atom_rows, ag = run_part(atoms, train, model, enc, ns, args.device, random.Random(cfg["seed"]))
            gens += ag
        items_by_id = {it["item_id"]: it for it in items}
        atoms_by_id = {it["item_id"]: it for it in atoms}
        mastery = atom_mastery(atom_rows, atoms_by_id) if atom_rows else None
        summary = {
            "config": cfg,
            "part": aggregate(rows, items_by_id, mastery),
            "atoms": aggregate(atom_rows, atoms_by_id) if atom_rows else None,
            "atom_accuracy": atom_accuracy(atom_rows, atoms_by_id) if atom_rows else None,
            "atom_mastery": mastery,
            "mean_copy_distance": (sum(r["copy_distance"] for r in rows) / len(rows)) if rows else None,
            "runtime_s": round(time.time() - t0, 1),
        }
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "generations.jsonl", "w") as f:
            for g in gens:
                f.write(json.dumps(g) + "\n")
        with open(out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        p = summary["part"]
        print(f"    -> pass={p.get('exec_pass'):.3f} syntax={p.get('syntax_valid'):.3f} "
              f"({summary['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
