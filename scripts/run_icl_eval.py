#!/usr/bin/env python3
"""ICL evaluation runner (GPU box). Transformers backend, tiktoken tokenizer.

Example:
  python scripts/run_icl_eval.py --model-dir /ckpts/talkie-1930-hf \
      --vocab /ckpts/talkie-1930/vocab.txt --suite data/cdc_s0 --part test_ood \
      --dialect pythonic --shots 8 --policy mixed --limit 300 \
      --out results/talkie1930_cdc_ood_py_8shot
Also evaluates atoms_eval with the same prompting (for comp-gap) unless --no-atoms.
"""
import argparse
import base64
import json
import pathlib
import random
import sys
import time

import torch
import tiktoken
from transformers import AutoModelForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from listlang.prompts import build_prompt, select_demos  # noqa: E402
from listlang.metrics import score_output, aggregate, atom_mastery, atom_accuracy, copy_distance  # noqa: E402

# Exact recipe from talkie-lm/talkie src/talkie/tokenizer.py
PAT = "|".join([
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
BASE_VOCAB_SIZE = 65536


def load_enc(vocab_path):
    ranks = {}
    with open(vocab_path, "rb") as f:
        for line in f:
            tok, rank = line.split()
            r = int(rank)
            if r < BASE_VOCAB_SIZE - 1:
                ranks[base64.b64decode(tok)] = r
    return tiktoken.Encoding(name="talkie", pat_str=PAT, mergeable_ranks=ranks,
                             special_tokens={"<|endoftext|>": BASE_VOCAB_SIZE - 1})


class HfEnc:
    """tiktoken-like adapter over an HF tokenizer (for smoke tests with open models)."""

    def __init__(self, path):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def cut_generation(text: str) -> str:
    for stop in ("<|endoftext|>", "\nInstruction:", "\n\n"):
        i = text.find(stop)
        if i >= 0:
            text = text[:i]
    return text.strip("\n")


@torch.no_grad()
def generate_batch(model, enc, prompts, max_new_tokens, temperature, device,
                   eos_id=None):
    """Left-padded batched greedy/sampled generation.

    NOTE: upstream modeling_talkie.py ignores attention_mask/position_ids in
    generate (pads attended, positions off by pad_len). Use the padfixed
    modeling file (remote/patches/) for exact batch==solo equivalence; see
    tests/test_padfix.py. Standard HF models handle this correctly as-is.
    """
    toks = [enc.encode(p) for p in prompts]
    maxlen = max(len(t) for t in toks)
    pad = 0
    input_ids = torch.full((len(toks), maxlen), pad, dtype=torch.long)
    attn = torch.zeros((len(toks), maxlen), dtype=torch.long)
    for i, t in enumerate(toks):
        input_ids[i, maxlen - len(t):] = torch.tensor(t)
        attn[i, maxlen - len(t):] = 1
    input_ids, attn = input_ids.to(device), attn.to(device)
    kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
              pad_token_id=pad, use_cache=True)
    if eos_id is not None:
        kw["eos_token_id"] = eos_id
    if temperature > 0:
        kw["temperature"] = temperature
        kw["top_p"] = 0.95
    out = model.generate(input_ids=input_ids, attention_mask=attn, **kw)
    texts = []
    for row in out[:, maxlen:].tolist():
        if eos_id is not None and eos_id in row:
            row = row[: row.index(eos_id)]
        while row and row[-1] == pad:  # strip generate()'s right-fill only;
            row.pop()                  # interior id-0 (a real token) survives
        texts.append(cut_generation(enc.decode(row)))
    return texts


def run_part(items, train, model, enc, args, device, rng):
    rows, gens = [], []
    bs = args.batch_size
    t0 = time.time()
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        prompts = []
        for it in chunk:
            demos = select_demos(args.policy, args.shots, it, train,
                                 random.Random(f"{args.seed}-{it['item_id']}")) \
                if args.shots > 0 else []
            prompts.append(build_prompt(it, demos, args.dialect,
                                        preamble=not args.sft_format))
        eos = enc.tok.eos_token_id if isinstance(enc, HfEnc) else 65535
        outs = generate_batch(model, enc, prompts, args.max_new_tokens,
                              args.temperature, device, eos_id=eos)
        for it, g, pr in zip(chunk, outs, prompts):
            r = score_output(it, g, args.dialect)
            r["copy_distance"] = copy_distance(
                g, [d["programs"][args.dialect] for d in train[:500]])
            rows.append(r)
            gens.append({"item_id": it["item_id"], "prompt_chars": len(pr),
                         "gen": g, **{k: r[k] for k in ("parsed", "exec_pass", "error")}})
        if i // bs % 5 == 0:
            done = i + len(chunk)
            print(f"  {done}/{len(items)} pass={sum(r['exec_pass'] for r in rows)/len(rows):.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return rows, gens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--vocab", default=None, help="talkie vocab.txt (tiktoken)")
    ap.add_argument("--hf-tokenizer", default=None, help="HF tokenizer dir/name (smoke tests)")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--part", default="test_ood")
    ap.add_argument("--dialect", default="pythonic")
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--policy", default="mixed")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--atoms-limit", type=int, default=160)
    ap.add_argument("--no-atoms", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--adapter", default=None, help="PEFT adapter dir (post-SFT eval)")
    ap.add_argument("--sft-format", action="store_true", help="no preamble (match SFT train format)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    suite = pathlib.Path(args.suite)
    train = read_jsonl(suite / "train.jsonl")
    items = read_jsonl(suite / args.part)[: args.limit] if (suite / args.part).exists() \
        else read_jsonl(suite / f"{args.part}.jsonl")[: args.limit]
    atoms = read_jsonl(suite / "atoms_eval.jsonl")[: args.atoms_limit]

    enc = load_enc(args.vocab) if args.vocab else HfEnc(args.hf_tokenizer)
    print(f"loading {args.model_dir} ...", flush=True)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=dtype, trust_remote_code=True
    ).to(args.device).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    rng = random.Random(args.seed)
    print(f"== {args.part} ({len(items)} items) ==", flush=True)
    rows, gens = run_part(items, train, model, enc, args, args.device, rng)

    atom_rows = []
    if not args.no_atoms:
        print(f"== atoms_eval ({len(atoms)} items) ==", flush=True)
        atom_rows, atom_gens = run_part(atoms, train, model, enc, args, args.device, rng)
        gens += atom_gens

    items_by_id = {it["item_id"]: it for it in items}
    atoms_by_id = {it["item_id"]: it for it in atoms}
    mastery = atom_mastery(atom_rows, atoms_by_id) if atom_rows else None
    summary = {
        "config": vars(args),
        "part": aggregate(rows, items_by_id, mastery),
        "atoms": aggregate(atom_rows, atoms_by_id) if atom_rows else None,
        "atom_accuracy": atom_accuracy(atom_rows, atoms_by_id) if atom_rows else None,
        "atom_mastery": mastery,
        "mean_copy_distance": (sum(r["copy_distance"] for r in rows) / len(rows)) if rows else None,
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "generations.jsonl", "w") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary["part"].get(k) for k in
                      ("n", "syntax_valid", "exec_pass", "semantics_given_syntax", "comp_gap")},
                     indent=2))


if __name__ == "__main__":
    main()
