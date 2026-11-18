#!/usr/bin/env python3
"""Tokenizer fertility: tokens per program/instruction under each model's BPE.

Loads tiktoken vocab.txt files (base64 token + rank per line, tiktoken
mergeable-ranks format) for talkie-1930 and talkie-web, plus (optionally)
a reference modern tokenizer via tiktoken's gpt2 for context.
"""
import argparse
import base64
import json
import pathlib
import statistics
import sys

import tiktoken

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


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


def load_vocab(path: str, name: str) -> tiktoken.Encoding:
    ranks = {}
    with open(path, "rb") as f:
        for line in f:
            tok, rank = line.split()
            r = int(rank)
            if r < BASE_VOCAB_SIZE - 1:
                ranks[base64.b64decode(tok)] = r
    return tiktoken.Encoding(
        name=name, pat_str=PAT, mergeable_ranks=ranks,
        special_tokens={"<|endoftext|>": BASE_VOCAB_SIZE - 1},
    )


def stats(texts, enc):
    counts = [len(enc.encode(t)) for t in texts]
    return {"mean": round(statistics.mean(counts), 2),
            "median": statistics.median(counts),
            "p90": sorted(counts)[int(0.9 * len(counts)) - 1],
            "max": max(counts)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(pathlib.Path(__file__).resolve().parents[1] / "data"))
    ap.add_argument("--vocab-1930", required=True)
    ap.add_argument("--vocab-web", required=True)
    ap.add_argument("--suite", default="iid_s0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    encs = {"talkie_1930": load_vocab(args.vocab_1930, "talkie1930"),
            "talkie_web": load_vocab(args.vocab_web, "talkieweb")}
    try:
        encs["gpt2_ref"] = tiktoken.get_encoding("gpt2")
    except Exception:
        pass

    items = [json.loads(l) for l in open(pathlib.Path(args.data) / args.suite / "train.jsonl")]
    report = {"suite": args.suite, "n_items": len(items), "by_dialect": {}}
    for dialect in ("pythonic", "neutral", "renamed"):
        progs = [it["programs"][dialect] for it in items]
        nls = [it["nl"] for it in items]
        row = {}
        for mname, enc in encs.items():
            row[mname] = {"program": stats(progs, enc), "instruction": stats(nls, enc)}
        report["by_dialect"][dialect] = row
    # rough 8-shot prompt budget per dialect/model (preamble ~40 tokens)
    report["prompt_8shot_est"] = {
        d: {m: 40 + 9 * (report["by_dialect"][d][m]["instruction"]["mean"]
                         + report["by_dialect"][d][m]["program"]["mean"] + 8)
            for m in encs}
        for d in report["by_dialect"]
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        pathlib.Path(args.out).write_text(text)
