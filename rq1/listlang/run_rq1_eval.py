#!/usr/bin/env python3
"""LISTLANG run_many wrapper: preserve token 0, stop at EOS, avoid left padding.
Use only for a consistently re-evaluated RQ1 matrix. Original team scripts unchanged.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

EOT = 65535


def before_eos(ids, eos=EOT):
    ids = list(ids)
    return ids[:ids.index(eos)] if eos in ids else ids


def groups_by_length(toks):
    groups = defaultdict(list)
    for i, row in enumerate(toks):
        groups[len(row)].append(i)
    return groups


def generate_batch(model, enc, prompts, max_new_tokens, temperature, device):
    import torch
    from run_icl_eval import cut_generation
    toks = [enc.encode(p) for p in prompts]
    results = [None] * len(toks)
    # Custom Talkie causal-mask implementation can mis-handle left-padded positions.
    # Batch only equally long prompts, preserving original output order.
    with torch.inference_mode():
        for length, indices in groups_by_length(toks).items():
            if length == 0:
                raise ValueError('Empty prompt')
            for start in range(0, len(indices), 8):
                ix = indices[start:start+8]
                ids = torch.tensor([toks[i] for i in ix], dtype=torch.long, device=device)
                kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                          eos_token_id=EOT, pad_token_id=EOT, use_cache=True)
                if temperature > 0:
                    kw.update(temperature=temperature, top_p=0.95)
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
                for i, row in zip(ix, out[:, length:].tolist()):
                    results[i] = cut_generation(enc.decode(before_eos(row)))
    return results


def preflight(vocab, suite, seed=0):
    from run_icl_eval import load_enc, read_jsonl
    from listlang.prompts import build_prompt
    enc = load_enc(vocab)
    suite = Path(suite)
    rows = read_jsonl(suite / 'train.jsonl')
    random.Random(seed).shuffle(rows)
    assert len(rows) >= 500, 'Insufficient examples for requested budgets'
    assert len({r['item_id'] for r in rows}) == len(rows), 'Duplicate training IDs'
    result = {}
    for n in (50, 200, 500):
        subset = rows[:n]
        p = [enc.encode(build_prompt(r, [], 'pythonic', preamble=False)) for r in subset]
        t = [enc.encode(r['programs']['pythonic']+'\n')+[EOT] for r in subset]
        lengths = [len(a)+len(b) for a,b in zip(p,t)]
        if max(lengths)>320:
            raise ValueError(f'Budget {n}: team SFT runner would truncate examples (max {max(lengths)})')
        ids = [r['item_id'] for r in subset]
        result[n] = dict(n_items=n, training_tokens_per_epoch=sum(lengths),
                         supervised_tokens_per_epoch=sum(map(len,t)), max_sequence=max(lengths),
                         ordered_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                         item_ids=ids)
        print(f'budget={n} tokens={sum(lengths)} supervised={sum(map(len,t))} maxlen={max(lengths)}')
    return dict(seed=seed, vocab_sha256=hashlib.sha256(Path(vocab).read_bytes()).hexdigest(),
                train_sha256=hashlib.sha256((suite/'train.jsonl').read_bytes()).hexdigest(), budgets=result)


def main():
    if '--self-test' in sys.argv:
        assert before_eos([0, 42, EOT, EOT]) == [0, 42]
        assert before_eos([0, 42]) == [0, 42]
        assert before_eos([EOT, 0]) == []
        assert dict(groups_by_length([[1], [2, 3], [4]])) == {1: [0, 2], 2: [1]}
        print('PASS: EOS truncation, token-zero preservation, prompt grouping')
        return
    if '--check-data' in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument('--check-data', action='store_true')
        ap.add_argument('--vocab', required=True)
        ap.add_argument('--suite', default='data/len_s0')
        ap.add_argument('--manifest')
        args = ap.parse_args()
        result = preflight(args.vocab, args.suite)
        if args.manifest:
            path = Path(args.manifest)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2)+'\n')
        print('PASS: nested training budgets and no sequence truncation')
        return
    import run_icl_eval
    run_icl_eval.generate_batch = generate_batch
    import run_many
    run_many.main()


if __name__ == '__main__':
    main()
