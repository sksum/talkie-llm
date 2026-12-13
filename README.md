# talkie-llm — can a 1930 language model learn to program?

Compositional-generalization study of **talkie-1930-13b** (pretrained only on pre-1931 text) vs its architecture- and compute-matched **talkie-web-13b** twin, on LISTLANG — a tiny executable DSL we fully control. DS-GA 1011 final project (Maanas Lalwani, Rishit Maheshwari, Saksham Mrig).

- **[PROPOSAL.md](PROPOSAL.md)** — the submitted proposal, 1:1, with live status notes per section.
- **[PLAN.md](PLAN.md)** — the experiment plan: directions D1–D3, extensions E1–E8, milestones.

## The idea in one paragraph

The web twin has seen millions of Python programs; talkie has seen none. On a synthetic language neither model has ever seen, with atoms (single operations) demonstrated equally to both, who *composes* better — and is the modern model's edge genuine rule-learning or recall of familiar surface forms? We measure execution accuracy on held-out compositions, condition on atom mastery (the compositionality gap), and flip the surface syntax (renamed pseudo-word dialect) to separate the two.

## Repository map

```
PROPOSAL.md, PLAN.md      what we're doing and why
src/listlang/             the benchmark library
  core.py                 20 ops, AST + interpreter, 3 dialect renderers/parsers
  gen.py                  item generation: programs, NL, I/O tests, rejection rules
  splits.py               the 6 suites (iid/cdc/sco/len/cno/aof), leakage checks
  prompts.py              few-shot prompt builders + demo-selection policies
  metrics.py              pass@1, syntax validity, comp-gap, copy-distance, taxonomy
data/<split>_s0/          generated suites (train / test_id / test_ood / atoms_eval)
scripts/
  build_benchmark.py      regenerate data/ deterministically (seeded)
  fertility.py            tokens-per-program under each model's real BPE (no GPU)
  run_icl_eval.py         single eval cell: ICL or post-SFT, any dialect/shots
  run_many.py             batch of cells from a jobs JSON; loads each model once
  run_sft.py              QLoRA budget-curve training (adapter out)
  collect_results.py      all summary.json -> one table (results/all_results.tsv)
remote/
  run_d2.sh               one-command GPU driver: env -> models -> ICL matrix -> SFT
  convert_to_hf.py        raw talkie ckpt (fp32) -> HF bf16 dir
  make_d2_jobs.py         emits the D2 jobs JSON
  bootstrap.sh, run_pilot.sh, GREENE.md   earlier/alternative entry points (NYU HPC)
vocabs/                   talkie BPE vocab files (Apache-2.0, from talkie-lm HF repos)
tests/                    7 unit tests: interpreter, round-trips, split properties
```

## Quick start (no GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install pytest tiktoken
python -m pytest tests -q          # 7 passed
python scripts/build_benchmark.py  # rebuilds data/ (same content, seeded)
python scripts/fertility.py --vocab-1930 vocabs/talkie_1930_vocab.txt \
    --vocab-web vocabs/talkie_web_vocab.txt
```

## Reproduce the GPU runs

One machine with ≥1 A100-80GB (or any 80GB GPU), ~120GB disk, ~100GB RAM for conversion:

```bash
# on the GPU box, repo at /root/talkie-compgen
bash remote/run_d2.sh all    # installs env, downloads+converts both 13B models,
                             # runs gates + ICL matrix + SFT-500, collects results
python scripts/collect_results.py
```

Pins that matter: `transformers==4.57.3` (talkie's custom modeling code targets it), keep the image's torch (constraints file), talkie tokenizer = tiktoken `vocab.txt` with ranks < 65535 + the exact `pat_str` from `talkie-lm/talkie` (already embedded in our scripts).

## Ground rules for experiments

- **Base checkpoints only** for headline claims (`-it` was post-trained with Claude judges).
- Zero-shot = the contamination probe; it runs in every batch.
- OOD test sets are touched once per final config; tune only on `test_id`.
- Items flagged `has_shorter_equiv` are excluded from headline numbers.
- Both models always share prompts, shots, decoding, and scorer.

## Where things stand

**D2 is complete — see [RESULTS.md](RESULTS.md)** for all final tables, findings, statistics, and the audit trail (including the batched-generation padding fix in `remote/patches/`). Per-section status lives in [PROPOSAL.md](PROPOSAL.md). Headline: zero-shot 0.000 for both models (clean instrument); in-context learning composes for neither (≈0.02, comp-gap ≈1) except talkie in its home English register (0.150); 500-example fine-tuning flips it — web wins recombination (0.730/0.743 OOD) while the code-naive model wins novel-op integration (0.426 vs 0.174). Remaining runs (D1 curves, sco/aof SFT, dialect SFT, E1/E2) are scripted in `remote/`.
