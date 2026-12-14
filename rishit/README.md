# Can a 1930 language model learn to program?

Compares `talkie-1930-13b-base` with `talkie-web-13b-base` on writing short list programs,
from a few demonstrations or after LoRA fine-tuning.

## Repository layout

```
src/                         all Python code (run every command from the repository root, PYTHONPATH=src)
  operations.py              the 13 list operations: behaviour, English wording, Python code
  dataset.py                 builds the main benchmark and its splits; loads both benchmarks
  prompting.py               prompt formats, demonstrations, keyword dialects (python / renamed)
  grading.py                 extracts the function, runs it in a sandbox, labels the error type
  talkie_model.py            talkie loader, batched generation with KV cache, LoRA layers
  run_inference.py           few-shot and zero-shot runs, copy baselines   -> results/raw/
  train_lora.py              LoRA fine-tuning, then zero-shot evaluation   -> results/raw/
  analyze_results.py         grades raw outputs; accuracy, intervals, paired tests -> results/*.csv
  report_tables.py           extra analysis tables for the report           -> results/analysis/
  make_figures.py            figures                                        -> results/figures/
  eval_humaneval.py          HumanEval pass@1                               -> results/humaneval/
  smoke_test_model.py        first GPU check: loads, speed, memory
  listlang/                  second benchmark (LISTLANG) generator, splits and scorer
tests/                       unit tests (no GPU needed)
scripts/
  run_experiments.sh         every experiment as a named stage
  slurm/                     NYU Torch job scripts (prepare, gpu) and shared settings
data/                        the exact dataset used in the experiments (see data/README.md)
results/                     summaries, analysis tables and figures (see results/README.md)
  raw_generations.tar.gz     every model output, ungraded; unpack to regrade
docs/                        project proposal and course guidelines
logs/                        Slurm job logs (not committed)
```

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    export PYTHONPATH=src                      # every command runs from the repository root
    python -m pytest -q                        # no GPU needed

`data/` is already built; `python src/dataset.py` rebuilds exactly the same files. For the test
against the official model code: `pip install --no-deps git+https://github.com/talkie-lm/talkie`

## On the GPU

Use a GPU with 40 GB or more. The weights alone take about 27 GB. Allow 170 GB of disk for both
models; the 53 GB originals in the Hugging Face cache can be deleted after the first load. Set
`HF_HOME` and `TALKIE_CACHE` to a disk with room. On NYU Torch, use the job scripts instead
(`scripts/slurm/prepare.sbatch`, then `scripts/slurm/gpu.sbatch <stage> <model>`).

| order | stage | what it gives | for |
|---|---|---|---|
| 1 | `check` (`src/smoke_test_model.py`) | loads, fluent English, speed, memory | sanity |
| 2 | `feasibility` | single operations: can it do them at all? | Greg's first question |
| 3 | `tune` | learning rate chosen on `dev` and `dev_combo`, never on test | soundness |
| 4 | `fewshot` | 0/2/4/8 examples in the prompt | RQ1, RQ2 |
| 5 | `sft` (with `LR=` from step 3) | fine-tuned on 50/200/500 | RQ1, RQ2 |
| 6 | `matched` | the same 2/4/8 examples in the prompt or by fine-tuning, Python and renamed | RQ3 |
| 7 | `renamed` | renamed keywords, few-shot and fine-tuned on 50/500 | RQ3 |
| 8 | `humaneval` | HumanEval pass@1, the external reference point | literature baseline |
| 9 | `reference` (model `hf:Qwen/Qwen2.5-Coder-7B`) | a modern code model, few-shot | upper reference |
| 10 | `seeds` | two more fine-tuning seeds | robustness |
| 11 | `ll_curve` | LISTLANG len: zero-shot, fine-tuned on 50/200/500 | RQ1 on the second benchmark |
| 12 | `ll_splits` | LISTLANG cdc/sco/len/cno/aof: 8 examples in the prompt vs fine-tuned on 500 | RQ2 on the second benchmark |
| 13 | `ll_rq3` | LISTLANG cdc: the same 2/4/8 examples in the prompt or by fine-tuning, Python and renamed | RQ3 on the second benchmark |
| 14 | `ll_seeds` | LISTLANG len: two more seeds at 50/200 | robustness |

LISTLANG results go to `results/listlang/` (`analyze_results.py --raw results/listlang/raw --out results/listlang`,
then `make_figures.py --graded results/listlang/graded.jsonl --out results/listlang/figures`).

Then:

    python src/analyze_results.py        # results/summary.csv, operations.csv, composition.csv, paired.csv
    python src/eval_humaneval.py      # results/humaneval/summary.csv
    python src/make_figures.py          # results/figures/ (figures 1-4, 8 depth, 9 syntax vs correctness)
    python src/report_tables.py  # results/analysis/: syntax vs semantics, generalization gaps, depth,
                             # mastery-conditioned composition, error shares, RQ3 on covered items,
                             # cross-grading with LISTLANG's scorer, real example outputs

`paired.csv` tests differences on the same items (exact McNemar test, Holm-corrected within
each comparison): vintage vs web, prompt vs fine-tuning, Python vs renamed.

## Two benchmarks, one pipeline

The main benchmark is built here (`src/dataset.py`, `src/operations.py`). The second, LISTLANG, was written
by Maanas Lalwani and Saksham Mrig (`src/listlang/`, data in `data/listlang/`; see
`src/listlang/README.md`). `python src/dataset.py --listlang` converts it into the same item format,
and from then on both benchmarks use the same model loading, prompts, LoRA fine-tuning,
sandboxed grading, statistics and figures. Pick one with `--benchmark main` (default) or
`--benchmark listlang-<split>`. Each LISTLANG split has its own training set and three test
parts: `atoms` (single operations), `id` (familiar templates) and `ood` (held-out compositions).
The learning rate (3e-4) was chosen on the main benchmark's dev splits and reused unchanged.
cdc has only 403 training examples, so its "fine-tuned on 500" runs use all 403.

## Test splits (main benchmark)

| split | items | what it tests |
|---|---|---|
| single | 65 | one operation |
| seen | 100 | two operations; structure in training, this exact program not |
| new_combo | 100 | two operations never paired in training |
| new_order | 50 | training has A then B; asks for B then A |
| longer | 100 | three or four operations; each adjacent pair is in training |

`dev` (40 items, single operations and seen pairs) and `dev_combo` (40 items, new_combo structures with parameters that no split contains) are for choosing hyperparameters. Fine-tuning reaches 100% on `dev` at every learning rate tried, so `dev_combo` is the informative one.

The files in `data/` are the dataset used in the experiments. `build()` iterates over sets of strings, so a fresh build depends on `PYTHONHASHSEED`; `src/dataset.py` refuses to overwrite `data/` without `--force`. `python src/dataset.py --dev-combo` recreates `dev_combo.jsonl` from the other files, deterministically.

## Files

`src/operations.py` operations · `src/dataset.py` data and splits · `src/prompting.py` prompts and demonstrations ·
`src/grading.py` runs and grades programs · `src/talkie_model.py` model, generation, LoRA ·
`src/run_inference.py` few-shot runs and copy baselines · `src/train_lora.py` fine-tuning · `src/analyze_results.py` tables · `src/report_tables.py` analysis tables for the report · `src/listlang/` the second benchmark
and tests · `src/eval_humaneval.py` HumanEval · `src/make_figures.py` figures · `src/smoke_test_model.py` first GPU check

## Know before interpreting

- Seeds: every condition a seed can change has seeds 0, 1 and 2 (`scripts/run_experiments.sh seeds`, `seeds200`,
  `ll_seeds`, `seeds_all`, `reference_seeds`). For fine-tuning the seed changes LoRA initialisation
  and batch order (the training examples are always the first N); for covering prompts it changes
  which demonstrations are drawn. Zero-shot and fixed prompts (the first k examples) are deterministic
  under greedy decoding, so they have one run by construction. Tables report mean ± sd over seeds.

- `copy_edit` (copy the nearest demonstration, change the numbers) scores 100% on `seen` with
  covering demonstrations and 0% on `new_combo`, `new_order` and `longer`. So `seen` alone does
  not show learning.
- Reverse, sort, sum, max, count and keep-even take no number, so each has only one
  single-operation program. Fine-tuned models have trained on it (`in_train` in the data).
  In few-shot prompts those operations are only demonstrated inside two-step programs.
- Every operation has one fixed English wording, so this tests composition, not paraphrase.
- Fine-tuning uses the zero-shot prompt format. Only keywords are renamed in the `renamed`
  dialect; `sorted`, `sum`, `max` and `len` are not.
- Model code and tokenizer are adapted from the official talkie repository (Apache-2.0).
- HumanEval here is pass@1 with greedy decoding; the talkie report gives pass@100, so the numbers
  are not directly comparable. Qwen2.5-Coder was trained on code (and may have seen HumanEval):
  it is a reference point, not a controlled comparison.
