# RQ1 — Sample Efficiency

Contributor: Maanas Lalwani  
Project: *Can a 1930 Language Model Learn to Program? Low-Data Acquisition of Programming Rules in Vintage vs. Modern LMs* (NYU NLP final project).

## Overview

RQ1 asks how efficiently vintage and modern Talkie acquire executable programming patterns as the number of supervised examples increases. The primary experiment uses the team's LISTLANG length-generalization (LEN) split in the Pythonic dialect. A separate synthetic Python benchmark measures familiar-template generalization as a supplementary experiment.

**Status:** All 32 planned LISTLANG evaluation cells and all 8 supplementary Python conditions completed. The multi-seed analyzer reported `No issues detected.` The checked-in tables and figures are final for this experimental scope.

## Results at a glance

### Primary benchmark: LISTLANG (LEN)

Execution pass@1 (%) on the headline subset, excluding tasks marked `has_shorter_equiv`. Values at 50 and 200 examples are the mean ± sample standard deviation across seeds 0, 1, and 2. Budgets 0 and 500 have one run (seed 0); no across-seed SD is estimated for those budgets.

| Unique training examples | Vintage ID | Modern ID | Vintage OOD | Modern OOD |
|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.00 | 0.00 | 0.00 |
| 50 | 48.05 ± 7.75 | 60.69 ± 4.14 | 19.03 ± 5.72 | 44.03 ± 5.06 |
| 200 | 87.59 ± 4.78 | 97.24 ± 2.76 | 69.82 ± 2.58 | 79.50 ± 9.63 |
| 500 | 98.62 | 100.00 | 87.50 | 91.55 |

![LISTLANG learning curves](figures/rq1_learning_curves.png)

Modern minus vintage execution accuracy (percentage points):

| Budget | ID gap | OOD gap | Matched-seed wins (ID / OOD) |
|---:|---:|---:|---:|
| 50 | 12.64 ± 3.80 | 25.00 ± 3.10 | 3/3, 3/3 |
| 200 | 9.66 ± 5.52 | 9.68 ± 9.14 | 3/3, 3/3 |
| 500 | 1.38 | 4.05 | 1/1, 1/1 |

Modern Talkie has higher pass@1 in all 14 matched nonzero-budget model comparisons across the two test sets. The mean gap is largest at 50 examples and smaller at 200. The 500-example seed-0 comparison suggests further convergence; it does not establish convergence across seeds.

### Syntax and semantics on OOD tasks

| Budget | Vintage syntax | Modern syntax | Vintage correct given syntax | Modern correct given syntax |
|---:|---:|---:|---:|---:|
| 50 | 44.26% | 75.68% | 42.44% | 58.11% |
| 200 | 92.68% | 92.23% | 75.32% | 86.12% |
| 500 | 96.96% | 96.28% | 90.24% | 95.09% |

Intermediate-budget values are means of per-seed rates, not rates calculated by pooling predictions. At higher budgets, syntax validity is similar but modern Talkie remains more accurate conditional on producing a valid program. Operation selection is an important residual error category. See `results/multiseed/per_seed_headline.csv` for error counts.

![Syntax and semantics](figures/rq1_syntax_semantics.png)

![Performance gap and generalization ratio](figures/rq1_generalization.png)

### Supplementary Python benchmark

Greedy execution pass@1 on 150 held-out familiar-template tasks per model and budget (seed 42):

| Budget | Vintage | Modern |
|---:|---:|---:|
| 0 | 0/150 (0%) | 0/150 (0%) |
| 50 | 150/150 (100%) | 150/150 (100%) |
| 200 | 150/150 (100%) | 150/150 (100%) |
| 500 | 150/150 (100%) | 150/150 (100%) |

Both models also achieve 100% syntax validity at every nonzero budget, with perfect execution on all five tested programming families. This is a ceiling effect on the ten familiar templates, not evidence that the models are equally capable on unseen structures or equally sample-efficient below 50 examples.

The earlier feasibility pilot used 15 training examples and 5 held-out tasks over three epochs: both models improved from 0/5 to 5/5 correct. Pilot results are kept separate from the full experiments.

## Experimental setup

### Models and environment

Both checkpoints are approximately 13B-parameter base models, using their respective tokenizers. The experiments use pinned Hugging Face conversions:

| Model | Repository | Revision |
|---|---|---|
| Vintage | `xlr8harder/talkie-1930-13b-base-tf` | `7cf020702ef7fd68ac16c85aaea389206ded519e` |
| Modern | `xlr8harder/talkie-web-13b-base-tf` | `963f2bba0c3fceacb69f57f671015ca3eb162808` |

NYU Torch environment: Python 3.12.16, PyTorch 2.11.0+cu128, Transformers 5.8.0, PEFT 0.22.0, BitsAndBytes 0.51.0. The runners request one NVIDIA L40S or H200 GPU for LISTLANG; supplementary runs used L40S. Check the cluster allocation and installed environment before reproducing. The runners use custom model code (`trust_remote_code=True`); inspect the pinned code before executing it.

### Primary benchmark: LISTLANG

The shared benchmark lives at repository root in `data/len_s0/`, with the team's implementation in `src/listlang/` and `scripts/`. RQ1 uses only LEN, not the other compositional splits.

- 767 available training tasks, 150 ID tasks, 300 OOD tasks, and 136 atomic evaluation tasks (first 100 used for OOD diagnostics).
- LEN holds out longer program compositions. Headline evaluation uses 145 ID and 296 OOD tasks after excluding shorter-equivalent items; all-item results are retained separately.
- For each training seed, shuffle the same training pool and select nested prefixes of 50, 200 and 500 tasks as applicable. Both models receive the same ordered example IDs at each matched seed and budget.
- The dataset and evaluation seed remain fixed at 0. Training seeds 1 and 2 vary subset selection and Trainer randomness at budgets 50 and 200, rather than regenerating the benchmark.
- The manifest preflight checks unique IDs, training subset sizes, ordered IDs, vocabulary and training file hashes, token exposure, and absence of sequence truncation. The multi-seed analyzer verifies matching training manifests before comparing models.

### Supplementary Python benchmark

Located in `rq1/data/benchmark_v1/`.

- 700 unique synthetic programming tasks: 500 training, 50 validation and 150 familiar-template test tasks.
- Five families: arithmetic, comparison, conditional, loop and list; ten structural templates.
- Family-balanced nested training subsets of 50, 200 and 500 examples.
- 12,880 validated reference execution tests across the 700 tasks.
- Prompt includes the `def solve(x):` function prefix. Generated continuation is evaluated without program repair using the restricted AST-based Python evaluator in `src/evaluator_v2.py`.

### Training and decoding

| Setting | LISTLANG | Supplementary Python |
|---|---|---|
| Budgets | 0, 50, 200, 500 | 0, 50, 200, 500 |
| Training seeds | 0 at every budget; 1 and 2 at 50/200 | 42 |
| Training method | QLoRA | QLoRA |
| Quantization / compute | NF4 double quantization / BF16 | NF4 double quantization / BF16 |
| Evaluation precision | BF16 base + adapter (if trained) | NF4 base, BF16 compute |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | 16 / 32 / 0.05 |
| Learning rate | 1e-4 | 2e-4 |
| Microbatch / accumulation | 1 / 8 | 1 / 3 |
| Epochs (50/200/500) | 10 / 6 / 4 | 3 / 3 / 3 |
| Decoding | Greedy, zero demonstrations, SFT-format prompt | Greedy, function-prefix prompt |
| Maximum new tokens | 96 | 128 |

LoRA targets are `attn_query`, `attn_key`, `attn_value`, `attn_resid`, `mlp_gate`, `mlp_linear`, and `mlp_resid`. LISTLANG smoke tests reported 62,341,120 trainable parameters (~0.4672% of all parameters). The LISTLANG trainer uses cosine learning-rate scheduling, approximately 10% warmup, gradient checkpointing, prompt-label masking and a maximum training sequence length of 320 tokens. Budget 0 has no supervised updates. Each budget starts from the base checkpoint rather than continuing training from a smaller budget.

LISTLANG uses the shared `run_sft.py`, `run_many.py` and scorer, with an RQ1-specific generation wrapper (`listlang/run_rq1_eval.py`). This wrapper groups prompts of equal token length (up to eight per group), preserves token ID 0, stops at EOT 65535, and retains the team's output extraction. The same wrapper is used for every primary RQ1 condition. Other team experiments using different decoding or training settings should not be treated as identical runs.

## Evaluation and statistical analysis

- **Execution pass@1:** fraction of greedy outputs that pass every reference test for their task.
- **Syntax validity:** fraction successfully parsed by the benchmark evaluator.
- **Semantics given syntax:** correct outputs divided by parsed outputs; undefined if none parse.
- **OOD/ID ratio:** OOD pass@1 divided by ID pass@1, computed per seed; undefined when ID accuracy is zero.
- **Atomic mastery:** an operation is considered mastered when at least one fresh atomic instance is solved. Compositionality gap is one minus execution accuracy among tasks whose constituent operations satisfy this definition. The eligible task set may differ across models/runs.
- **Errors:** parse failures, wrong operation set, wrong operation order, constant errors and other execution mismatches (team scorer categories).
- **Uncertainty:** Wilson 95% intervals describe per-run test-item accuracy; exact McNemar tests compare paired predictions on the same tasks. They are exploratory item-level comparisons, not tests of training-seed robustness. Test items share structural templates, so independent-item assumptions may overstate precision.
- **Training variability:** sample SD across three runs at budgets 50/200, without treating repeated predictions on the same tasks as independent. The figures show seed SD, not Wilson intervals. Budget 0/500 are single-run points.

## Repository map

Paths below are relative to `rq1/` unless otherwise noted.

| Path | Purpose |
|---|---|
| `data/benchmark_v1/` | Supplementary Python dataset and manifest |
| `src/generate_benchmark.py` | Deterministic dataset generator |
| `src/evaluator_v2.py` | Restricted Python execution evaluator |
| `src/run_rq1.py` | Supplementary training and evaluation |
| `scripts/run_rq1.sbatch` | Supplementary Torch runner |
| `listlang/run_rq1_eval.py` | Corrected LISTLANG decoder and dataset preflight |
| `listlang/run_rq1_len.sbatch` | Primary seed-0 runner |
| `listlang/run_rq1_repeat.sbatch` | Repeat runs at seeds 1 and 2 |
| `listlang/listlang_smoke.sbatch` | LISTLANG GPU compatibility check |
| `listlang/analyze_rq1.py` | Per-seed metrics, paired tests and validation |
| `listlang/analyze_rq1_seeds.py` | Matched-seed validation and aggregation |
| `listlang/plot_rq1_final.py` | Reproducible plotting from saved CSV |
| `results/multiseed/per_seed_headline.csv` | All 32 validated headline evaluation cells |
| `results/multiseed/seed_summary.csv` | Means and sample SD by condition |
| `results/multiseed/seed_gaps.csv` | Matched-seed modern–vintage differences |
| `results/multiseed/s0/`, `s1/`, `s2/` | Per-seed all-item/headline/excluded-item metrics, paired tests, ratios and status |
| `results/listlang/` | Seed-0 analysis snapshot |
| `results/python/outputs/` | Eight supplementary JSON summaries |
| `results/pilot/` | Earlier pilot summaries |
| `figures/` | Vector PDFs, PNG previews and figure metrics |

## Reproduction

### 1. Regenerate figures (CPU only)

From the `talkie-llm` repository root, with Python and Matplotlib installed:

```bash
python3 rq1/listlang/plot_rq1_final.py \
  --input rq1/results/multiseed/per_seed_headline.csv \
  --out rq1/figures
```

Expected: `PASS: 32 cells; figures and metrics saved to rq1/figures`. This uses the checked-in aggregate data and does not require model weights, raw generations or a GPU.

### 2. Validate the supplementary dataset

From `rq1/`:

```bash
python src/evaluator_v2.py --validate data/benchmark_v1
python src/run_rq1.py --check-data
```

To reproduce a supplementary GPU run, use the following inside an allocated GPU environment with the pinned model snapshots already cached in `HF_HOME`:

```bash
python -u src/run_rq1.py --model vintage --budget 50 \
  --output outputs/reproduce_vintage_50
```

Repeat for `vintage` and `modern` at budgets 0, 50, 200 and 500 with unique output directories. The original Slurm runner is `scripts/run_rq1.sbatch`; it requires adapting account and scratch paths for another user.

### 3. Reproduce LISTLANG training on Torch

The original runs used a staging copy of the shared LISTLANG repository at `/scratch/ml10092/talkie-listlang`, with its `data/`, `src/`, `scripts/`, and `vocabs/` directories and installed dependencies. The RQ1 files in `rq1/listlang/` were placed inside that staging copy's `scripts/` directory. The supplemental Python runner used `/scratch/ml10092/talkie-programming` and its `.venv`.

For another user, adapt the hard-coded Slurm account, scratch paths, virtual environment, cache path and pinned snapshot paths in the `.sbatch` files. Install the team's LISTLANG package in the environment, and cache the two checkpoints before enabling offline mode. From the staging root, ensure `logs/` exists and run the CPU checks:

```bash
mkdir -p logs
python scripts/run_rq1_eval.py --self-test
python scripts/run_rq1_eval.py --check-data --vocab vocabs/talkie_1930_vocab.txt
python scripts/run_rq1_eval.py --check-data --vocab vocabs/talkie_web_vocab.txt
python scripts/analyze_rq1.py --self-test
python scripts/analyze_rq1_seeds.py --self-test
```

Submit the primary matrix (example commands; use fresh output directories/job IDs):

```bash
for model in vintage modern; do
  sbatch scripts/run_rq1_len.sbatch "$model" 0 50 200
  sbatch scripts/run_rq1_len.sbatch "$model" 500
  for seed in 1 2; do
    sbatch scripts/run_rq1_repeat.sbatch "$model" "$seed" 50 200
  done
done
```

Do not submit duplicate completed conditions into an existing analysis tree: the analyzer rejects ambiguous cells rather than silently picking a run. Run from a clean staging directory when reproducing the matrix.

### 4. Analyze raw LISTLANG outputs (CPU only)

From the staging root after training and evaluation:

```bash
python scripts/analyze_rq1_seeds.py
python scripts/plot_rq1_final.py \
  --input analysis/rq1_multiseed/per_seed_headline.csv \
  --out analysis/rq1_multiseed/figures
```

Expected validation: `Validated headline cells: 32/32` and `No issues detected.` in `analysis/rq1_multiseed/issues.txt`.

The intermediate per-seed analyzers also list conditions not planned for seeds 1 and 2 as missing (budgets 0 and 500). This is expected; the final multi-seed validator uses the intended 32-cell matrix.

### Original job provenance

| Job ID | Experiment |
|---|---|
| 26361117 | Earlier QLoRA feasibility pilot |
| 26414550 | LISTLANG compatibility test |
| 26403087 / 26403151 | Python vintage / modern, all budgets |
| 26419400 / 26419402 | LISTLANG vintage / modern, seed 0, budgets 0/50/200 |
| 26439716 / 26439738 | LISTLANG vintage / modern, seed 0, budget 500 |
| 26440423 / 26440424 | LISTLANG vintage / modern, seed 1, budgets 50/200 |
| 26440425 / 26440426 | LISTLANG vintage / modern, seed 2, budgets 50/200 |

The repository currently includes aggregate results and figure inputs. Original per-task predictions, run configuration JSONs, training manifests, logs and adapter weights were generated on Torch. Raw prediction and manifest archival is a separate step; do not assume these are in GitHub simply because the aggregate CSVs are tracked. Adapter weights and full checkpoints are not needed to regenerate the published figures.

## Interpretation and limitations

The experiments demonstrate that vintage Talkie can learn the tested programming patterns and generalize to longer LISTLANG compositions under limited supervised training. Modern Talkie performs better on LEN at matched nonzero budgets, especially at 50 examples. More supervision is associated with a narrower observed gap. The supplementary Python benchmark saturates much earlier for both models.

- The comparison is between two pretrained checkpoints, not an intervention isolating programming-code exposure. Their pretraining corpora and tokenizers differ.
- Training budgets count unique examples, not tokens or optimizer updates. Token exposure differs by model, and LISTLANG epoch counts differ by budget. The experiment measures sample efficiency under this specific training schedule.
- Only three training runs are available at 50/200 and one at 500. The team's SFT script initializes adapters before explicitly applying the Trainer seed; these runs are not guaranteed fully deterministic initialization replications.
- RQ1 covers one LISTLANG compositional split and one dialect; generalization to other splits and dialects is addressed separately by the team.
- Zero-shot failure may reflect inability to follow the output format as well as lack of task competence. Execution success is relative to finite test suites, not formal proof of program equivalence.
- The supplementary Python evaluator supports a restricted subset of Python and tests familiar structural templates. Its ceiling effect prevents distinguishing relative sample efficiency below 50 examples.
- Atomic mastery is a deliberately weak operational criterion, and the conditional compositionality gap is not directly comparable when the eligible task sets differ.

See the team-level documentation and final paper for RQ2/RQ3, shared benchmark details and broader conclusions.
