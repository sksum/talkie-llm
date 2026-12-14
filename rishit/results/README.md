# Results

Everything here is produced by the code in `src/` from the raw model outputs.

## Naming

One run = one model, task, keyword dialect, number of demonstrations k, demonstration mode,
fine-tuning size and seed. Raw output files are named the same way:

    talkie-1930_program_python_k8_covering_sft0_seed1.jsonl
    model       task    dialect k  mode     N    seed

- `k0_none_sftN`: fine-tuned on the first N training examples, then tested zero-shot.
- `kK_covering_sft0`: K demonstrations in the prompt, chosen to cover the test item's operations
  where possible; the seed changes which ones are drawn.
- `kK_fixed_sft0`: the first K training examples in the prompt (the same ones used for
  fine-tuning on K, for the matched RQ3 comparison); deterministic, so one seed.
- dialects: `python`, `renamed` (Python keywords renamed), and the header ablation
  `python-plainheader` and `renamed-pyheader`.

## Files

| path | contents |
|---|---|
| `summary.csv` | accuracy per run and test split, 95% bootstrap interval (clustered by structure), valid-syntax rate, error counts |
| `paired.csv` | paired comparisons on the same items: exact McNemar test, Holm-corrected within each comparison family |
| `operations.csv` | accuracy per operation |
| `composition.csv` | accuracy on composites of mastered operations vs. the independence prediction |
| `figures/` | fig1 few-shot, fig2 fine-tuning curve, fig3 error types, fig4 RQ3, fig8 depth, fig9 syntax vs correctness |
| `analysis/` | report tables: `syntax_semantic`, `gaps` (generalization gaps), `depth`, `depth_ops`, `mastery`, `errors`, `rq3_covered`, `cross_grade` (our grader vs. LISTLANG's), `examples.md` (real outputs) |
| `humaneval/` | HumanEval outputs and `summary.csv` (pass@1, greedy) |
| `listlang/` | the same tables for LISTLANG; `figures/` fig5 curve, fig6 splits, fig7 RQ3 |
| `listlang_lr1e-4/` | LISTLANG len, fine-tuned on 200 at learning rate 1e-4 instead of 3e-4 |
| `tune/lr*/` | learning-rate selection on `dev` and `dev_combo` (3e-4 chosen) |
| `raw_generations.tar.gz` | every raw model output |

## Regrading from scratch

    tar xzf results/raw_generations.tar.gz
    export PYTHONPATH=src
    python src/analyze_results.py
    python src/analyze_results.py --raw results/listlang/raw --out results/listlang
    python src/make_figures.py
    python src/make_figures.py --graded results/listlang/graded.jsonl --out results/listlang/figures
    python src/report_tables.py

Grading runs every program in a subprocess, so the first command takes a few minutes.
