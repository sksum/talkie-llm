# RQ1 - Sample Efficiency

Contributor: Maanas Lalwani

## Overview

Independent synthetic Python program-synthesis benchmark
and validated QLoRA infrastructure for vintage and modern
13B Talkie models on NYU Torch.

LISTLANG is the proposed primary shared benchmark.
This implementation provides a supplementary experiment.

## Dataset

- 700 unique synthetic programming tasks
- 5 families: arithmetic, comparison, conditional, loop, list
- 10 structural templates
- Nested training budgets: 50, 200, 500
- 50 validation examples
- 150 familiar-template test examples
- 12,880 validated reference execution tests

## Pilot Results

15 training examples, 5 held-out examples, 3 epochs.

| Model | Zero-shot | Fine-tuned |
|---|---|---|
| Vintage Talkie | 0/5 | 5/5 |
| Modern Talkie | 0/5 | 5/5 |

Pilot results establish pipeline feasibility, not
compositional generalization.

## Validation

From the rq1 directory:

    python src/evaluator_v2.py --validate data/benchmark_v1
    python src/run_rq1.py --check-data

## Environment

- NVIDIA L40S GPU
- PyTorch 2.11.0
- Transformers 5.8.0
- PEFT 0.22.0
- BitsAndBytes 0.51.0
- NF4 QLoRA

Slurm scripts require user-specific path and account changes.

## Limitations

The Python benchmark measures familiar-template
generalization, not unseen structural compositions.
The evaluator supports a restricted subset of Python.
Full benchmark results are not yet verified.
