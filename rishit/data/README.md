# Data

These files are the dataset used in every experiment. Do not regenerate them: a fresh build
depends on `PYTHONHASHSEED`, so `src/dataset.py` refuses to overwrite them without `--force`.
One item per line (JSON). Each item has the instruction, the reference program, test inputs
with expected outputs, its operation structure (e.g. `sort+take`) and its split.

## Main benchmark (13 list operations)

| file | items | use |
|---|---|---|
| `train.jsonl` | 500 | training pool: 58 single operations + 442 two-step programs; fine-tuning on N uses the first N |
| `dev.jsonl` | 40 | learning-rate selection (single operations and seen pairs) |
| `dev_combo.jsonl` | 40 | learning-rate selection on unseen pairs (the informative one) |
| `single.jsonl` | 65 | test: one operation |
| `seen.jsonl` | 100 | test: two operations, structure seen in training |
| `new_combo.jsonl` | 100 | test: two operations never paired in training |
| `new_order.jsonl` | 50 | test: a trained pair in the reverse order |
| `longer.jsonl` | 100 | test: three (50) or four (50) operations |

## LISTLANG (second benchmark, written by Maanas Lalwani and Saksham Mrig)

- `listlang/<split>_s0/`: the original files, as the LISTLANG generator wrote them
  (`train`, `test_id`, `test_ood`, `atoms_eval`, `meta.json`).
- `ll_<split>_{train,id,ood,atoms}.jsonl`: the same items converted to this project's format by
  `python src/dataset.py --listlang`.

| split | what is held out | training items |
|---|---|---|
| `len` | depth 3 after training on depth 1-2 | 767 |
| `cdc` | pairs of concept families never combined in training | 403 |
| `sco` | a trained pair of concepts in the opposite order | 517 |
| `cno` | operations seen only alone in training, now inside compositions | 652 |
| `aof` | "mirror" operations absent from training (e.g. `filter_lt_k`, whose twin `filter_gt_k` is trained) | 552 |

## Other

- `HumanEval.jsonl.gz`: OpenAI HumanEval (164 problems), for the external reference point.
