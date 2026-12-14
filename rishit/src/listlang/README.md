# LISTLANG (second benchmark)

Written by Maanas Lalwani and Saksham Mrig for this project, copied here unchanged
(except the import path in `build_benchmark.py`). It generates list programs over 20
operations in six concept families and five ExeDec-style composition splits:

| split | test_ood asks for |
|---|---|
| cdc | pairs of concept families never combined in training |
| sco | a trained pair of concepts in the opposite order |
| len | depth 3 after training on depth 1-2 |
| cno | operations that appear only alone (depth 1) in training, now inside compositions |
| aof | "mirror" operations absent from training entirely (e.g. `filter_lt_k`, `agg_min`, whose twins `filter_gt_k`, `agg_max` are trained) |

`data/listlang/<split>_s0/` holds the files used in the experiments (`train`, `test_id`,
`test_ood`, `atoms_eval`, `meta.json`). Train files rebuild identically with
`python listlang/build_benchmark.py`; test files depend on PYTHONHASHSEED, so the shipped
files are the dataset. `python dataset.py --listlang` converts them into this project's
item format (`data/ll_<split>_{train,id,ood,atoms}.jsonl`); everything after that (prompts,
fine-tuning, grading, statistics, figures) is the same code as for the main benchmark.
