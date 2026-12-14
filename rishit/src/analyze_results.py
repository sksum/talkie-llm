"""Grade everything in results/raw and write the tables.

    python analyze_results.py
    python analyze_results.py --raw results/dev/raw --out results/dev

Writes
  graded.jsonl      every output with its grade (read this one for error analysis)
  summary.csv       pass rate, syntax, errors per condition and split
  operations.csv    pass rate for each single operation
  composition.csv   pass rate counting only operations the model has mastered one at a time
  paired.csv        significance tests on the same items: vintage vs web, examples in the
                    prompt vs fine-tuning on the same examples, Python vs renamed keywords
"""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataset import DATA, LISTLANG_SPLITS, load
from grading import grade
from prompting import to_dialect

CONDITION = ["model", "task", "dialect", "k", "mode", "sft", "seed"]
MASTERED = 0.6  # share of single-operation items right for an operation to count as mastered
# Where each benchmark tests single operations, and the splits that combine them.
SINGLE = {"single": ["seen", "new_combo", "new_order", "longer"],
          **{f"ll_{s}_atoms": [f"ll_{s}_id", f"ll_{s}_ood"] for s in LISTLANG_SPLITS}}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def interval(rows, n=1000):
    """95% bootstrap interval, resampling structures since items sharing one are not independent."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["structure"]].append(r["passed"])
    groups, rng = list(groups.values()), random.Random(0)
    means = sorted(mean(x for g in rng.choices(groups, k=len(groups)) for x in g) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def fmt(x):
    return "" if x is None else f"{x:.3f}"


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def grade_all(raw_dir):
    items = {i["id"]: i for p in sorted(DATA.glob("*.jsonl")) for i in load(p.stem)}
    rows = [json.loads(line) for p in sorted(Path(raw_dir).glob("*.jsonl")) for line in p.open()]

    def grade_row(row):
        item = items[row["id"]]
        result = grade(item, row["output"], row["task"], row["dialect"])
        demos = {to_dialect(items[d]["code"], row["dialect"]).strip() for d in row["demo_ids"]
                 if d != row["id"]}
        return {**row, **result, "structure": item["structure"], "depth": item["depth"],
                "instruction": item["instruction"], "expected": item["code"],
                "copied_demo": (result["code"] or "").strip() in demos}

    with ThreadPoolExecutor() as pool:
        return list(pool.map(grade_row, rows))


def summarize(groups):
    out = []
    for (condition, split), rows in sorted(groups.items(), key=str):
        low, high = interval(rows)
        valid = [r for r in rows if r["syntax_ok"]]
        errors = Counter(r["error"].split(":")[0] for r in rows if r["error"])
        is_code = condition[1] != "answer"
        out.append({**dict(zip(CONDITION, condition)), "split": split, "n": len(rows),
                    "pass": fmt(mean(r["passed"] for r in rows)), "low": fmt(low), "high": fmt(high),
                    "syntax_ok": fmt(len(valid) / len(rows)) if is_code else "",
                    "pass_if_syntax_ok": fmt(mean(r["passed"] for r in valid)) if is_code else "",
                    "copied_demo": fmt(mean(r["copied_demo"] for r in rows)) if is_code else "",
                    "pass_any_signature": fmt(mean(r.get("pass_any_signature", r["passed"])
                                                   for r in rows)) if is_code else "",
                    "errors": " ".join(f"{e}={n}" for e, n in errors.most_common())})
    return out


def operations(groups):
    """One row per condition, one column per operation."""
    out = []
    for (condition, split), rows in sorted(groups.items(), key=str):
        if split in SINGLE:
            passed = defaultdict(list)
            for r in rows:
                passed[r["structure"]].append(r["passed"])
            out.append({**dict(zip(CONDITION, condition)), "split": split,
                        **{op: fmt(mean(passed[op])) for op in sorted(passed)}})
    return out


def composition(groups):
    """Can the model combine operations it can do one at a time?

    `if_independent` is the product of its single-operation pass rates: what to expect if
    combining them cost nothing extra.
    """
    out = []
    for condition, single_split in sorted({(c, s) for c, _ in groups for s in SINGLE}, key=str):
        single = defaultdict(list)
        for r in groups.get((condition, single_split), []):
            single[r["structure"]].append(r["passed"])
        rate = {op: mean(v) for op, v in single.items()}
        mastered = {op for op, v in rate.items() if v >= MASTERED}
        for split in SINGLE[single_split]:
            rows = groups.get((condition, split), [])
            if not rows or not rate:
                continue
            kept = [r for r in rows if set(r["structure"].split("+")) <= mastered]
            expected = mean(math.prod(rate[op] for op in r["structure"].split("+")) for r in kept)
            low, high = interval(kept) if kept else (None, None)
            out.append({**dict(zip(CONDITION, condition)), "split": split, "ops_mastered": len(mastered),
                        "n_kept": len(kept), "n_total": len(rows),
                        "pass": fmt(mean(r["passed"] for r in kept)), "low": fmt(low), "high": fmt(high),
                        "if_independent": fmt(expected)})
    return out


def mcnemar(a_only, b_only):
    """Exact two-sided McNemar test: do two methods differ on the same items?"""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(ps):
    """Holm's correction for testing many comparisons at once."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def label(c):
    model, task, dialect, k, mode, sft, seed = c
    how = f"{k}-shot {mode}" if k else ("zero-shot" if not sft else "")
    return " ".join(x for x in (model, dialect, how, f"fine-tuned on {sft} (seed {seed})" if sft else "") if x)


def paired(groups):
    """Compare two conditions on exactly the same items."""
    by_condition = defaultdict(dict)
    for (c, split), rows in groups.items():
        if c[1] == "program":
            for r in rows:
                by_condition[c][r["id"]] = (split, r["passed"])
    pairs = []
    for c in by_condition:
        model, task, dialect, k, mode, sft, seed = c
        if model == "talkie-1930":
            pairs.append(("vintage_vs_web", c, ("talkie-web",) + c[1:]))
        if sft and not k:
            pairs.append(("prompt_vs_finetune", (model, task, dialect, sft, "fixed", 0, 0), c))
        if dialect == "renamed":
            pairs.append(("python_vs_renamed", (model, task, "python") + c[3:], c))
        if dialect in ("python-plainheader", "renamed-pyheader"):  # header ablation
            pairs.append(("header_ablation", (model, task, "python") + c[3:], c))
            pairs.append(("header_ablation", (model, task, "renamed") + c[3:], c))
    out = []
    for comparison, a, b in pairs:
        if a not in by_condition or b not in by_condition:
            continue
        shared = sorted(set(by_condition[a]) & set(by_condition[b]))
        for split in sorted({s for s, _ in by_condition[a].values()}) + ["all"]:
            ids = [i for i in shared if split in ("all", by_condition[a][i][0])]
            if not ids:
                continue
            pa = [by_condition[a][i][1] for i in ids]
            pb = [by_condition[b][i][1] for i in ids]
            a_only = sum(x and not y for x, y in zip(pa, pb))
            b_only = sum(y and not x for x, y in zip(pa, pb))
            out.append({"comparison": comparison, "a": label(a), "b": label(b), "split": split,
                        "n": len(ids), "a_pass": fmt(mean(pa)), "b_pass": fmt(mean(pb)),
                        "b_minus_a": fmt(mean(pb) - mean(pa)), "a_only": a_only, "b_only": b_only,
                        "p": mcnemar(a_only, b_only)})
    for comparison in {r["comparison"] for r in out}:
        rows = [r for r in out if r["comparison"] == comparison]
        for r, p in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = f"{p:.3g}"
    for r in out:
        r["p"] = f"{r['p']:.3g}"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    graded = grade_all(args.raw)
    if not graded:
        raise SystemExit(f"no results in {args.raw}")
    with (out / "graded.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in graded)
    groups = defaultdict(list)
    for r in graded:
        groups[tuple(r[c] for c in CONDITION), r["split"]].append(r)
    summary = summarize(groups)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "operations.csv", operations(groups))
    write_csv(out / "composition.csv", composition(groups))
    write_csv(out / "paired.csv", paired(groups))
    for r in summary:
        print(f"{r['model']:12} {r['task']:8} {r['dialect']:8} k={r['k']} {r['mode']:8} sft={r['sft']:<4}"
              f"seed={r['seed']} {r['split']:10} pass={r['pass']} [{r['low']}, {r['high']}] "
              f"syntax={r['syntax_ok'] or '-':5} {r['errors']}")
