"""Analysis tables for the report, from graded outputs. Needs no GPU; run after analyze_results.py.

    python report_tables.py                 # writes results/analysis/*.csv and examples.md

Tables
  syntax_semantic.csv  syntax validity, accuracy among valid programs, and accuracy, by condition
  gaps.csv             seen minus new_combo / new_order / longer (main) and id minus ood (LISTLANG)
  depth.csv            accuracy by program depth: 1, 2 seen, 2 unseen, 2 reversed, 3, 4
  depth_ops.csv        how often each operation occurs at depth 3 and 4, and its accuracy there
  mastery.csv          composition restricted to operations mastered alone, at 60/80/100% thresholds
  errors.csv           share of all generations in each error category
  rq3_covered.csv      RQ3 matched budget, restricted to items whose operations the first k examples show
  cross_grade.csv      LISTLANG len outputs graded by this project's grader and by LISTLANG's own scorer
  examples.md          real outputs illustrating typical errors
Means are over seeds; sd is the standard deviation over seeds (blank with one seed).
"""

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from dataset import load

OUT = Path("results/analysis")
TALKIE = ["talkie-1930", "talkie-web"]
CONDITIONS = [("zero-shot", 0, "none", 0), ("prompt k=2", 2, "covering", 0), ("prompt k=4", 4, "covering", 0),
              ("prompt k=8", 8, "covering", 0)] + [(f"fine-tuned N={n}", 0, "none", n) for n in (2, 4, 8, 50, 200, 500)]


def read(path):
    return [json.loads(line) for line in open(path)]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def over_seeds(rows, value):
    """Mean and sd over seeds of value(rows of one seed)."""
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    vals = [v for v in (value(rs) for _, rs in sorted(by_seed.items())) if v is not None]
    if not vals:
        return None, None, 0
    return mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None), len(vals)


def f(x, pct=True):
    return "" if x is None else (f"{100 * x:.1f}" if pct else f"{x:.3f}")


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def select(rows, model, k, mode, sft, dialect="python", task="program"):
    return [r for r in rows if r["model"] == model and r["k"] == k and r["mode"] == mode
            and r["sft"] == sft and r["dialect"] == dialect and r["task"] == task]


def syntax_semantic(rows):
    out = []
    for model in TALKIE:
        for name, k, mode, sft in CONDITIONS:
            rs = select(rows, model, k, mode, sft)
            if not rs:
                continue
            syn = over_seeds(rs, lambda x: mean(r["syntax_ok"] for r in x))
            sem = over_seeds(rs, lambda x: mean(r["passed"] for r in x if r["syntax_ok"]))
            acc = over_seeds(rs, lambda x: mean(r["passed"] for r in x))
            out.append({"model": model, "condition": name, "seeds": acc[2],
                        "syntax_valid_%": f(syn[0]), "syntax_sd": f(syn[1]),
                        "correct_given_valid_%": f(sem[0]), "correct_given_valid_sd": f(sem[1]),
                        "accuracy_%": f(acc[0]), "accuracy_sd": f(acc[1])})
    return out


def split_acc(rs, split):
    return mean(r["passed"] for r in rs if r["split"] == split)


def gaps(rows, ll_rows):
    out = []
    for model in TALKIE:
        for name, k, mode, sft in CONDITIONS:
            rs = select(rows, model, k, mode, sft)
            if not rs:
                continue
            row = {"benchmark": "main", "model": model, "condition": name}
            for gap, split in (("combination", "new_combo"), ("order", "new_order"), ("length", "longer")):
                m, sd, n = over_seeds(rs, lambda x: split_acc(x, "seen") - split_acc(x, split))
                row[f"{gap}_gap_pp"], row[f"{gap}_sd"] = f(m), f(sd)
            row["seeds"] = n
            out.append(row)
    for model in TALKIE:
        for name, k, mode, sft in [c for c in CONDITIONS if c[0] in ("prompt k=8",)] + [
                (f"fine-tuned N={n}", 0, "none", n) for n in (50, 200, 500)]:
            rs = select(ll_rows, model, k, mode, sft)
            for s in ("len", "cdc", "sco", "cno", "aof"):
                part = [r for r in rs if r["split"].startswith(f"ll_{s}_")]
                if not part:
                    continue
                m, sd, n = over_seeds(part, lambda x: split_acc(x, f"ll_{s}_id") - split_acc(x, f"ll_{s}_ood"))
                out.append({"benchmark": f"listlang-{s}", "model": model, "condition": name,
                            "combination_gap_pp": "", "combination_sd": "", "order_gap_pp": "", "order_sd": "",
                            "length_gap_pp": f"id-ood {f(m)}", "length_sd": f(sd), "seeds": n})
    return out


def bucket(r):
    return {"single": "1", "seen": "2 seen", "new_combo": "2 unseen", "new_order": "2 reversed"}.get(
        r["split"], str(r["depth"]))


BUCKETS = ["1", "2 seen", "2 unseen", "2 reversed", "3", "4"]


def depth(rows):
    out = []
    for model in TALKIE:
        for name, k, mode, sft in CONDITIONS:
            rs = select(rows, model, k, mode, sft)
            if not rs:
                continue
            row = {"model": model, "condition": name}
            for b in BUCKETS:
                m, sd, n = over_seeds(rs, lambda x: mean(r["passed"] for r in x if bucket(r) == b))
                row[f"depth {b}"], row[f"depth {b} sd"] = f(m), f(sd)
            row["seeds"] = n
            out.append(row)
    return out


def depth_ops(rows):
    """Operation mix of the longer split, and per-operation accuracy there (fine-tuned N=500)."""
    items = load("longer")
    out = []
    ops = sorted({o for i in items for o in i["structure"].split("+")})
    for op in ops:
        row = {"operation": op}
        for d in (3, 4):
            row[f"items_depth{d}"] = sum(op in i["structure"].split("+") for i in items if i["depth"] == d)
        for model in TALKIE:
            rs = [r for r in select(rows, model, 0, "none", 500) if r["split"] == "longer"
                  and op in r["structure"].split("+")]
            row[f"{model} N=500 acc_%"] = f(mean(r["passed"] for r in rs))
        out.append(row)
    return out


def mastery(rows):
    out = []
    for model in TALKIE:
        for name, k, mode, sft in [c for c in CONDITIONS if c[0] in ("prompt k=8", "fine-tuned N=8",
                                                                      "fine-tuned N=50", "fine-tuned N=500")]:
            rs = select(rows, model, k, mode, sft)
            for threshold in (0.6, 0.8, 1.0):
                by_seed = defaultdict(list)
                for r in rs:
                    by_seed[r["seed"]].append(r)
                res = defaultdict(list)
                for seed_rows in by_seed.values():
                    single = defaultdict(list)
                    for r in seed_rows:
                        if r["split"] == "single":
                            single[r["structure"]].append(r["passed"])
                    rate = {op: mean(v) for op, v in single.items()}
                    mastered = {op for op, v in rate.items() if v >= threshold - 1e-9}
                    kept = [r for r in seed_rows if r["split"] != "single"
                            and set(r["structure"].split("+")) <= mastered]
                    res["mastered"].append(len(mastered))
                    res["eligible"].append(len(kept))
                    if kept:
                        res["actual"].append(mean(r["passed"] for r in kept))
                        res["independent"].append(mean(math.prod(rate[o] for o in r["structure"].split("+"))
                                                       for r in kept))
                out.append({"model": model, "condition": name, "threshold_%": int(threshold * 100),
                            "seeds": len(by_seed), "ops_mastered_of_13": f(mean(res["mastered"]), False),
                            "eligible_composites_of_350": f(mean(res["eligible"]), False),
                            "actual_%": f(mean(res["actual"])), "independence_baseline_%": f(mean(res["independent"])),
                            "extra_gap_pp": f(mean(res["independent"]) - mean(res["actual"]))
                            if res["actual"] else ""})
    return out


ERRORS = ["passed", "no_function", "syntax", "wrong_signature", "runtime", "timeout", "did_nothing",
          "skipped_step", "wrong_order", "wrong_number", "other_wrong", "wrong_dialect", "forbidden"]


def errors(rows):
    out = []
    for model in TALKIE:
        for name, k, mode, sft in [c for c in CONDITIONS if c[0] in ("zero-shot", "prompt k=8",
                                                                      "fine-tuned N=50", "fine-tuned N=500")]:
            rs = select(rows, model, k, mode, sft)
            c = Counter("passed" if r["passed"] else r["error"].split(":")[0] for r in rs)
            out.append({"model": model, "condition": name, "n": len(rs),
                        **{e: f(c[e] / len(rs)) for e in ERRORS}})
    return out


def rq3_covered(rows):
    train = load("train")
    out = []
    for model in TALKIE:
        for dialect in ("python", "renamed"):
            for k in (2, 4, 8):
                shown = {o for t in train[:k] for o in t["structure"].split("+")}
                for how, kk, mode, sft in (("prompt", k, "fixed", 0), ("fine-tuned", 0, "none", k)):
                    rs = select(rows, model, kk, mode, sft, dialect)
                    covered = lambda r: set(r["structure"].split("+")) <= shown
                    acc = lambda keep: over_seeds(rs, lambda x: mean(r["passed"] for r in x if keep(r)))
                    out.append({"model": model, "dialect": dialect, "k": k, "method": how,
                                "seeds": len({r["seed"] for r in rs}), "ops_shown_of_13": len(shown),
                                "items_covered": sum(covered(r) for r in rs if r["seed"] == rs[0]["seed"]),
                                "acc_all_%": f(acc(lambda r: True)[0]), "acc_all_sd": f(acc(lambda r: True)[1]),
                                "acc_covered_%": f(acc(covered)[0]), "acc_covered_sd": f(acc(covered)[1]),
                                "acc_uncovered_%": f(acc(lambda r: not covered(r))[0])})
    return out


def cross_grade(ll_rows):
    """Does the grader explain differences from the LISTLANG team code? Same outputs, both scorers."""
    from listlang.metrics import score_output
    originals = {}
    for part in ("test_id", "test_ood"):
        for line in open(f"data/listlang/len_s0/{part}.jsonl"):
            d = json.loads(line)
            originals[f"ll-len-{d['item_id']}"] = d
    groups = defaultdict(list)
    for r in ll_rows:
        if r["split"] in ("ll_len_id", "ll_len_ood") and r["k"] == 0 and r["dialect"] == "python":
            theirs = score_output(originals[r["id"]], r["code"] or r["output"], "pythonic")["exec_pass"]
            groups[r["model"], r["sft"], r["split"]].append({**r, "theirs": theirs})
    out = []
    for (model, sft, split), rs in sorted(groups.items()):
        ours = over_seeds(rs, lambda x: mean(r["passed"] for r in x))
        theirs = over_seeds(rs, lambda x: mean(r["theirs"] for r in x))
        out.append({"model": model, "fine_tuned_on": sft, "split": split, "seeds": ours[2],
                    "this_grader_%": f(ours[0]), "listlang_grader_%": f(theirs[0]),
                    "outputs_disagreeing": sum(r["passed"] != r["theirs"] for r in rs), "outputs": len(rs)})
    return out


def examples(rows):
    def block(r, title):
        return (f"### {title}\n\nCondition: {r['model']}, {r['dialect']}, "
                f"{'k=' + str(r['k']) + ' ' + r['mode'] if r['k'] else 'fine-tuned on ' + str(r['sft'])}"
                f" (seed {r['seed']}), split {r['split']}, grade: "
                f"{'pass' if r['passed'] else r['error']}\n\nInstruction: {r['instruction']}\n\n"
                f"Model output:\n```python\n{(r['code'] or r['output']).rstrip()}\n```\n\n"
                f"Reference:\n```python\n{r['expected'].rstrip()}\n```\n")

    def first(pred):
        return next(r for r in sorted(rows, key=lambda r: r["id"]) if pred(r))

    md = ["# Real model outputs (selected automatically by the rules in report_tables.py)\n"]
    md.append(block(first(lambda r: r["model"] == "talkie-1930" and r["sft"] == 500 and r["seed"] == 0
                          and r["dialect"] == "python" and r["error"] == "other_wrong" and r["split"] == "longer"),
                    "1. Valid syntax, wrong behaviour (talkie-1930, fine-tuned, longer program)"))
    md.append(block(first(lambda r: r["model"] == "talkie-1930" and r["sft"] == 500 and r["seed"] == 0
                          and r["dialect"] == "python" and r["error"] in ("skipped_step", "wrong_order")),
                    "2. Skipped or reordered step (talkie-1930, fine-tuned on 500)"))
    web = {(r["id"]): r for r in rows if r["model"] == "talkie-web" and r["k"] == 8 and r["mode"] == "covering"
           and r["task"] == "program" and r["dialect"] == "renamed" and r["passed"]}
    py = first(lambda r: r["model"] == "talkie-web" and r["k"] == 8 and r["mode"] == "covering"
               and r["task"] == "program" and r["dialect"] == "python" and r["error"] == "wrong_signature"
               and r["id"] in web)
    md.append(block(py, "3a. Extra parameter in Python (talkie-web, 8 examples in the prompt)"))
    md.append(block(web[py["id"]], "3b. The same item with renamed keywords: correct"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "examples.md").write_text("\n".join(md))
    print(f"wrote {OUT / 'examples.md'}")


if __name__ == "__main__":
    rows = read("results/graded.jsonl")
    ll_rows = read("results/listlang/graded.jsonl")
    write("syntax_semantic.csv", syntax_semantic(rows))
    write("gaps.csv", gaps(rows, ll_rows))
    write("depth.csv", depth(rows))
    write("depth_ops.csv", depth_ops(rows))
    write("mastery.csv", mastery(rows))
    write("errors.csv", errors(rows))
    write("rq3_covered.csv", rq3_covered(rows))
    write("cross_grade.csv", cross_grade(ll_rows))
    examples(rows)
