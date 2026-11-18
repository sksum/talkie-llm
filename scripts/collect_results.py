#!/usr/bin/env python3
"""Aggregate all results/*/summary.json into one TSV + markdown table."""
import glob
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                    pathlib.Path(__file__).resolve().parents[1] / "results")
rows = []
for p in sorted(glob.glob(str(root / "*" / "summary.json"))):
    s = json.load(open(p))
    name = pathlib.Path(p).parent.name
    part = s.get("part", {})
    rows.append({
        "run": name, "n": part.get("n"),
        "syntax": part.get("syntax_valid"), "pass": part.get("exec_pass"),
        "sem|syn": part.get("semantics_given_syntax"),
        "comp_gap": part.get("comp_gap"),
        "copy_d": s.get("mean_copy_distance"),
        "errors": json.dumps(part.get("errors", {})),
    })
if not rows:
    print("no summaries under", root)
    sys.exit(0)

cols = ["run", "n", "syntax", "pass", "sem|syn", "comp_gap", "copy_d"]
w = max(len(r["run"]) for r in rows) + 1


def fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else ("-" if v is None else str(v))


print(f"{'run':{w}s} " + " ".join(f"{c:>8s}" for c in cols[1:]))
for r in rows:
    print(f"{r['run']:{w}s} " + " ".join(f"{fmt(r[c]):>8s}" for c in cols[1:]))

with open(root / "all_results.tsv", "w") as f:
    f.write("\t".join(cols + ["errors"]) + "\n")
    for r in rows:
        f.write("\t".join(fmt(r[c]) for c in cols) + "\t" + r["errors"] + "\n")
print("\nwrote", root / "all_results.tsv")
