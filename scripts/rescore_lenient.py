#!/usr/bin/env python3
"""Lenient post-hoc rescore: execute free-form generated Python against each
item's I/O tests, regardless of canonical-template parsing.

Applies to pythonic and renamed cells (renamed is inverse-mapped first).
Sandbox: whitelisted builtins, no imports, 1s alarm per program. Run on the
eval box or any machine with the results/ tree + data/ suites.
"""
import json
import glob
import pathlib
import signal
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from listlang.core import _rename_text, _INV_RENAME  # noqa: E402

SAFE = {"sorted": sorted, "sum": sum, "len": len, "max": max, "min": min,
        "abs": abs, "range": range, "list": list, "reversed": reversed,
        "True": True, "False": False}


class Timeout(Exception):
    pass


def _alarm(_s, _f):
    raise Timeout()


def run_candidate(code: str, tests) -> bool:
    if "def f(" not in code:
        return False
    if any(b in code for b in ("import", "__", "open(", "exec", "eval", "while")):
        return False
    env = {"__builtins__": SAFE}
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(1)
        exec(compile(code, "<gen>", "exec"), env)  # noqa: S102 (sandboxed, research box)
        f = env.get("f")
        if not callable(f):
            return False
        for xs, want in tests:
            got = f(list(xs))
            if isinstance(want, list):
                if not isinstance(got, list) or list(got) != want:
                    return False
            else:
                if isinstance(got, bool) or got != want:
                    return False
        return True
    except Exception:
        return False
    finally:
        signal.alarm(0)


def main(res_glob="results/*/summary.json"):
    out_rows = []
    for sp in sorted(glob.glob(str(ROOT / res_glob))):
        cell = pathlib.Path(sp).parent
        s = json.load(open(sp))
        cfg = s["config"]
        if cfg["dialect"] not in ("pythonic", "renamed"):
            continue
        suite = pathlib.Path(cfg["suite"])
        if not suite.exists():  # path from another machine: rebase onto ROOT/data
            suite = ROOT / "data" / pathlib.Path(cfg["suite"]).name
        tests_by_id = {}
        for part_file in (cfg["part"] + ".jsonl", "atoms_eval.jsonl"):
            p = suite / part_file
            if p.exists():
                for line in open(p):
                    it = json.loads(line)
                    tests_by_id[it["item_id"]] = it["tests"]
        n = strict = lenient = 0
        n_main = strict_main = lenient_main = 0
        for line in open(cell / "generations.jsonl"):
            g = json.loads(line)
            tests = tests_by_id.get(g["item_id"])
            if tests is None:
                continue
            code = g["gen"]
            if cfg["dialect"] == "renamed":
                code = _rename_text(code, _INV_RENAME)
            ok = run_candidate(code, tests)
            is_atom_lane = g["item_id"].startswith("atom-") and cfg["part"] != "atoms_eval"
            n += 1
            strict += g["exec_pass"]
            lenient += ok
            if not is_atom_lane:
                n_main += 1
                strict_main += g["exec_pass"]
                lenient_main += ok
        row = {"cell": cell.name, "part": cfg["part"], "n_main": n_main,
               "strict": round(strict_main / max(n_main, 1), 4),
               "lenient": round(lenient_main / max(n_main, 1), 4)}
        out_rows.append(row)
        print(f"{row['cell']:38s} n={n_main:3d} strict={row['strict']:.3f} lenient={row['lenient']:.3f}")
    with open(ROOT / "results" / "lenient_rescore.json", "w") as f:
        json.dump(out_rows, f, indent=1)
    print("wrote results/lenient_rescore.json")


if __name__ == "__main__":
    main()
