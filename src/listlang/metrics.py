"""Scoring: execution pass, syntax validity, comp-gap, copy distance, error taxonomy."""
from __future__ import annotations

import collections

from .core import parse_program
from .gen import item_program


def levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def copy_distance(gen_text: str, references: list[str]) -> float:
    """Min normalized token edit distance to any reference program text."""
    g = gen_text.split()
    best = 1.0
    for r in references:
        rt = r.split()
        if not g and not rt:
            return 0.0
        d = levenshtein(g, rt) / max(len(g), len(rt), 1)
        best = min(best, d)
    return best


def score_output(item: dict, gen_text: str, dialect: str) -> dict:
    """Score one generation against one item."""
    res = {"item_id": item["item_id"], "parsed": False, "exec_pass": False,
           "error": None, "pred_template": None}
    p = parse_program(gen_text, dialect)
    if p is None:
        res["error"] = "parse_fail"
        return res
    res["parsed"] = True
    res["pred_template"] = list(p.template())
    gold = item_program(item)
    try:
        ok = all(p.run(list(xs)) == out for xs, out in item["tests"])
    except Exception:
        ok = False
    res["exec_pass"] = bool(ok)
    if not ok:
        gold_ops = [o["name"] for o in item["ops"]]
        pred_ops = list(p.template())
        if sorted(pred_ops) == sorted(gold_ops) and pred_ops != gold_ops:
            res["error"] = "right_ops_wrong_order"
        elif pred_ops == gold_ops:
            res["error"] = "constant_error"
        elif set(pred_ops) != set(gold_ops):
            res["error"] = "wrong_op_set"
        else:
            res["error"] = "exec_mismatch_other"
    return res


def aggregate(rows: list[dict], items_by_id: dict, atom_pass: dict | None = None) -> dict:
    """rows: one per (item, sample). Greedy = one sample.
    atom_pass: op_name -> bool (model solved >=1 fresh atom instance of op)."""
    n = len(rows)
    out = {"n": n}
    if n == 0:
        return out
    out["syntax_valid"] = sum(r["parsed"] for r in rows) / n
    out["exec_pass"] = sum(r["exec_pass"] for r in rows) / n
    parsed = [r for r in rows if r["parsed"]]
    out["semantics_given_syntax"] = (sum(r["exec_pass"] for r in parsed) / len(parsed)) if parsed else 0.0
    out["errors"] = dict(collections.Counter(r["error"] for r in rows if r["error"]))
    if atom_pass is not None:
        mastered = [r for r in rows
                    if all(atom_pass.get(o["name"], False)
                           for o in items_by_id[r["item_id"]]["ops"])]
        out["n_atoms_mastered"] = len(mastered)
        if mastered:
            out["comp_gap"] = 1.0 - sum(r["exec_pass"] for r in mastered) / len(mastered)
    return out


def atom_mastery(atom_rows: list[dict], atoms_by_id: dict) -> dict:
    """op_name -> solved at least one fresh atom instance."""
    per_op = collections.defaultdict(list)
    for r in atom_rows:
        op = atoms_by_id[r["item_id"]]["ops"][0]["name"]
        per_op[op].append(r["exec_pass"])
    return {op: any(v) for op, v in per_op.items()}


def atom_accuracy(atom_rows: list[dict], atoms_by_id: dict) -> dict:
    per_op = collections.defaultdict(list)
    for r in atom_rows:
        op = atoms_by_id[r["item_id"]]["ops"][0]["name"]
        per_op[op].append(r["exec_pass"])
    return {op: sum(v) / len(v) for op, v in per_op.items()}
