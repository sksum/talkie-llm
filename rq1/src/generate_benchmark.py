"""Provisional RQ1 benchmark. Standard library only; does not modify pilot data.
Run from project root: python src/generate_benchmark.py
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

SEED = 42
# Each family has two familiar structures. This is NOT an RQ2 structural split.
# The reference calculation is separate from the rendered Python program.
TEMPLATES = [
    ("add_multiply", "arithmetic", "int", ["add", "multiply"],
     lambda a,b: f"Add {a} to integer x, then multiply the result by {b}.",
     lambda a,b: f"    return (x + {a}) * {b}",
     lambda x,a,b: (x+a)*b),
    ("subtract_modulo", "arithmetic", "int", ["subtract", "modulo"],
     lambda a,b: f"Subtract {a} from integer x, then return the remainder modulo {b} (Python modulo).",
     lambda a,b: f"    return (x - {a}) % {b}",
     lambda x,a,b: (x-a)%b),
    ("remainder_compare", "comparison", "int", ["modulo", "greater_equal"],
     lambda a,b: f"Return True if integer x modulo {b} is at least {a}, otherwise False.",
     lambda a,b: f"    return x % {b} >= {a}",
     lambda x,a,b: x%b>=a),
    ("quotient_compare", "comparison", "int", ["floor_divide", "less_than"],
     lambda a,b: f"Floor-divide integer x by {b}. Return True if the quotient is less than {a}, otherwise False.",
     lambda a,b: f"    return x // {b} < {a}",
     lambda x,a,b: x//b<a),
    ("threshold_offset", "conditional", "int", ["greater_equal", "if_else", "add", "subtract"],
     lambda a,b: f"If integer x is at least {a}, add {b} to x. Otherwise subtract {b} from x.",
     lambda a,b: f"    if x >= {a}:\n        return x + {b}\n    else:\n        return x - {b}",
     lambda x,a,b: x+b if x>=a else x-b),
    ("divisible_offset", "conditional", "int", ["modulo", "equal", "if_else", "add", "negate"],
     lambda a,b: f"If integer x is divisible by {b}, return x plus {a}. Otherwise return negative x.",
     lambda a,b: f"    if x % {b} == 0:\n        return x + {a}\n    else:\n        return -x",
     lambda x,a,b: x+a if x%b==0 else -x),
    ("loop_remainders", "loop", "int", ["range", "for", "add", "modulo", "accumulate"],
     lambda a,b: f"For i from 0 through {a-1} inclusive, compute (x + i) modulo {b}. Return the sum of these remainders, for integer x.",
     lambda a,b: f"    total = 0\n    for i in range({a}):\n        total += (x + i) % {b}\n    return total",
     lambda x,a,b: sum((x+i)%b for i in range(a))),
    ("loop_quotients", "loop", "int", ["range", "for", "subtract", "floor_divide", "accumulate"],
     lambda a,b: f"For i from 0 through {a-1} inclusive, floor-divide (x - i) by {b}. Return the sum of these quotients, for integer x.",
     lambda a,b: f"    total = 0\n    for i in range({a}):\n        total += (x - i) // {b}\n    return total",
     lambda x,a,b: sum((x-i)//b for i in range(a))),
    ("filter_and_shift", "list", "list[int]", ["filter", "greater_equal", "add", "append"],
     lambda a,b: f"Given a list x of integers, keep elements at least {b}, add {a} to each kept element, and return the resulting list in the original order.",
     lambda a,b: f"    result = []\n    for v in x:\n        if v >= {b}:\n            result.append(v + {a})\n    return result",
     lambda x,a,b: [v+a for v in x if v>=b]),
    ("filter_and_weighted_sum", "list", "list[int]", ["filter", "less_than", "multiply", "sum"],
     lambda a,b: f"Given a list x of integers, multiply every element less than {a} by {b}, and return the sum of those products. Return 0 if none qualify.",
     lambda a,b: f"    total = 0\n    for v in x:\n        if v < {a}:\n            total += v * {b}\n    return total",
     lambda x,a,b: sum(v*b for v in x if v<a)),
]


def parameter_pool(name):
    if name == "remainder_compare":
        return [(a,b) for b in range(3,41) for a in range(1,b)]
    if name == "quotient_compare":
        return [(a,b) for a in range(1,21) for b in range(2,21)]
    if name.startswith("loop_"):
        return [(a,b) for a in range(2,10) for b in range(2,31)]
    return [(a,b) for a in range(1,31) for b in range(2,31)]


def probes(kind):
    # Fixed semantic fingerprint inputs: a duplicate screen, not a proof of equivalence.
    if kind == "int":
        return list(range(-80, 421))
    return [[]] + [[v] for v in range(-40,61)] + [[-5,0,1,5,10,20,40], [40,20,10,5,1,0,-5], [5,5,5]]


def inputs_for(kind, a, b, rng):
    if kind == "int":
        values = {-31,-1,0,1,a-1,a,a+1,b-1,b,b+1,a*b-1,a*b,a*b+1}
        while len(values)<20:
            values.add(rng.randint(-120, 650))
        return sorted(values)
    return [[], [0], [-2,-1], [a-1,a,a+1], [b-1,b,b+1],
            [b,b,b], [a,a,a], [30,-30,0,2], [a+1,b-1,a-1,b+1],
            [rng.randint(-30,50) for _ in range(5)],
            [rng.randint(-30,50) for _ in range(8)],
            [rng.randint(-30,50) for _ in range(3)]]


def json_key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/benchmark_v1")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    per_template = {}
    fingerprints = set()
    for name, family, kind, operations, instruction, body, reference in TEMPLATES:
        candidates = parameter_pool(name)
        rng.shuffle(candidates)
        rows = []
        for a,b in candidates:
            fingerprint = (kind, json_key([reference(x,a,b) for x in probes(kind)]))
            if fingerprint in fingerprints:
                continue
            fingerprints.add(fingerprint)
            tests = [{"input": x, "expected": reference(x,a,b)} for x in inputs_for(kind,a,b,rng)]
            rows.append({"id": f"{name}_{len(rows):03d}", "instruction": instruction(a,b),
                         "program": "def solve(x):\n" + body(a,b), "family": family,
                         "input_type": kind, "operations": operations, "template": name,
                         "parameters": {"a":a,"b":b}, "tests": tests})
            if len(rows) == 70:
                break
        if len(rows) != 70:
            raise RuntimeError(f"Insufficient unique tasks for {name}: {len(rows)}")
        per_template[name] = rows

    # Round-robin: nested prefixes have equal representation from every template.
    def balanced(start,end):
        return [per_template[name][i] for i in range(start,end) for name in per_template]
    train = balanced(0,50)
    validation = balanced(50,55)
    test = balanced(55,70)
    full = train + validation + test
    for field in ("id", "instruction", "program"):
        assert len({r[field] for r in full}) == len(full), field
    splits = {"train_50":train[:50], "train_200":train[:200], "train_500":train,
              "validation":validation, "test_familiar":test}
    for name, rows in splits.items():
        write_jsonl(out / (name+".jsonl"), rows)
        print(name, len(rows), dict(sorted(Counter(r["family"] for r in rows).items())))
    manifest = {"seed":SEED, "status":"provisional RQ1 familiar-template benchmark",
                "test_policy":"same templates, disjoint instances; not a compositional holdout",
                "fingerprint_policy":"deduplicated on fixed probe inputs; not proof of semantic uniqueness",
                "counts": {name:len(rows) for name,rows in splits.items()},
                "sha256": {name: hashlib.sha256((out/(name+".jsonl")).read_bytes()).hexdigest() for name in splits}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Unique tasks: {len(full)}; saved in {out}")


if __name__ == "__main__":
    main()
