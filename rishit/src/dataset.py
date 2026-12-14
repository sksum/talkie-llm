"""Build the dataset: nested training examples plus test splits.

    python dataset.py            # writes data/*.jsonl

Test splits
  single     one operation
  seen       two operations, structure is in training, but this exact program is not
  new_combo  two operations that never occur together in training, in either order
  new_order  training has A then B; the test asks for B then A
  longer     three or four operations, where every adjacent pair is in training
"dev" looks like single+seen. Use it, not the test splits, to choose hyperparameters.
"dev_combo" uses new_combo structures with programs (parameters) that no split contains,
so fine-tuning settings can be chosen for composition without using any test item. It is made from the files on disk: python dataset.py --dev-combo

The files in data/ are the dataset used in the experiments. build() iterates over sets of
strings, so a fresh build depends on PYTHONHASHSEED; dataset.py will not overwrite data/.
"""

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from operations import OPS, code, instruction, run, structure, valid_structure

DATA = Path(__file__).resolve().parent.parent / "data"
TEST_SPLITS = ["single", "seen", "new_combo", "new_order", "longer"]
LISTLANG_SPLITS = ["len", "cdc", "sco", "cno", "aof"]
LISTLANG_PARTS = {"train": "train", "test_id": "id", "test_ood": "ood", "atoms_eval": "atoms"}
# The test splits of each benchmark. Each LISTLANG split has its own training set.
BENCHMARKS = {"main": TEST_SPLITS,
              **{f"listlang-{s}": [f"ll_{s}_atoms", f"ll_{s}_id", f"ll_{s}_ood"] for s in LISTLANG_SPLITS}}
ALL_SPLITS = [s for splits in BENCHMARKS.values() for s in splits]
N_SEEN_STRUCTURES = 24
N_TESTS = 10


def random_list(rng):
    return [rng.randint(0, 30) for _ in range(rng.randint(5, 9))]


_probe_rng = random.Random(12345)
PROBES = [random_list(_probe_rng) for _ in range(150)]
_signatures = {}


def signature(program):
    """What the program does on fixed inputs. Equal signatures = same behaviour."""
    if program not in _signatures:
        _signatures[program] = json.dumps([run(program, xs) for xs in PROBES])
    return _signatures[program]


def shortened(program):
    """The program with each single step left out."""
    return [program[:i] + program[i + 1:] for i in range(len(program))]


def is_meaningful(program):
    """Every step matters: leaving any one out changes the behaviour."""
    return all(signature(p) != signature(program) for p in shortened(program))


def make_tests(program, rng):
    """Inputs on which the program is defined, varied, and distinguishable from near misses."""
    rivals = [p for p in shortened(program) if valid_structure(structure(p))]
    rivals += [p for p in itertools.permutations(program)
               if p != program and valid_structure(structure(p))
               and signature(p) != signature(program)]
    for _ in range(50):
        inputs = [xs for xs in (random_list(rng) for _ in range(60))
                  if run(program, xs) not in (None, [])][:N_TESTS]
        outputs = [run(program, xs) for xs in inputs]
        if (len(inputs) == N_TESTS and len({str(o) for o in outputs}) >= 4
                and all([run(r, xs) for xs in inputs] != outputs for r in rivals)):
            return [[xs, out] for xs, out in zip(inputs, outputs)]
    return None


def programs_of(names):
    """All meaningful parameter choices for a structure."""
    choices = itertools.product(*(OPS[n].ks for n in names))
    return [p for p in (tuple(zip(names, ks)) for ks in choices) if is_meaningful(p)]


def choose_seen_structures(pairs, rng):
    """Pick the two-op structures used in training so that each op is well represented."""
    big = [s for s in pairs if len(pairs[s]) >= 12]  # need enough distinct programs
    middle = [n for n in OPS if not OPS[n].reduces]
    for _ in range(1000):
        chosen, first, last = [], Counter(), Counter()
        while len(chosen) < N_SEEN_STRUCTURES:
            # Only one order of each pair, so that the other order can be tested.
            taken = {frozenset(s) for s in chosen}
            free = [s for s in rng.sample(big, len(big)) if frozenset(s) not in taken]
            best = min(free, key=lambda s: first[s[0]] + last[s[1]] + (first + last)[s[0]]
                       + (first + last)[s[1]])
            chosen.append(best)
            first[best[0]] += 1
            last[best[1]] += 1
        if (all(first[n] >= 1 and last[n] >= 1 and first[n] + last[n] >= 3 for n in middle)
                and all(last[n] >= 2 for n in OPS if OPS[n].reduces)):
            return set(chosen)
    raise RuntimeError("no balanced choice of structures found; try another seed")


def balanced_sample(pools, n, rng, used):
    """Round-robin over structures, never repeating a behaviour already in `used`."""
    pools = {s: rng.sample(ps, len(ps)) for s, ps in pools.items()}
    order = rng.sample(sorted(pools), len(pools))
    picked = []
    while len(picked) < n and any(pools.values()):
        for s in order:
            while pools[s]:
                program = pools[s].pop()
                if signature(program) in used:
                    continue
                tests = make_tests(program, rng)
                if tests is None:
                    continue
                used.add(signature(program))
                picked.append((program, tests))
                break
            if len(picked) == n:
                break
    if len(picked) < n:
        print(f"warning: wanted {n} programs, found {len(picked)}")
    return picked


def order_training(singles, pairs, n, rng):
    """Order examples so that every prefix (2, 4, 8, 50, ...) is as balanced as possible."""
    singles, pairs = rng.sample(singles, len(singles)), rng.sample(pairs, len(pairs))
    op_uses, structure_uses, out = Counter(), Counter(), []
    while len(out) < n and (singles or pairs):
        pool = singles if (len(out) % 3 == 0 and singles) or not pairs else pairs
        best = min(pool, key=lambda pt: (structure_uses[structure(pt[0])],
                                         sum(op_uses[o] for o in structure(pt[0]))))
        pool.remove(best)
        op_uses.update(structure(best[0]))
        structure_uses[structure(best[0])] += 1
        out.append(best)
    return out


def build(seed=0, n_train=500, n_test=100, n_order=50, per_op=5):
    rng = random.Random(seed)
    single_pool = {(n,): programs_of((n,)) for n in OPS}
    pairs = {s: programs_of(s) for s in itertools.permutations(OPS, 2) if valid_structure(s)}
    pairs = {s: ps for s, ps in pairs.items() if ps}
    seen = choose_seen_structures(pairs, rng)
    seen_groups = {frozenset(s) for s in seen}
    used, splits = set(), {}

    # single: ops without a parameter have one program, so it is necessarily in training too.
    single = []
    for s, ps in single_pool.items():
        held_out = rng.sample(ps, max(1, min(per_op, len(ps) // 3)))
        for rep in range(per_op):  # repeats get different demonstrations
            program = held_out[rep % len(held_out)]
            single.append((program, make_tests(program, rng)))
        if len(ps) > 1:
            used.update(signature(p) for p in held_out)
    splits["single"] = single

    splits["seen"] = balanced_sample({s: pairs[s] for s in seen}, n_test, rng, used)
    splits["new_combo"] = balanced_sample(
        {s: ps for s, ps in pairs.items() if frozenset(s) not in seen_groups}, n_test, rng, used)
    splits["new_order"] = balanced_sample(
        {s: [p for p in ps if signature(p) != signature(p[::-1])] for s, ps in pairs.items()
         if s[::-1] in seen and s not in seen}, n_order, rng, used)

    longer = []
    for depth in (3, 4):
        chains = {}
        for s in itertools.permutations(OPS, depth):
            if valid_structure(s) and all(p in seen for p in zip(s, s[1:])):
                draws = {tuple((n, rng.choice(OPS[n].ks)) for n in s) for _ in range(12)}
                chains[s] = [p for p in sorted(draws, key=str) if is_meaningful(p)]
        longer += balanced_sample(chains, n_test // 2, rng, used)
    splits["longer"] = longer

    dev = balanced_sample({s: ps for s, ps in single_pool.items() if len(ps) > 5}, 10, rng, used)
    dev += balanced_sample({s: pairs[s] for s in seen}, 30, rng, used)
    splits["dev"] = dev

    train_singles = balanced_sample(single_pool, 10_000, rng, used)
    train_pairs = balanced_sample({s: pairs[s] for s in seen}, n_train, rng, used)
    splits["train"] = order_training(train_singles, train_pairs, n_train, rng)

    train_behaviour = {signature(p) for p, _ in splits["train"]}
    return {name: [{
        "id": f"{name}-{i}", "split": name, "program": program,
        "structure": "+".join(structure(program)), "depth": len(program),
        "instruction": instruction(program), "code": code(program), "tests": tests,
        "in_train": name != "train" and signature(program) in train_behaviour,
    } for i, (program, tests) in enumerate(items)] for name, items in splits.items()}


def train_split(split_or_benchmark):
    """The training set that goes with a test split or benchmark name."""
    name = split_or_benchmark
    if name.startswith("listlang-"):
        return f"ll_{name.removeprefix('listlang-')}_train"
    if name.startswith("ll_"):
        return f"ll_{name.split('_')[1]}_train"
    return "train"


def make_listlang():
    """Convert the LISTLANG files (data/listlang/) into this project's item format.

    program holds (operation, first constant) pairs: only the names are used, for choosing
    demonstrations. Items flagged has_shorter_equiv (a shorter program behaves the same)
    are left out of the test parts, as in the LISTLANG design.
    """
    out = {}
    for s in LISTLANG_SPLITS:
        for part, short in LISTLANG_PARTS.items():
            name = f"ll_{s}_{short}"
            rows = [json.loads(line) for line in (DATA / "listlang" / f"{s}_s0" / f"{part}.jsonl").open()]
            if part != "train":
                rows = [r for r in rows if not r["has_shorter_equiv"]]
            out[name] = [{
                "id": f"ll-{s}-{r['item_id']}", "split": name, "source": "listlang",
                "program": tuple((op["name"], op["args"][0][1] if op["args"] else None) for op in r["ops"]),
                "structure": "+".join(r["template"]), "depth": r["depth"], "instruction": r["nl"],
                "code": r["programs"]["pythonic"].rstrip() + "\n", "tests": r["tests"],
                "in_train": False} for r in rows]
    return out


def make_dev_combo(n=40, seed=1000):
    """Dev items for composition: new_combo structures, programs that no split contains."""
    items = [i for f in sorted(DATA.glob("*.jsonl")) if f.stem != "dev_combo" for i in load(f.stem)]
    used = {signature(i["program"]) for i in items}
    structures = sorted({tuple(step[0] for step in i["program"]) for i in items
                         if i["split"] == "new_combo"})
    pools = {s: [p for p in programs_of(s) if signature(p) not in used] for s in structures}
    picked = balanced_sample({s: ps for s, ps in pools.items() if ps}, n, random.Random(seed), used)
    train_behaviour = {signature(i["program"]) for i in items if i["split"] == "train"}
    return [{"id": f"dev_combo-{k}", "split": "dev_combo", "program": program,
             "structure": "+".join(structure(program)), "depth": len(program),
             "instruction": instruction(program), "code": code(program), "tests": tests,
             "in_train": signature(program) in train_behaviour}
            for k, (program, tests) in enumerate(picked)]


def load(split):
    """Read one split, with programs as tuples again."""
    items = [json.loads(line) for line in (DATA / f"{split}.jsonl").open()]
    for item in items:
        item["program"] = tuple(tuple(step) for step in item["program"])
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--dev-combo", action="store_true", help="add data/dev_combo.jsonl")
    ap.add_argument("--listlang", action="store_true", help="convert data/listlang/ into data/ll_*.jsonl")
    ap.add_argument("--force", action="store_true", help="overwrite the existing dataset")
    args = ap.parse_args()
    if args.listlang:
        for name, items in make_listlang().items():
            with (DATA / f"{name}.jsonl").open("w") as f:
                f.writelines(json.dumps(item) + "\n" for item in items)
            print(f"{name:14} {len(items):4} items, {len({i['structure'] for i in items}):3} structures")
        raise SystemExit
    if args.dev_combo:
        items = make_dev_combo()
        with (DATA / "dev_combo.jsonl").open("w") as f:
            f.writelines(json.dumps(item) + "\n" for item in items)
        print(f"dev_combo {len(items)} items, {len({i['structure'] for i in items})} structures")
        raise SystemExit
    if (DATA / "train.jsonl").exists() and not args.force:
        raise SystemExit("data/ already exists and is the dataset used in the experiments; "
                         "pass --force to rebuild it (the result depends on PYTHONHASHSEED)")
    DATA.mkdir(exist_ok=True)
    data = build(seed=args.seed, n_test=args.n_test, n_order=args.n_test // 2)
    for name, items in data.items():
        with (DATA / f"{name}.jsonl").open("w") as f:
            f.writelines(json.dumps(item) + "\n" for item in items)
        print(f"{name:10} {len(items):4} items, {len({i['structure'] for i in items}):3} structures")
    for n in (2, 4, 8, 50):
        ops = {o for item in data["train"][:n] for o in structure(item["program"])}
        print(f"first {n:2} training examples cover {len(ops)}/{len(OPS)} operations")
