"""Few-shot prompt construction for base LMs."""
from __future__ import annotations

import random

PREAMBLE = {
    "pythonic": ("Below are worked examples. Each instruction is followed by a short "
                 "program in a small programming language that carries it out.\n\n"),
    "neutral": ("Below are worked examples. Each instruction is followed by a short "
                "recipe in a fixed form of plain words that carries it out.\n\n"),
    "renamed": ("Below are worked examples. Each instruction is followed by a short "
                "program in a small programming language that carries it out.\n\n"),
}

STOP_SEQS = ["\nInstruction:", "\n\nInstruction"]


def format_pair(item: dict, dialect: str, with_target: bool) -> str:
    s = f"Instruction: {item['nl']}\nProgram:\n"
    if with_target:
        s += item["programs"][dialect] + "\n\n"
    return s


def build_prompt(test_item: dict, demos: list[dict], dialect: str,
                 preamble: bool = True) -> str:
    parts = [PREAMBLE[dialect]] if preamble else []
    for d in demos:
        parts.append(format_pair(d, dialect, True))
    parts.append(format_pair(test_item, dialect, False))
    return "".join(parts)


def select_demos(policy: str, k: int, test_item: dict, train: list[dict],
                 rng: random.Random) -> list[dict]:
    """Demo policies (An et al. 2023 factors):
    atoms_only      k depth-1 items covering the test item's ops when possible
    mixed           half atoms covering ops, half random compositions from train
    similar         k same-depth train items with maximal op overlap (never same template)
    random          k random train items
    """
    atoms = [d for d in train if d["depth"] == 1]
    comps = [d for d in train if d["depth"] > 1]
    test_ops = [o["name"] for o in test_item["ops"]]

    def cover_atoms(n):
        out, used = [], set()
        pool = atoms[:]
        rng.shuffle(pool)
        for op in test_ops:  # one atom per needed op, in random order of pool
            for d in pool:
                if d in out:
                    continue
                if d["ops"][0]["name"] == op and op not in used:
                    out.append(d)
                    used.add(op)
                    break
        while len(out) < n and pool:
            d = pool.pop()
            if d not in out:
                out.append(d)
        return out[:n]

    if policy == "atoms_only":
        out = cover_atoms(k)
    elif policy == "mixed":
        a = cover_atoms(max(1, k // 2))
        pool = comps[:]
        rng.shuffle(pool)
        out = a + pool[: k - len(a)]
    elif policy == "similar":
        def score(d):
            ops_d = {o["name"] for o in d["ops"]}
            return (len(ops_d & set(test_ops)), -abs(d["depth"] - test_item["depth"]))
        pool = [d for d in comps if list(d["template"]) != list(test_item["template"])] or comps
        pool = sorted(pool, key=score, reverse=True)[: max(k * 4, 8)]
        rng.shuffle(pool)
        out = pool[:k]
    elif policy == "random":
        pool = train[:]
        rng.shuffle(pool)
        out = pool[:k]
    else:
        raise ValueError(policy)
    rng.shuffle(out)
    return out
