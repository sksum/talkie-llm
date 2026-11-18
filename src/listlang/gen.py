"""Program/item generation with informativeness rejection."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, asdict

from .core import (OPS, LL, LI, II, OpCall, Program, render_program,
                   render_nl, DIALECTS, ExecError)

N_TESTS = 5
MAX_INPUT_TRIES = 200


def sample_input(rng: random.Random) -> list[int]:
    n = rng.randint(4, 7)
    return [rng.randint(-9, 12) for _ in range(n)]


def instantiate(names: list[str], rng: random.Random) -> Program:
    ops = []
    for nm in names:
        spec = OPS[nm]
        args = tuple((p, rng.randint(lo, hi)) for p, (lo, hi) in spec.params)
        ops.append(OpCall(nm, args))
    return Program(ops)


def _runs_clean(p: Program, xs: list[int]):
    try:
        return True, p.run(xs)
    except ExecError:
        return False, None


def _informative(p: Program, tests: list[list[int]]) -> bool:
    outs = [p.run(t) for t in tests]
    # outputs must not be constant across tests
    if all(o == outs[0] for o in outs):
        return False
    # every op must matter: dropping any single op changes some output
    for i in range(len(p.ops)):
        q = Program(p.ops[:i] + p.ops[i + 1:])
        if not q.ops or not q.well_typed():
            continue
        try:
            if all(q.run(t) == p.run(t) for t in tests):
                return False
        except ExecError:
            continue
    return True


def order_sensitive(p: Program, tests: list[list[int]]) -> bool:
    """True if some adjacent swap changes outputs on these tests (or no legal swap exists)."""
    found_legal = False
    for i in range(len(p.ops) - 1):
        q = Program(p.ops[:i] + [p.ops[i + 1], p.ops[i]] + p.ops[i + 2:])
        if not q.well_typed():
            continue
        found_legal = True
        try:
            if any(q.run(t) != p.run(t) for t in tests):
                return True
        except ExecError:
            return True
    return not found_legal


def shorter_equivalent(p: Program, tests: list[list[int]]) -> bool:
    """Depth<=1 semantic collision check (e.g. sorted()[0] == min)."""
    if p.depth() <= 1:
        return False
    outs = [p.run(t) for t in tests]
    want_list = p.returns_list()
    for nm, spec in OPS.items():
        if spec.stage not in (LL, LI):
            continue
        if (spec.stage == LL) != want_list:
            continue
        grids = [range(lo, hi + 1) for _, (lo, hi) in spec.params]
        for vals in itertools.product(*grids):
            q = Program([OpCall(nm, tuple((pn, v) for (pn, _), v in zip(spec.params, vals)))])
            try:
                if [q.run(t) for t in tests] == outs:
                    return True
            except ExecError:
                continue
    return False


def make_tests(p: Program, rng: random.Random):
    tests, tries = [], 0
    while len(tests) < N_TESTS and tries < MAX_INPUT_TRIES:
        tries += 1
        xs = sample_input(rng)
        ok, out = _runs_clean(p, xs)
        if not ok:
            continue
        if any(xs == t for t, _ in tests):
            continue
        tests.append((xs, out))
    if len(tests) < N_TESTS:
        return None
    ins = [t for t, _ in tests]
    if not _informative(p, ins):
        return None
    return tests


@dataclass
class Item:
    item_id: str
    template: tuple[str, ...]
    concepts: tuple[str, ...]
    depth: int
    ops: list[dict]
    nl: str
    programs: dict[str, str]
    tests: list[tuple[list[int], object]]
    returns_list: bool
    order_sensitive: bool
    has_shorter_equiv: bool

    def to_json(self):
        return asdict(self)


def make_item(names: list[str], rng: random.Random, idx: int,
              max_prog_tries: int = 40):
    for _ in range(max_prog_tries):
        p = instantiate(names, rng)
        if not p.well_typed():
            return None
        tests = make_tests(p, rng)
        if tests is None:
            continue
        ins = [t for t, _ in tests]
        nl = render_nl(p, [rng.randrange(4) for _ in p.ops], rng.randrange(2))
        return Item(
            item_id=f"{'-'.join(p.template())}#{idx}",
            template=p.template(),
            concepts=p.concepts(),
            depth=p.depth(),
            ops=[{"name": o.name, "args": list(o.args)} for o in p.ops],
            nl=nl,
            programs={d: render_program(p, d) for d in DIALECTS},
            tests=tests,
            returns_list=p.returns_list(),
            order_sensitive=order_sensitive(p, ins),
            has_shorter_equiv=shorter_equivalent(p, ins),
        )
    return None


def item_program(item: dict) -> Program:
    return Program([OpCall(o["name"], tuple((a, b) for a, b in o["args"]))
                    for o in item["ops"]])


# ---------------- template enumeration ----------------

def _names(concept=None, stage=None):
    return [n for n, s in OPS.items()
            if (concept is None or s.concept == concept)
            and (stage is None or s.stage == stage)]


def templates_depth1() -> list[tuple[str, ...]]:
    return [(n,) for n in OPS if OPS[n].stage in (LL, LI)]


def templates_depth2(stages=((LL, LL), (LL, LI), (LI, II))) -> list[tuple[str, ...]]:
    out = []
    for s1, s2 in stages:
        for a in _names(stage=s1):
            for b in _names(stage=s2):
                if a == b:
                    continue
                t = (a, b)
                if Program([OpCall(x) for x in t]).well_typed() or True:
                    out.append(t)
    # validate typing with dummy instantiation
    valid = []
    for t in out:
        p = Program([OpCall(n, tuple((pn, lo) for pn, (lo, hi) in OPS[n].params)) for n in t])
        if p.well_typed():
            valid.append(t)
    return valid


def templates_depth3() -> list[tuple[str, ...]]:
    stages3 = ((LL, LL, LL), (LL, LL, LI), (LL, LI, II), (LI, II, II))
    out = []
    for st in stages3:
        pools = [_names(stage=s) for s in st]
        for combo in itertools.product(*pools):
            if len(set(combo)) < 3:
                continue
            p = Program([OpCall(n, tuple((pn, lo) for pn, (lo, hi) in OPS[n].params)) for n in combo])
            if p.well_typed():
                out.append(tuple(combo))
    return out


def concept_pair(t: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(OPS[n].concept for n in t)
