"""LISTLANG: a tiny compositional list-processing DSL with three surface dialects.

A program is a typed pipeline over an input list of integers:
    LL* (LI II*)?        (at least one op)
where LL: list->list, LI: list->int (aggregation), II: int->int.

Dialects (same AST, different surface):
  - pythonic: a restricted Python subset (web-twin prior applies)
  - neutral:  English-keyword "recipe" lines (vintage-friendly, prior-reduced)
  - renamed:  pythonic with bijectively renamed keywords/builtins (prior removed)

The interpreter executes the AST directly; no Python exec. Empty-list
aggregation is an ExecError (generator rejects inputs that trigger it).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

DIALECTS = ("pythonic", "neutral", "renamed")

# concepts
MAP, FILTER, REORDER, AGG, ARITH, GUARD = "MAP", "FILTER", "REORDER", "AGG", "ARITH", "GUARD"
# stages
LL, LI, II = "LL", "LI", "II"


class ExecError(Exception):
    pass


@dataclass(frozen=True)
class OpSpec:
    name: str
    concept: str
    stage: str
    params: tuple[tuple[str, tuple[int, int]], ...]  # (param_name, (lo, hi)) inclusive
    fn: Callable  # (value, **params) -> value
    py: str       # pythonic template, {K}/{A} for params
    neutral: str  # neutral-dialect line template
    nl: tuple[str, ...]  # NL instruction fragment variants


def _flt_nonempty(v, what):
    if not v:
        raise ExecError(f"empty list for {what}")
    return v


OPS: dict[str, OpSpec] = {}


def _op(*a, **kw):
    spec = OpSpec(*a, **kw)
    OPS[spec.name] = spec
    return spec


# ---------------- MAP (LL) ----------------
_op("map_double", MAP, LL, (),
    lambda v: [x * 2 for x in v],
    "xs = [x * 2 for x in xs]",
    "take each item and double it.",
    ("double every item", "multiply each item by two"))
_op("map_add_k", MAP, LL, (("K", (1, 5)),),
    lambda v, K: [x + K for x in v],
    "xs = [x + {K} for x in xs]",
    "increase each item by {K}.",
    ("increase every item by {K}", "add {K} to each item"))
_op("map_sub_k", MAP, LL, (("K", (1, 5)),),
    lambda v, K: [x - K for x in v],
    "xs = [x - {K} for x in xs]",
    "lower each item by {K}.",
    ("decrease every item by {K}", "take {K} away from each item"))
_op("map_negate", MAP, LL, (),
    lambda v: [-x for x in v],
    "xs = [-x for x in xs]",
    "turn each item into its opposite.",
    ("flip the sign of every item", "replace each item by its negative"))

# ---------------- FILTER (LL) ----------------
_op("filter_gt_k", FILTER, LL, (("K", (0, 5)),),
    lambda v, K: [x for x in v if x > K],
    "xs = [x for x in xs if x > {K}]",
    "keep only items above {K}.",
    ("keep only the items greater than {K}", "throw away items of {K} or less"))
_op("filter_lt_k", FILTER, LL, (("K", (0, 5)),),
    lambda v, K: [x for x in v if x < K],
    "xs = [x for x in xs if x < {K}]",
    "keep only items below {K}.",
    ("keep only the items less than {K}", "throw away items of {K} or more"))
_op("filter_even", FILTER, LL, (),
    lambda v: [x for x in v if x % 2 == 0],
    "xs = [x for x in xs if x % 2 == 0]",
    "keep only the even items.",
    ("keep only the even items", "drop every odd item"))
_op("filter_odd", FILTER, LL, (),
    lambda v: [x for x in v if x % 2 != 0],
    "xs = [x for x in xs if x % 2 != 0]",
    "keep only the odd items.",
    ("keep only the odd items", "drop every even item"))

# ---------------- REORDER (LL) ----------------
_op("sort_asc", REORDER, LL, (),
    lambda v: sorted(v),
    "xs = sorted(xs)",
    "put the items in order from least to greatest.",
    ("sort the items from smallest to largest", "arrange the items in increasing order"))
_op("sort_desc", REORDER, LL, (),
    lambda v: sorted(v, reverse=True),
    "xs = sorted(xs, reverse=True)",
    "put the items in order from greatest to least.",
    ("sort the items from largest to smallest", "arrange the items in decreasing order"))
_op("reverse", REORDER, LL, (),
    lambda v: v[::-1],
    "xs = xs[::-1]",
    "turn the list back to front.",
    ("reverse the list", "put the items in the opposite order"))

# ---------------- AGG (LI) ----------------
_op("agg_sum", AGG, LI, (),
    lambda v: sum(v),
    "y = sum(xs)",
    "take the total.",
    ("take the sum of the items", "add up all the items"))
_op("agg_count", AGG, LI, (),
    lambda v: len(v),
    "y = len(xs)",
    "count the items.",
    ("count how many items there are", "take the number of items"))
_op("agg_max", AGG, LI, (),
    lambda v: max(_flt_nonempty(v, "max")),
    "y = max(xs)",
    "take the greatest item.",
    ("take the largest item", "find the greatest item"))
_op("agg_min", AGG, LI, (),
    lambda v: min(_flt_nonempty(v, "min")),
    "y = min(xs)",
    "take the least item.",
    ("take the smallest item", "find the least item"))
_op("agg_first", AGG, LI, (),
    lambda v: _flt_nonempty(v, "first")[0],
    "y = xs[0]",
    "take the first item.",
    ("take the first item", "keep only the item at the front"))
_op("agg_last", AGG, LI, (),
    lambda v: _flt_nonempty(v, "last")[-1],
    "y = xs[-1]",
    "take the last item.",
    ("take the last item", "keep only the item at the end"))

# ---------------- ARITH (II) ----------------
_op("arith_add_k", ARITH, II, (("K", (1, 9)),),
    lambda v, K: v + K,
    "y = y + {K}",
    "add {K}.",
    ("add {K} to the result", "increase the result by {K}"))
_op("arith_sub_k", ARITH, II, (("K", (1, 9)),),
    lambda v, K: v - K,
    "y = y - {K}",
    "take away {K}.",
    ("subtract {K} from the result", "reduce the result by {K}"))
_op("arith_double", ARITH, II, (),
    lambda v: v * 2,
    "y = y * 2",
    "double it.",
    ("double the result", "multiply the result by two"))
_op("arith_square", ARITH, II, (),
    lambda v: v * v,
    "y = y * y",
    "multiply it by itself.",
    ("square the result", "multiply the result by itself"))

# ---------------- GUARD (II) ----------------
_op("guard_gt", GUARD, II, (("K", (0, 9)), ("A", (1, 5))),
    lambda v, K, A: v + A if v > K else v - A,
    "y = y + {A} if y > {K} else y - {A}",
    "if it is above {K}, add {A}; otherwise take away {A}.",
    ("if the result is greater than {K} add {A}, otherwise subtract {A}",
     "add {A} when the result exceeds {K}, else take {A} away"))


@dataclass(frozen=True)
class OpCall:
    name: str
    args: tuple[tuple[str, int], ...] = ()

    @property
    def spec(self) -> OpSpec:
        return OPS[self.name]

    def kwargs(self) -> dict:
        return dict(self.args)


@dataclass
class Program:
    ops: list[OpCall] = field(default_factory=list)

    # ---- typing ----
    def returns_list(self) -> bool:
        return all(o.spec.stage == LL for o in self.ops)

    def well_typed(self) -> bool:
        if not self.ops:
            return False
        state = "L"
        for o in self.ops:
            st = o.spec.stage
            if state == "L" and st == LL:
                continue
            if state == "L" and st == LI:
                state = "I"
                continue
            if state == "I" and st == II:
                continue
            return False
        return True

    # ---- semantics ----
    def run(self, xs: list[int]):
        v = list(xs)
        for o in self.ops:
            v = o.spec.fn(v, **o.kwargs())
        return v

    # ---- identity ----
    def template(self) -> tuple[str, ...]:
        """Canonical template id: op names, constants abstracted."""
        return tuple(o.name for o in self.ops)

    def concepts(self) -> tuple[str, ...]:
        return tuple(o.spec.concept for o in self.ops)

    def depth(self) -> int:
        return len(self.ops)


# ---------------- rendering ----------------

RENAME = {  # pythonic token -> renamed token (bijective)
    "def": "dask", "return": "hand", "for": "thru", "in": "amid",
    "if": "whon", "else": "alse", "sorted": "ordent", "sum": "tolm",
    "len": "brel", "max": "crest", "min": "nadir", "reverse": "backwt",
    "True": "yat", "xs": "grob", "x": "el", "y": "vum", "f": "qeth",
}
_INV_RENAME = {v: k for k, v in RENAME.items()}
assert len(_INV_RENAME) == len(RENAME), "RENAME must be bijective"
_TOKEN_RE = re.compile(r"[A-Za-z_]+")


def _rename_text(text: str, table: dict[str, str]) -> str:
    return _TOKEN_RE.sub(lambda m: table.get(m.group(0), m.group(0)), text)


def _op_line(o: OpCall, dialect: str) -> str:
    spec = o.spec
    if dialect == "neutral":
        return spec.neutral.format(**o.kwargs())
    return spec.py.format(**o.kwargs())


def render_program(p: Program, dialect: str) -> str:
    if dialect not in DIALECTS:
        raise ValueError(dialect)
    if dialect == "neutral":
        lines = ["recipe:"]
        lines += [f"  {_op_line(o, dialect)}" for o in p.ops]
        lines.append("  give the answer.")
        return "\n".join(lines)
    ret = "xs" if p.returns_list() else "y"
    body = [f"    {_op_line(o, 'pythonic')}" for o in p.ops]
    text = "\n".join(["def f(xs):"] + body + [f"    return {ret}"])
    if dialect == "renamed":
        text = _rename_text(text, RENAME)
    return text


# ---------------- parsing ----------------

def _norm_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _compile_line_patterns():
    pats = []
    for spec in OPS.values():
        for dialect_kind in ("py", "neutral"):
            tmpl = getattr(spec, dialect_kind)
            pat = re.escape(_norm_spaces(tmpl))
            for pname, (lo, hi) in spec.params:
                ph = re.escape("{" + pname + "}")
                pat = pat.replace(ph, rf"(?P<{pname}>-?\d+)", 1)
                pat = pat.replace(ph, rf"(?P={pname})")
            pats.append((spec.name, dialect_kind, re.compile("^" + pat + "$")))
    return pats


_LINE_PATS = _compile_line_patterns()


def _parse_line(line: str, kind: str) -> Optional[OpCall]:
    line = _norm_spaces(line)
    for name, k, pat in _LINE_PATS:
        if k != kind:
            continue
        m = pat.match(line)
        if m:
            spec = OPS[name]
            try:
                args = tuple((p, int(m.group(p))) for p, _ in spec.params)
            except (ValueError, IndexError):
                return None
            for (pname, (lo, hi)), (_, val) in zip(spec.params, args):
                if not (lo <= val <= hi):
                    return None
            return OpCall(name, args)
    return None


def parse_program(text: str, dialect: str) -> Optional[Program]:
    """Parse model output in the given dialect. Returns None if not valid."""
    if dialect == "renamed":
        text = _rename_text(text, _INV_RENAME)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if dialect == "neutral":
        if not lines or lines[0] != "recipe:":
            return None
        if not lines or lines[-1] != "give the answer.":
            return None
        body, kind = lines[1:-1], "neutral"
    else:
        if not lines or _norm_spaces(lines[0]) != "def f(xs):":
            return None
        m = re.match(r"^return (xs|y)$", _norm_spaces(lines[-1]))
        if not m:
            return None
        body, kind = lines[1:-1], "py"
    ops = []
    for ln in body:
        oc = _parse_line(ln, kind)
        if oc is None:
            return None
        ops.append(oc)
    p = Program(ops)
    if not p.well_typed():
        return None
    if dialect != "neutral":
        want = "xs" if p.returns_list() else "y"
        if m.group(1) != want:
            return None
    return p


# ---------------- NL instruction ----------------

def render_nl(p: Program, variant_idx: list[int], joiner: int) -> str:
    frags = []
    for o, vi in zip(p.ops, variant_idx):
        spec = o.spec
        frags.append(spec.nl[vi % len(spec.nl)].format(**o.kwargs()))
    if len(frags) == 1:
        body = frags[0]
    elif joiner % 2 == 0:
        body = "first " + ", then ".join(frags)
    else:
        body = ", after that ".join(frags[:-1]) + ", and finally " + frags[-1]
    return f"Given a list of numbers, {body}."
