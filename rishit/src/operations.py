"""The operations: each has an English phrase, Python code and a reference function.

A *program* is a tuple of (op_name, k) steps, e.g. (("keep_gt", 5), ("add", 2)).
Its *structure* is the op names alone, e.g. ("keep_gt", "add").

The reference function is written separately from the code string, so the tests can
check one against the other.
"""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Op:
    phrase: str
    code: str
    fn: Callable
    ks: tuple = (None,)  # allowed values of k; (None,) means the op has no parameter
    reduces: bool = False  # turns the list into one number, so it must come last


def _filter(keep):
    return lambda xs, k: list(filter(lambda x: keep(x, k), xs))


OPS = {
    "add": Op("add {k} to each number", "[x + {k} for x in xs]",
              lambda xs, k: list(map(lambda x: x + k, xs)), tuple(range(1, 21))),
    "mul": Op("multiply each number by {k}", "[x * {k} for x in xs]",
              lambda xs, k: list(map(lambda x: x * k, xs)), tuple(range(2, 10))),
    "keep_gt": Op("keep only the numbers greater than {k}", "[x for x in xs if x > {k}]",
                  _filter(lambda x, k: x > k), tuple(range(5, 21))),
    "keep_lt": Op("keep only the numbers less than {k}", "[x for x in xs if x < {k}]",
                  _filter(lambda x, k: x < k), tuple(range(10, 26))),
    "keep_even": Op("keep only the even numbers", "[x for x in xs if x % 2 == 0]",
                    _filter(lambda x, k: not x & 1)),
    "floor": Op("change every number less than {k} to {k}", "[{k} if x < {k} else x for x in xs]",
                lambda xs, k: [max(x, k) for x in xs], tuple(range(5, 21))),
    "reverse": Op("reverse the order of the numbers", "xs[::-1]",
                  lambda xs, k: list(reversed(xs))),
    "sort": Op("arrange the numbers from least to greatest", "sorted(xs)",
               lambda xs, k: sorted(xs)),
    "take": Op("keep only the first {k} numbers", "xs[:{k}]",
               lambda xs, k: [x for i, x in enumerate(xs) if i < k], tuple(range(1, 6))),
    "drop": Op("remove the first {k} numbers", "xs[{k}:]",
               lambda xs, k: [x for i, x in enumerate(xs) if i >= k], tuple(range(1, 6))),
    "sum": Op("find the sum of the numbers", "sum(xs)", lambda xs, k: sum(xs), reduces=True),
    "max": Op("find the greatest number", "max(xs)", lambda xs, k: sorted(xs)[-1], reduces=True),
    "count": Op("count how many numbers there are", "len(xs)",
                lambda xs, k: sum(1 for _ in xs), reduces=True),
}


def structure(program):
    return tuple(name for name, _ in program)


def valid_structure(names):
    """Reducing ops only at the end, and no op used twice."""
    return len(set(names)) == len(names) and not any(OPS[n].reduces for n in names[:-1])


def instruction(program):
    phrases = [OPS[n].phrase.format(k=k) for n, k in program]
    first = phrases[0][0].upper() + phrases[0][1:] + "."
    return " ".join([first] + [f"Then {p}." for p in phrases[1:]])


def code(program):
    body = "".join(f"    xs = {OPS[n].code.format(k=k)}\n" for n, k in program)
    return f"def f(xs):\n{body}    return xs\n"


def run(program, xs):
    """Reference interpreter. Returns None where the program is undefined (max of [])."""
    for name, k in program:
        try:
            xs = OPS[name].fn(xs, k)
        except IndexError:
            return None
    return xs
