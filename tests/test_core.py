import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from listlang.core import (OPS, OpCall, Program, render_program, parse_program,
                           DIALECTS, RENAME, _rename_text)  # noqa: E402
from listlang.gen import make_item, item_program, templates_depth2, templates_depth3  # noqa: E402
from listlang.splits import build_suite, CNO_HOLDOUT, AOF_HOLDOUT  # noqa: E402
from listlang.metrics import score_output, copy_distance  # noqa: E402


def P(*ops):
    out = []
    for o in ops:
        if isinstance(o, tuple):
            name, args = o[0], tuple(o[1].items())
        else:
            name, args = o, ()
        out.append(OpCall(name, args))
    return Program(out)


def test_interpreter_known_cases():
    p = P(("map_add_k", {"K": 2}), ("filter_gt_k", {"K": 4}), "agg_sum", ("arith_sub_k", {"K": 1}))
    # [1,3,5] -> [3,5,7] -> [5,7] -> 12 -> 11
    assert p.run([1, 3, 5]) == 11
    assert P("sort_desc").run([1, 3, 2]) == [3, 2, 1]
    assert P("reverse", "agg_first").run([4, 9, 7]) == 7
    assert P(("guard_gt", {"K": 3, "A": 2}),) .well_typed() is False  # GUARD needs int state


def test_typing():
    assert P("agg_sum", ("arith_add_k", {"K": 1})).well_typed()
    assert not P("agg_sum", "map_double").well_typed()
    assert not P(("arith_add_k", {"K": 1}),).well_typed()
    assert P("map_double").returns_list()
    assert not P("agg_sum").returns_list()


def test_render_parse_roundtrip_all_dialects():
    rng = random.Random(0)
    templates = [["map_add_k"], ["filter_even", "agg_count"],
                 ["map_double", "filter_gt_k", "agg_count"],
                 ["sort_asc", "agg_last"], ["agg_sum", "arith_square"]]
    for t in templates:
        it = make_item(t, rng, 0)
        assert it is not None, t
        gold = item_program(it.to_json())
        for d in DIALECTS:
            text = render_program(gold, d)
            q = parse_program(text, d)
            assert q is not None, (t, d, text)
            assert q.template() == gold.template()
            for xs, out in it.tests:
                assert q.run(list(xs)) == out


def test_renamed_bijection_and_no_python_keywords():
    p = P("map_double", "filter_even", "agg_max", ("arith_add_k", {"K": 3}))
    txt = render_program(p, "renamed")
    for kw in ("def ", "return", "sum(", "max(", "sorted", " in ", " if ", " for "):
        assert kw not in txt, (kw, txt)
    back = _rename_text(txt, {v: k for k, v in RENAME.items()})
    assert back == render_program(p, "pythonic")


def test_scoring():
    rng = random.Random(1)
    it = make_item(["map_add_k", "agg_sum"], rng, 0)
    d = it.to_json()
    good = d["programs"]["pythonic"]
    assert score_output(d, good, "pythonic")["exec_pass"]
    bad = good.replace("y = sum(xs)", "y = max(xs)")
    r = score_output(d, bad, "pythonic")
    assert r["parsed"] and not r["exec_pass"] and r["error"] == "wrong_op_set"
    garbage = "def f(xs):\n    xs = xs ** 2\n    return xs"
    assert score_output(d, garbage, "pythonic")["error"] == "parse_fail"
    assert copy_distance(good, [good]) == 0.0


def test_split_properties():
    for sp in ("cdc", "sco", "cno", "aof"):
        s = build_suite(sp, seed=0, n_train=120, n_test_id=20, n_test_ood=40)
        tr_templates = {it.template for it in s["train"]}
        ood_templates = {it.template for it in s["test_ood"]}
        assert not (tr_templates & ood_templates)
        if sp == "cdc":
            assert all(("|".join(it.concepts)) in
                       {"MAP|FILTER", "FILTER|MAP", "MAP|REORDER", "REORDER|MAP",
                        "FILTER|REORDER", "REORDER|FILTER"} for it in s["test_ood"])
        if sp == "sco":
            assert all(it.order_sensitive for it in s["test_ood"])
        if sp == "cno":
            for it in s["train"]:
                if it.depth > 1:
                    assert not (set(it.template) & CNO_HOLDOUT)
            for it in s["test_ood"]:
                assert set(it.template) & CNO_HOLDOUT
        if sp == "aof":
            for it in s["train"]:
                assert not (set(it.template) & AOF_HOLDOUT)


def test_depth_enumeration_nonempty():
    assert len(templates_depth2()) > 50
    assert len(templates_depth3()) > 200
