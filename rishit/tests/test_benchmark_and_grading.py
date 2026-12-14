import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dataset import build, signature
from grading import grade
from operations import run, structure
from prompting import RENAMED, build_prompt, choose_demos, completion, is_finished, to_dialect
from run_inference import copy_nearest


SPLITS = ("train", "single", "seen", "new_combo", "new_order", "longer", "dev", "dev_combo")


@pytest.fixture(scope="module")
def data():
    """The dataset used in the experiments (a fresh build() depends on PYTHONHASHSEED)."""
    from dataset import load
    return {s: load(s) for s in SPLITS}


def test_reference_programs_pass(data):
    """The code strings agree with the separately written reference functions."""
    for items in data.values():
        for item in items[:60]:
            for dialect in ("python", "renamed"):
                text = completion(item, "program", dialect)
                assert grade(item, text, "program", dialect)["passed"], text


def test_no_leakage(data):
    train_pairs = {frozenset(i["structure"].split("+")) for i in data["train"] if i["depth"] == 2}
    train_structures = {i["structure"] for i in data["train"]}
    train_behaviour = {signature(i["program"]) for i in data["train"]}
    for split in ("seen", "new_combo", "new_order", "longer", "dev"):
        assert not {signature(i["program"]) for i in data[split]} & train_behaviour
    assert all(frozenset(i["structure"].split("+")) not in train_pairs for i in data["new_combo"])
    for i in data["new_order"]:
        a, b = structure(i["program"])
        assert f"{b}+{a}" in train_structures and f"{a}+{b}" not in train_structures
    for i in data["longer"]:
        s = structure(i["program"])
        assert all("+".join(p) in train_structures for p in zip(s, s[1:]))
    assert {i["structure"] for i in data["seen"]} <= train_structures


def test_shipped_data_has_no_leakage():
    """The files in data/ (the dataset actually used) and the dev_combo split made from them."""
    from dataset import load
    splits = {s: load(s) for s in SPLITS}
    train_behaviour = {signature(i["program"]) for i in splits["train"]}
    train_pairs = {frozenset(i["structure"].split("+")) for i in splits["train"] if i["depth"] == 2}
    for name in ("seen", "new_combo", "new_order", "longer", "dev", "dev_combo"):
        assert not {signature(i["program"]) for i in splits[name]} & train_behaviour, name
    others = {signature(i["program"]) for n, items in splits.items() if n != "dev_combo" for i in items}
    assert not {signature(i["program"]) for i in splits["dev_combo"]} & others
    combo_structures = {i["structure"] for i in splits["new_combo"]}
    assert all(i["structure"] in combo_structures for i in splits["dev_combo"])
    assert all(frozenset(i["structure"].split("+")) not in train_pairs for i in splits["dev_combo"])
    for items in splits.values():
        for i in items:
            assert all(run(i["program"], xs) == out for xs, out in i["tests"])


def test_build_is_deterministic():
    """Within one process; a fresh build also satisfies the leakage checks."""
    fresh = build()
    assert build() == fresh
    test_no_leakage(fresh)


def test_errors_are_diagnosed(data):
    item = next(i for i in data["seen"] if i["structure"] == "take+floor")
    lines = item["code"].splitlines()
    k = item["program"][0][1]

    def error(text):
        return grade(item, text)["error"]

    assert error("\n".join([lines[0], lines[1], lines[3]])) == "skipped_step"
    assert error("\n".join([lines[0], lines[3]])) == "did_nothing"
    assert error(item["code"].replace(f"[:{k}]", f"[:{k % 5 + 1}]")) == "wrong_number"
    assert error("def f(xs):\n    return 7") == "other_wrong"
    assert error("def f(xs):\n    return [x for") == "syntax"
    assert error("def f(xs):\n    return ys") == "runtime:NameError"
    assert error("def f(xs):\n    while True: pass") == "timeout"
    assert error("def f(xs):\n    import os\n    return xs") == "forbidden"
    assert error("def f(xs):\n    return xs.__class__") == "forbidden"
    assert error("The numbers shall be added.") == "no_function"
    assert grade(item, item["code"], "program", "renamed")["error"] == "no_function"
    mixed = to_dialect(item["code"], "renamed").replace(RENAMED["return"], "return")
    assert grade(item, mixed, "program", "renamed")["error"] == "wrong_dialect"
    other = data["new_order"][0]
    swapped = "\n".join(other["code"].splitlines()[i] for i in (0, 2, 1, 3))
    assert grade(other, swapped)["error"] == "wrong_order"

    extra = item["code"].replace("def f(xs):", "def f(xs, n):")
    assert grade(item, extra)["error"] == "wrong_signature"
    assert grade(item, extra)["pass_any_signature"] and not grade(item, extra)["passed"]
    uses_n = "def f(xs, n):\n    xs = xs[:n]\n    return xs\n"
    assert not grade(item, uses_n)["pass_any_signature"]
    assert grade(item, item["code"].replace("def f(xs):", "def f(xs, n=3):"))["passed"]
    renamed = to_dialect(extra, "renamed")
    assert grade(item, renamed, "program", "renamed")["pass_any_signature"]


def test_trailing_text_is_ignored(data):
    item = data["single"][0]
    assert grade(item, "```python\n" + item["code"] + "```\nHope that helps")["passed"]
    assert grade(item, item["code"] + "\nInstruction: more\nProgram:\ndef f(xs):\n    bad")["passed"]


def test_answer_task(data):
    item = data["seen"][0]
    assert grade(item, completion(item, "answer"), "answer")["passed"]
    assert not grade(item, " 999999", "answer")["passed"]


def test_demonstrations(data):
    train = data["train"]
    for split in ("single", "seen", "new_combo", "new_order", "longer"):
        for item in data[split]:
            demos = choose_demos(item, 8, train, "covering")
            shown = {o for d in demos for o in structure(d["program"])}
            assert len({d["id"] for d in demos}) == 8
            assert all(d["instruction"] != item["instruction"] for d in demos)
            assert set(structure(item["program"])) <= shown
            if split == "seen":
                assert item["structure"] in {d["structure"] for d in demos}
            assert item in choose_demos(item, 4, train, "covering", task="echo")
    assert choose_demos(data["seen"][0], 4, train, "fixed") == train[:4]


def test_copy_edit_swaps_numbers(data):
    """Given a demonstration with the right structure, editing its numbers must solve the item."""
    for item in data["seen"]:
        demo = next(t for t in data["train"] if t["structure"] == item["structure"])
        assert grade(item, copy_nearest(item, [demo], "python", edit=True))["passed"]


def test_generation_stops_after_the_program(data):
    item = data["seen"][0]
    assert not is_finished(item["code"])
    assert is_finished(item["code"] + "\nInstruction")
    prompt = build_prompt(item, data["train"][:2])
    assert prompt.endswith("Program:\n") and prompt.count("def f") == 2


def test_paired_statistics():
    from analyze_results import holm, mcnemar
    assert mcnemar(0, 0) == 1 and mcnemar(5, 5) == 1
    assert abs(mcnemar(1, 9) - 0.021484375) < 1e-12  # = two-sided binomial test, p = 0.5
    assert holm([0.01, 0.04, 0.03, 0.5]) == [0.04, 0.09, 0.09, 0.5]


def test_humaneval_cutting():
    from eval_humaneval import body, is_finished
    solution = "    total = 0\n    for x in xs:\n        total += x\n\n    return total\n"
    assert not is_finished(solution) and not is_finished(solution[:20])
    assert is_finished(solution + "\n\ndef g():\n    pass")
    assert body(solution + "\nprint(f([1]))\n").rstrip() == solution.rstrip()


def test_listlang_items():
    """The converted LISTLANG data: graded by the same code, no held-out template in training."""
    from dataset import LISTLANG_SPLITS, load, train_split
    for s in LISTLANG_SPLITS:
        train = load(f"ll_{s}_train")
        ood = load(f"ll_{s}_ood")
        assert train_split(f"ll_{s}_ood") == f"ll_{s}_train" == train_split(f"listlang-{s}")
        assert not {i["structure"] for i in ood} & {i["structure"] for i in train}, s
        for item in ood[:20] + load(f"ll_{s}_atoms")[:10]:
            assert grade(item, item["code"])["passed"], item["id"]
            renamed = to_dialect(item["code"], "renamed")
            assert grade(item, renamed, "program", "renamed")["passed"], item["id"]
        if s != "aof":  # aof's test operations are absent from training by design
            demos = choose_demos(ood[0], 8, train, "covering")
            assert set(structure(ood[0]["program"])) <= {o for d in demos for o in structure(d["program"])}
    item = load("ll_cdc_ood")[0]
    assert grade(item, item["code"].replace("def f(xs):", "def f(xs, n):"))["error"] == "wrong_signature"
    assert grade(item, "def f(xs):\n    return xs\n")["error"] in ("did_nothing", "other_wrong")
