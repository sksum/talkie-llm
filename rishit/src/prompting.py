"""Turn items into prompts, and choose demonstrations.

Demonstration modes
  covering  chosen per test item, so that each operation in it is demonstrated (and, for
            "seen", its structure too). Use this to ask: can it compose what it was shown?
  fixed     the first k training examples, the same for every item. Use this to compare
            in-context learning with fine-tuning on exactly the same k examples.

Tasks
  program   write the program
  answer    give the output directly, with no code
  echo      like program, but the correct program is among the demonstrations
"""

import random
import re

from operations import structure

# "Renamed" dialect: the same language with its keywords replaced by nonsense words.
RENAMED = {"def": "dax", "return": "wug", "for": "blick", "in": "fep", "if": "zup", "else": "tove"}
# Each dialect is (keywords, header). The two mixed ones separate the effect of the keywords
# from the effect of the word "Python" in the header (the header ablation).
DIALECTS = {"python": ("python", "python"), "renamed": ("renamed", "plain"),
            "python-plainheader": ("python", "plain"), "renamed-pyheader": ("renamed", "python")}
HEADERS = {
    ("program", "python"): "Write a Python function f that carries out each instruction on the list of numbers xs.",
    ("program", "plain"): "Write a function f that carries out each instruction on the list of numbers xs.",
    ("answer", "python"): "Carry out each instruction on the numbers given, and write the answer.",
}


def renamed(dialect):
    return DIALECTS[dialect][0] == "renamed"


def _swap_words(text, mapping):
    return re.sub(r"\b(" + "|".join(mapping) + r")\b", lambda m: mapping[m[0]], text)


def to_dialect(code, dialect):
    return _swap_words(code, RENAMED) if renamed(dialect) else code


def from_dialect(code, dialect):
    """Back to Python. Returns None if a 'renamed' program uses an original keyword."""
    if not renamed(dialect):
        return code
    if re.search(r"\b(" + "|".join(RENAMED) + r")\b", code):
        return None
    return _swap_words(code, {new: old for old, new in RENAMED.items()})


def def_word(dialect):
    return RENAMED["def"] if renamed(dialect) else "def"


def choose_demos(item, k, train, mode, task="program", seed=0):
    if task == "echo":
        assert k >= 1, "echo needs at least one demonstration"
        others = choose_demos(item, k - 1, train, mode, seed=seed)
        demos = others + [item]
        random.Random(f"echo-{seed}-{item['id']}").shuffle(demos)
        return demos
    if mode == "fixed":
        return train[:k]
    rng = random.Random(f"{seed}-{item['id']}")
    pool = [t for t in rng.sample(train, len(train)) if t["instruction"] != item["instruction"]]
    ops, demos = structure(item["program"]), []
    # Same structure first (only "seen" and "single" have one), or the reversed order.
    for wanted in (item["structure"], "+".join(ops[::-1])):
        same = [t for t in pool if t["structure"] == wanted]
        if same and item["depth"] <= 2:
            demos.append(same[0])
            break
    for op in ops:
        if not any(op in structure(d["program"]) for d in demos):
            demos += [t for t in pool if op in structure(t["program"])][:1]
    demos = demos[:k]
    chosen = {d["id"] for d in demos}
    demos += [t for t in pool if t["id"] not in chosen][:k - len(demos)]
    rng.shuffle(demos)
    return demos


def show(value):
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value)


def _question(item, task):
    if task == "answer":
        return f"Instruction: {item['instruction']}\nNumbers: {show(item['tests'][0][0])}\nAnswer:"
    return f"Instruction: {item['instruction']}\nProgram:\n"


def completion(item, task="program", dialect="python"):
    if task == "answer":
        return f" {show(item['tests'][0][1])}\n"
    return to_dialect(item["code"], dialect)


def build_prompt(item, demos, task="program", dialect="python"):
    header = HEADERS[("answer", "python") if task == "answer" else ("program", DIALECTS[dialect][1])]
    blocks = [_question(d, task) + completion(d, task, dialect) for d in demos]
    return "\n".join([header + "\n"] + blocks + [_question(item, task)])


def is_finished(text, task="program", dialect="python"):
    """Has the model finished this answer? Lets generation stop early."""
    if task == "answer":
        return "\n" in text.lstrip()
    if "\nInstruction" in text:
        return True
    lines = text.split("\n")
    starts = [i for i, l in enumerate(lines) if l.startswith(def_word(dialect) + " ")]
    # Finished once a later line returns to the left margin.
    return bool(starts) and any(l and not l[0].isspace() for l in lines[starts[0] + 1:])
