"""Grade model outputs by running them.

Generated code runs in a separate Python process with a time limit, a memory limit on
Linux, few builtins, and no imports. That suits output from small models; it is not a
sandbox against deliberately hostile code.
"""

import ast
import itertools
import json
import re
import subprocess
import sys


from operations import run, structure, valid_structure
from prompting import def_word, from_dialect, show

WORKER = r"""
import json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:
    pass
job = json.load(sys.stdin)
out, sys.stdout = sys.stdout, sys.stderr
names = ("abs all any bool dict enumerate filter float int len list map max min print range "
         "reversed set sorted str sum tuple zip").split()
import builtins
env = {"__builtins__": {n: getattr(builtins, n) for n in names}}
try:
    exec(job["code"], env)
    result = {"outputs": [env["f"](xs) for xs in job["inputs"]]}
    text = json.dumps(result)
except BaseException as e:
    text = json.dumps({"error": type(e).__name__})
out.write(text)
"""


def extract(text, dialect="python"):
    """The first function in the text: its def line and the indented lines after it."""
    lines = text.split("\nInstruction")[0].split("\n")
    for i, line in enumerate(lines):
        if line.startswith(def_word(dialect) + " "):
            body = itertools.takewhile(lambda l: not l or l[0].isspace(), lines[i + 1:])
            return "\n".join([line, *body]).rstrip() + "\n"
    return None


def is_forbidden(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return True
        name = getattr(node, "attr", None) or getattr(node, "id", None)
        if isinstance(name, str) and name.startswith("_") and name != "_":
            return True
    return False


def execute(code, inputs, timeout=5):
    """Returns (outputs, None) or (None, error name)."""
    try:
        p = subprocess.run([sys.executable, "-I", "-S", "-c", WORKER], text=True, timeout=timeout,
                           input=json.dumps({"code": code, "inputs": inputs}), capture_output=True)
        result = json.loads(p.stdout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except json.JSONDecodeError:
        return None, "crash"
    return result.get("outputs"), result.get("error")


def diagnose(item, code, outputs):
    """Why is a program that runs wrong? Compare it with typical near misses."""
    inputs = [xs for xs, _ in item["tests"]]
    program = item["program"]

    def matches(p):
        return bool(p) and valid_structure(structure(p)) and [run(p, xs) for xs in inputs] == outputs

    n = len(program)
    if outputs == inputs:
        return "did_nothing"
    if item.get("source") == "listlang":  # near misses below need this project's operations
        same_shape = re.sub(r"\d+", "N", code).split() == re.sub(r"\d+", "N", item["code"]).split()
        return "wrong_number" if same_shape else "other_wrong"
    if any(matches(p) for r in range(1, n) for p in itertools.combinations(program, r)):
        return "skipped_step"
    if any(matches(p) for p in itertools.permutations(program)):
        return "wrong_order"
    if re.sub(r"\d+", "N", code).split() == re.sub(r"\d+", "N", item["code"]).split():
        return "wrong_number"
    return "other_wrong"


def one_parameter(tree):
    """The function with only its first parameter, or None if it already has exactly one required."""
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        return None
    a = fn.args
    required = len(a.posonlyargs) + len(a.args) - len(a.defaults)
    if required == 1 and not a.kwonlyargs:
        return None
    params = a.posonlyargs + a.args
    fn.args = ast.arguments(posonlyargs=[], args=params[:1] or [ast.arg("xs")], vararg=None,
                            kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
    return ast.unparse(tree)


def grade(item, text, task="program", dialect="python"):
    """Returns {passed, syntax_ok, error, code, pass_any_signature}. error is None when passed.

    A function whose signature is not f(xs) fails ("wrong_signature"). pass_any_signature
    reruns it with only its first parameter, which separates interface errors from wrong
    bodies; a body that uses a dropped parameter still fails.
    """
    result = grade_strict(item, text, task, dialect)
    result["pass_any_signature"] = result["passed"]
    if result["error"] == "wrong_signature":
        fixed = one_parameter(ast.parse(from_dialect(result["code"], dialect)))
        outputs, error = execute(fixed, [xs for xs, _ in item["tests"]])
        result["pass_any_signature"] = not error and outputs == [out for _, out in item["tests"]]
    return result


def grade_strict(item, text, task="program", dialect="python"):
    if task == "answer":
        lines = text.strip().split("\n")
        got = re.sub(r"\s+", " ", lines[0]).strip(" .[]")
        ok = got == show(item["tests"][0][1])
        return {"passed": ok, "syntax_ok": None, "error": None if ok else "wrong_answer", "code": got}

    def failed(error, syntax_ok=False, code=None):
        return {"passed": False, "syntax_ok": syntax_ok, "error": error, "code": code}

    raw = extract(text, dialect)
    if raw is None:
        return failed("no_function")
    code = from_dialect(raw, dialect)
    if code is None:
        return failed("wrong_dialect", code=raw)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return failed("syntax", code=raw)
    if is_forbidden(tree):
        return failed("forbidden", True, raw)
    if one_parameter(ast.parse(code)) is not None:
        return failed("wrong_signature", True, raw)
    outputs, error = execute(code, [xs for xs, _ in item["tests"]])
    if error:
        return failed("timeout" if error == "timeout" else f"runtime:{error}", True, raw)
    if outputs == [out for _, out in item["tests"]]:
        return {"passed": True, "syntax_ok": True, "error": None, "code": raw}
    return failed(diagnose(item, code, outputs), True, raw)
