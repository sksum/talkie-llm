"""HumanEval (Chen et al., 2021): one greedy attempt per problem, as an external reference point.

    python eval_humaneval.py --check                        # all reference solutions must pass
    python eval_humaneval.py --model talkie-1930 --k 0 3
    python eval_humaneval.py --model hf:Qwen/Qwen2.5-Coder-7B --k 0 3

The prompt is k other HumanEval problems with their solutions, then the problem itself. The
talkie report measured pass@100 with random Python functions as examples, so its numbers are
higher and not directly comparable; report this as pass@1 (greedy).

Generated code runs with all of Python available, in a separate process with a time limit and,
on Linux, a memory limit. HumanEval's own harness has the same caveat: this protects against
accidents, not against deliberately hostile code.
"""

import argparse
import csv
import gzip
import json
import math
import random
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
DATA = HERE / "data" / "HumanEval.jsonl.gz"
OUT = HERE / "results" / "humaneval"
MAX_NEW = 300
STOP = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\nfrom ", "\nimport ", "\n#", "\nassert"]
MAX_DEMO_CHARS = 1200  # short examples, to keep prompts within the model's context


def problems():
    if not DATA.exists():
        urllib.request.urlretrieve(URL, DATA.with_suffix(".tmp"))
        DATA.with_suffix(".tmp").rename(DATA)
    with gzip.open(DATA, "rt") as f:
        items = [json.loads(line) for line in f]
    assert len(items) == 164, len(items)
    return items


def choose_demos(item, items, k, seed):
    pool = [p for p in items if p["task_id"] != item["task_id"]
            and len(p["prompt"] + p["canonical_solution"]) <= MAX_DEMO_CHARS]
    return random.Random(f"{seed}-{item['task_id']}").sample(pool, k)


def build_prompt(item, demos):
    shown = [d["prompt"] + d["canonical_solution"].rstrip() + "\n" for d in demos]
    return "\n\n".join(shown + [item["prompt"]])


def body(text):
    """The function body: lines up to the first non-empty line at the left margin."""
    kept = []
    for line in text.split("\n"):
        if line.strip() and not line[0].isspace():
            break
        kept.append(line)
    return "\n".join(kept)


def is_finished(text):
    """True once a line returns to the left margin, which ends the function."""
    return any(line.strip() and not line[0].isspace() for line in text.split("\n"))


def _limit_memory():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    except (ImportError, ValueError, OSError):
        pass


def passes(item, completion, timeout=15):
    program = (item["prompt"] + completion + "\n\n" + item["test"]
               + f"\n\ncheck({item['entry_point']})\n")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            p = subprocess.run([sys.executable, "-I", "-"], input=program, text=True, cwd=tmp,
                               capture_output=True, timeout=timeout, preexec_fn=_limit_memory)
        except subprocess.TimeoutExpired:
            return False
    return p.returncode == 0


def wilson(passed, n, z=1.96):
    if n == 0:
        return None, None
    p = passed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def evaluate(runner, model, k, seed, items):
    path = OUT / f"{model.replace('/', '-').replace(':', '-')}_k{k}_seed{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                done[json.loads(line)["task_id"]] = line
            except json.JSONDecodeError:
                pass
        path.write_text("".join(line + "\n" for line in done.values()))
    todo = [i for i in items if i["task_id"] not in done]
    prompts = {i["task_id"]: build_prompt(i, choose_demos(i, items, k, seed)) for i in todo}
    todo.sort(key=lambda i: len(prompts[i["task_id"]]))
    with path.open("a") as f:
        for b in range(0, len(todo), runner.batch_size):
            batch = todo[b:b + runner.batch_size]
            texts = runner.complete([prompts[i["task_id"]] for i in batch], MAX_NEW, is_finished,
                                    stop_strings=STOP)
            for item, text in zip(batch, texts):
                f.write(json.dumps({"task_id": item["task_id"], "model": model, "k": k,
                                    "seed": seed, "output": text}) + "\n")
            f.flush()
    return path


def score():
    """Grade every results file and write results/humaneval/summary.csv."""
    items = {i["task_id"]: i for i in problems()}
    rows = []
    for path in sorted(OUT.glob("*.jsonl")):
        outputs = [json.loads(line) for line in path.open()]
        with ThreadPoolExecutor() as pool:
            ok = list(pool.map(lambda r: passes(items[r["task_id"]], body(r["output"])), outputs))
        low, high = wilson(sum(ok), len(ok))
        r = outputs[0]
        rows.append({"model": r["model"], "k": r["k"], "seed": r["seed"], "n": len(ok),
                     "passed": sum(ok), "pass_at_1": f"{sum(ok) / len(ok):.3f}",
                     "low": f"{low:.3f}", "high": f"{high:.3f}"})
        print(f"{r['model']:30} k={r['k']}  pass@1 {sum(ok)}/{len(ok)} = {sum(ok) / len(ok):.3f} "
              f"[{low:.3f}, {high:.3f}]")
    if rows:
        with (OUT / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--k", type=int, nargs="+", default=[0, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, help="first N problems, for a quick try")
    ap.add_argument("--check", action="store_true", help="check that every reference solution passes")
    args = ap.parse_args()
    items = problems()[:args.limit]
    if args.check:
        with ThreadPoolExecutor() as pool:
            ok = list(pool.map(lambda i: passes(i, i["canonical_solution"]), items))
        print(f"reference solutions passing: {sum(ok)}/{len(ok)}")
        sys.exit(0 if all(ok) else 1)
    if args.model:
        from run_inference import get_runner
        runner = get_runner(args.model, args.batch_size)
        for k in args.k:
            evaluate(runner, args.model, k, args.seed, items)
    score()
