"""Generate answers and save them to results/raw/<run>.jsonl.

    python run_inference.py --model talkie-1930 --k 0 2 4 8
    python run_inference.py --model talkie-web  --k 8 --mode fixed --dialect renamed
    python run_inference.py --model copy        --k 2 4 8          # baseline, no GPU
    python run_inference.py --model hf:Qwen/Qwen2.5-Coder-0.5B --k 4 --limit 10   # debug
    python run_inference.py --model talkie-1930 --k 8 --benchmark listlang-cdc --out-dir results/listlang/raw

Stopping and restarting is safe: finished items are skipped.

Baselines
  copy       output the program of the demonstration whose instruction is most similar
  copy_edit  the same, then swap in the numbers from the new instruction
"""

import argparse
import json
import re
import time
from pathlib import Path

from dataset import ALL_SPLITS, BENCHMARKS, TEST_SPLITS, load, train_split
from operations import structure
from prompting import DIALECTS, build_prompt, choose_demos, completion, is_finished

RAW = Path(__file__).resolve().parent.parent / "results" / "raw"
MAX_NEW = {"program": 220, "answer": 48, "echo": 220}


def copy_nearest(item, demos, dialect, edit):
    if not demos:
        return ""
    words = set(re.findall(r"[a-z]+", item["instruction"].lower()))

    def similarity(demo):
        other = set(re.findall(r"[a-z]+", demo["instruction"].lower()))
        return len(words & other) / len(words | other)

    best = max(demos, key=similarity)
    text = completion(best, "program", dialect)
    if not edit:
        return text
    # Numbers in an instruction, with the repeat in "less than 5 to 5" dropped.
    def numbers(demo):
        return re.findall(r"\d+", re.sub(r"(\d+) to \1", r"\1", demo["instruction"]))

    old, new = numbers(best), numbers(item)
    if len(old) != len(new):
        return text
    lines = text.split("\n")
    steps = [i for i, (_, k) in enumerate(best["program"], start=1) if k is not None]
    for line, a, b in zip(steps, old, new):
        lines[line] = re.sub(rf"\b{a}\b", b, lines[line])
    return "\n".join(lines)


class Baseline:
    batch_size = 1000

    def __init__(self, edit):
        self.edit = edit

    def __call__(self, items, demos, task, dialect):
        return [copy_nearest(i, d, dialect, self.edit) for i, d in zip(items, demos)]


class TalkieRunner:
    def __init__(self, model, tokenizer, batch_size):
        self.model, self.tok, self.batch_size = model, tokenizer, batch_size

    def complete(self, texts, max_new, finished, stop_strings=None):
        """Greedy continuations; `finished(text)` says when one is done."""
        out = self.model.generate([self.tok.encode(t) for t in texts], self.tok.eos_id, max_new,
                                  lambda ids: finished(self.tok.decode(ids)))
        return [self.tok.decode(ids) for ids in out]

    def __call__(self, items, demos, task, dialect):
        texts = [build_prompt(i, d, task, dialect) for i, d in zip(items, demos)]
        return self.complete(texts, MAX_NEW[task], lambda text: is_finished(text, task, dialect))


class HFRunner:
    """Any small Hugging Face model, for checking the pipeline without a big GPU."""

    def __init__(self, name, device, batch_size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if device == "cuda"
                                                          else "auto").to(device).eval()
        self.batch_size = batch_size

    def complete(self, texts, max_new, finished, stop_strings=None):
        stop_strings = stop_strings or ["\nInstruction"]
        batch = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        out = self.model.generate(**batch, max_new_tokens=max_new, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id, tokenizer=self.tok,
                                  stop_strings=list(stop_strings))
        return self.tok.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)

    def __call__(self, items, demos, task, dialect):
        texts = [build_prompt(i, d, task, dialect) for i, d in zip(items, demos)]
        return self.complete(texts, MAX_NEW[task], None)


def best_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def get_runner(name, batch_size):
    if name in ("copy", "copy_edit"):
        return Baseline(edit=name == "copy_edit")
    if name.startswith("hf:"):
        return HFRunner(name[3:], best_device(), batch_size)
    from talkie_model import load_talkie
    return TalkieRunner(*load_talkie(name, best_device()), batch_size)


def evaluate(runner, model, *, k=0, mode="covering", task="program", dialect="python",
             splits=TEST_SPLITS, limit=None, sft=0, seed=0, out_dir=RAW):
    """Run one condition. `sft` is the number of fine-tuning examples (0 = none)."""
    condition = {"model": model, "k": k, "mode": mode if k else "none", "task": task,
                 "dialect": dialect, "sft": sft, "seed": seed}
    name = "_".join(str(v).replace("/", "-").replace(":", "-") for v in (
        model, task, dialect, f"k{k}", condition["mode"], f"sft{sft}", f"seed{seed}"))
    path = Path(out_dir) / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                done[json.loads(line)["id"]] = line
            except json.JSONDecodeError:
                pass  # half-written last line after a crash
        path.write_text("".join(line + "\n" for line in done.values()))
    items = []
    for split in splits:
        rows = load(split)
        if limit and limit < len(rows):  # spread over the split, so that all operations appear
            rows = [rows[i * len(rows) // limit] for i in range(limit)]
        items += [i for i in rows if i["id"] not in done]
    trains = {}  # each LISTLANG split has its own training set
    for i in items:
        trains.setdefault(train_split(i["split"]), None)
    trains = {name: load(name) for name in trains}
    demos = {i["id"]: choose_demos(i, k, trains[train_split(i["split"])], mode, task, seed) if k else []
             for i in items}
    items.sort(key=lambda i: len(build_prompt(i, demos[i["id"]], task, dialect)))  # less padding
    start = time.time()
    with path.open("a") as f:
        for b in range(0, len(items), runner.batch_size):
            batch = items[b:b + runner.batch_size]
            texts = runner(batch, [demos[i["id"]] for i in batch], task, dialect)
            for item, text in zip(batch, texts):
                shown = demos[item["id"]]
                ops_shown = {o for d in shown for o in structure(d["program"])}
                f.write(json.dumps({
                    "id": item["id"], "split": item["split"], **condition, "output": text,
                    "demo_ids": [d["id"] for d in shown],
                    "ops_covered": set(structure(item["program"])) <= ops_shown}) + "\n")
            f.flush()
    if items:
        seconds = time.time() - start
        print(f"{name}: {len(items)} items, {seconds:.0f}s ({seconds / len(items):.2f}s each)", flush=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[0])
    ap.add_argument("--mode", nargs="+", choices=["covering", "fixed"], default=["covering"])
    ap.add_argument("--task", nargs="+", choices=list(MAX_NEW), default=["program"])
    ap.add_argument("--dialect", nargs="+", choices=list(DIALECTS), default=["python"])
    ap.add_argument("--benchmark", choices=list(BENCHMARKS), default="main",
                    help="main, or listlang-<split> (its test splits; --splits overrides)")
    ap.add_argument("--splits", nargs="+", choices=ALL_SPLITS + ["dev", "dev_combo"])
    ap.add_argument("--limit", type=int, help="items per split, for a quick try")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="which demonstrations are drawn")
    ap.add_argument("--out-dir", default=RAW)
    args = ap.parse_args()
    args.splits = args.splits or BENCHMARKS[args.benchmark]
    runner = get_runner(args.model, args.batch_size)
    for task in args.task:
        for dialect in args.dialect:
            for mode in args.mode:
                for k in args.k:
                    if task == "answer" and (dialect != "python" or args.model.startswith("copy")):
                        continue  # no code involved
                    if task == "echo" and k == 0:
                        continue
                    evaluate(runner, args.model, k=k, mode=mode, task=task, dialect=dialect,
                             splits=args.splits, limit=args.limit, seed=args.seed, out_dir=args.out_dir)
