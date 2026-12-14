"""Run this first on the GPU. Checks that a talkie model loads and behaves, and times it.

    python smoke_test_model.py --model talkie-1930
"""

import argparse
import time

import torch

from dataset import load
from prompting import choose_demos
from run_inference import best_device, get_runner

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["talkie-1930", "talkie-web"])
ap.add_argument("--batch-size", type=int, default=16)
args = ap.parse_args()

start = time.time()
runner = get_runner(args.model, args.batch_size)
print(f"loaded on {best_device()} in {time.time() - start:.0f}s")

# 1. Fluent English here means the weights and tokenizer are loaded correctly.
for prompt in ("The principal causes of the war were", "To make a good cup of tea, one must"):
    ids = runner.model.generate([runner.tok.encode(prompt)], runner.tok.eos_id, 40)[0]
    print(f"\n{prompt} ->{runner.tok.decode(ids)}")

# 2. Batched output should match one-at-a-time output, apart from rare rounding ties.
items, train = load("dev")[:args.batch_size], load("train")
demos = [choose_demos(i, 8, train, "covering") for i in items]
start = time.time()
batched = runner(items, demos, "program", "python")
batch_time = time.time() - start
start = time.time()
alone = [runner([i], [d], "program", "python")[0] for i, d in zip(items, demos)]
alone_time = time.time() - start
same = sum(a == b for a, b in zip(batched, alone))
print(f"\nbatched equals unbatched: {same}/{len(items)}")
print(f"seconds per program: {batch_time / len(items):.2f} batched, {alone_time / len(items):.2f} one at a time")
if torch.cuda.is_available():
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
print(f"\nExample instruction: {items[0]['instruction']}\nOutput:\n{batched[0]}")
