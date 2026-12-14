"""Fine-tune with LoRA on the first N training examples, then test. Loads the model once.

    python train_lora.py --model talkie-1930 --sizes 50 500
    python train_lora.py --model talkie-web  --sizes 50 500 --dialect renamed --seed 1

Choose hyperparameters with --splits dev and a separate --out-dir, never on the test splits.
"""

import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dataset import ALL_SPLITS, BENCHMARKS, load, train_split
from prompting import DIALECTS, build_prompt, completion
from run_inference import RAW, TalkieRunner, best_device, evaluate
from talkie_model import add_lora, load_talkie


def encode_examples(items, tok, dialect):
    """(prompt tokens, completion tokens). The prompt equals the zero-shot test prompt."""
    return [(tok.encode(build_prompt(i, [], "program", dialect)),
             tok.encode(completion(i, "program", dialect)) + [tok.eos_id]) for i in items]


def batch_loss(model, batch, pad_id):
    """Cross-entropy on completion tokens only."""
    device, longest = model.lm_head.device, max(len(p) + len(c) for p, c in batch)
    ids = torch.full((len(batch), longest), pad_id, device=device)
    labels = torch.full((len(batch), longest), -100, device=device)
    for i, (p, c) in enumerate(batch):  # padded on the right, so no mask is needed
        ids[i, :len(p) + len(c)] = torch.tensor(p + c, device=device)
        labels[i, len(p):len(p) + len(c)] = torch.tensor(c, device=device)
    logits = model(ids[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)


def train(model, layers, examples, pad_id, *, lr=1e-4, epochs=10, batch_size=4, min_steps=40, seed=0):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    for layer in layers.values():
        layer.reset()
    params = [p for layer in layers.values() for p in (layer.A, layer.B)]
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = max(min_steps, math.ceil(epochs * len(examples) / batch_size))
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))
    queue, losses, start = [], [], time.time()
    for step in range(steps):
        if len(queue) < min(batch_size, len(examples)):
            queue += rng.sample(examples, len(examples))
        batch, queue = queue[:batch_size], queue[batch_size:]
        loss = batch_loss(model, batch, pad_id)
        if not math.isfinite(loss.item()):
            raise RuntimeError("training diverged; try a lower --lr")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)  # LoRA weights only; talkie's gains are frozen
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % 25 == 0 or step == steps - 1:
            print(f"  step {step + 1}/{steps}  loss {losses[-1]:.3f}  {time.time() - start:.0f}s", flush=True)
    return losses


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True, choices=["talkie-1930", "talkie-web"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 500])
    ap.add_argument("--dialect", nargs="+", choices=list(DIALECTS), default=["python"])
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--train-batch-size", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16, help="for testing")
    ap.add_argument("--benchmark", choices=list(BENCHMARKS), default="main",
                    help="trains on that benchmark's training set and tests on its test splits")
    ap.add_argument("--splits", nargs="+", choices=ALL_SPLITS + ["dev", "dev_combo"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out-dir", default=RAW, help="e.g. results/dev/raw when tuning on dev")
    args = ap.parse_args()
    args.splits = args.splits or BENCHMARKS[args.benchmark]

    model, tok = load_talkie(args.model, best_device())
    layers = add_lora(model, args.rank, alpha=2 * args.rank)
    runner = TalkieRunner(model, tok, args.batch_size)
    data = load(train_split(args.benchmark))
    tag = "" if args.benchmark == "main" else f"{args.benchmark}_"
    config = {"lr": args.lr, "epochs": args.epochs, "rank": args.rank,
              "train_batch_size": args.train_batch_size}
    for seed in args.seed:
        for dialect in args.dialect:
            for n in args.sizes:
                adapter = (Path(args.out_dir).parent / "adapters"
                           / f"{args.model}_{tag}{dialect}_sft{n}_seed{seed}.pt")
                if adapter.exists():
                    saved = torch.load(adapter, map_location=model.lm_head.device, weights_only=True)
                    if saved["config"] != config:
                        raise SystemExit(f"{adapter} was trained with {saved['config']}; "
                                         "delete it and its results, or use another --out-dir")
                    for name, layer in layers.items():
                        layer.A.data, layer.B.data = saved["weights"][name]
                    print(f"reusing {adapter}")
                else:
                    print(f"training {args.model} on {n} examples ({dialect}, seed {seed})")
                    losses = train(model, layers, encode_examples(data[:n], tok, dialect), tok.eos_id,
                                   lr=args.lr, epochs=args.epochs, batch_size=args.train_batch_size,
                                   seed=seed)
                    adapter.parent.mkdir(parents=True, exist_ok=True)
                    partial = adapter.with_suffix(".tmp")  # a killed job must not leave half a file
                    torch.save({"weights": {name: (l.A.data, l.B.data) for name, l in layers.items()},
                                "config": config, "losses": losses}, partial)
                    partial.rename(adapter)
                evaluate(runner, args.model, dialect=dialect, sft=n, seed=seed, splits=args.splits,
                         limit=args.limit, out_dir=args.out_dir)
