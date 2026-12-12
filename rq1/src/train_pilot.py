"""Talkie QLoRA pilot: 15 train / 5 held-out arithmetic examples."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from evaluator import evaluate_program

MODELS = {
    "vintage": ("xlr8harder/talkie-1930-13b-base-tf", "7cf020702ef7fd68ac16c85aaea389206ded519e"),
    "modern": ("xlr8harder/talkie-web-13b-base-tf", "963f2bba0c3fceacb69f57f671015ca3eb162808"),
}
TARGETS = ["attn_query", "attn_key", "attn_value", "attn_resid", "mlp_gate", "mlp_linear", "mlp_resid"]
SEED = 42
EPOCHS = 3
ACCUM = 3
LR = 2e-4
PREFIX = "def solve(x):\n"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prompt_for(row):
    return f"Instruction: {row['instruction']}\nProgram:\n{PREFIX}"


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def training_example(tokenizer, row):
    assert row["program"].startswith(PREFIX), row["id"]
    prompt = prompt_for(row)
    completion = row["program"][len(PREFIX):]
    p = encode(tokenizer, prompt)
    c = encode(tokenizer, completion)
    assert p and c
    assert tokenizer.decode(p + c, clean_up_tokenization_spaces=False) == prompt + completion, row["id"]
    ids = p + c + [tokenizer.eos_token_id]
    labels = [-100] * len(p) + c + [tokenizer.eos_token_id]
    assert len(ids) <= 512
    return ids, labels


def tensor(ids):
    return torch.tensor([ids], dtype=torch.long, device="cuda")


def evaluate(model, tokenizer, rows, path):
    model.eval()
    results = []
    with path.open("w") as f, torch.inference_mode():
        for row in rows:
            inputs = tensor(encode(tokenizer, prompt_for(row)))
            output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    max_new_tokens=64, do_sample=False, use_cache=True,
                                    eos_token_id=tokenizer.eos_token_id,
                                    pad_token_id=tokenizer.eos_token_id)
            raw = tokenizer.decode(output[0, inputs.shape[1]:].tolist(),
                                   skip_special_tokens=True, clean_up_tokenization_spaces=False)
            # Pilot grammar: a single return line. Never repair indentation or syntax.
            first_line = next((line for line in raw.splitlines() if line.strip()), "")
            candidate = PREFIX + first_line
            record = {"id": row["id"], "instruction": row["instruction"],
                      "raw_completion": raw, "candidate": candidate,
                      **evaluate_program(candidate, row["tests"])}
            f.write(json.dumps(record) + "\n")
            f.flush()
            results.append(record)
            print(path.stem, row["id"], record["execution_correct"], repr(raw), flush=True)
    valid = sum(r["syntax_valid"] for r in results)
    correct = sum(r["execution_correct"] for r in results)
    return {"n": len(results), "syntax_valid": valid, "execution_correct": correct,
            "syntax_rate": valid / len(results), "pass_at_1": correct / len(results),
            "correct_given_syntax": correct / valid if valid else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", required=True, help="New output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run on an allocated GPU node")
    random.seed(SEED)
    torch.manual_seed(SEED)
    train = read_jsonl("data/pilot_train.jsonl")
    test = read_jsonl("data/pilot_test.jsonl")
    assert len(train) == 15 and len(test) == 5
    assert not ({r['id'] for r in train} & {r['id'] for r in test})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    repo, revision = MODELS[args.model]
    print("GPU:", torch.cuda.get_device_name(0), "MODEL:", repo, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True, use_fast=False)
    encoded = [training_example(tokenizer, r) for r in train]
    total_tokens = sum(len(ids) for ids, _ in encoded)
    target_tokens = sum(sum(v != -100 for v in labels) for _, labels in encoded)
    print("Tokens per epoch:", total_tokens, "supervised:", target_tokens, flush=True)
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    print("Loading quantized model", flush=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, trust_remote_code=True,
                                                use_safetensors=True, dtype=torch.bfloat16,
                                                quantization_config=config, device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                           target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable
    with model.disable_adapter():
        before = evaluate(model, tokenizer, test, out / "before.jsonl")
    print("Before:", before, flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    rng = random.Random(SEED)
    steps = 0
    losses = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(EPOCHS):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for i, j in enumerate(order):
            ids, labels = encoded[j]
            x = tensor(ids)
            result = model(input_ids=x, attention_mask=torch.ones_like(x), labels=tensor(labels),
                           use_cache=False, loss_chunk_size=64, return_logits=False)
            loss = result.loss
            value = loss.detach().item()
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite loss: {value}")
            (loss / ACCUM).backward()
            losses.append(value)
            if (i + 1) % ACCUM == 0:
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                print(f"Epoch {epoch+1} step {steps}: loss={sum(losses[-ACCUM:])/ACCUM:.4f}, grad_norm={norm.item():.4f}", flush=True)
    model.save_pretrained(out / "adapter")
    after = evaluate(model, tokenizer, test, out / "after.jsonl")
    summary = {"model": args.model, "repo": repo, "revision": revision, "precision": "NF4 QLoRA",
               "seed": SEED, "epochs": EPOCHS, "optimizer_steps": steps, "lr": LR,
               "training_tokens_per_epoch": total_tokens, "supervised_tokens_per_epoch": target_tokens,
               "losses": losses, "before": before, "after": after}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
