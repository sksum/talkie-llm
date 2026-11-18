#!/usr/bin/env python3
"""QLoRA SFT on LISTLANG suites (budget curves). Saves a PEFT adapter.

Train text:  "Instruction: {nl}\nProgram:\n{program}\n<|endoftext|>"
Loss only on the program tokens. Evaluate with run_icl_eval.py --sft-format
--shots 0 --adapter <out>.
"""
import argparse
import json
import pathlib
import random
import sys

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, BitsAndBytesConfig, Trainer,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_icl_eval import load_enc  # noqa: E402

TARGETS = ["attn_query", "attn_key", "attn_value", "attn_resid",
           "mlp_gate", "mlp_linear", "mlp_resid"]
EOT = 65535


class SftData(Dataset):
    def __init__(self, items, enc, dialect, max_len=320):
        self.rows = []
        for it in items:
            prompt = f"Instruction: {it['nl']}\nProgram:\n"
            target = it["programs"][dialect] + "\n"
            pids = enc.encode(prompt)
            tids = enc.encode(target) + [EOT]
            ids = (pids + tids)[:max_len]
            labels = ([-100] * len(pids) + tids)[:max_len]
            self.rows.append((ids, labels))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(batch):
    maxlen = max(len(a) for a, _ in batch)
    input_ids = torch.zeros(len(batch), maxlen, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    attn = torch.zeros(len(batch), maxlen, dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        attn[i, :len(ids)] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def budget_epochs(n):
    return {50: 10, 200: 6, 500: 4}.get(n, max(2, 2000 // max(n, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--dialect", default="pythonic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--no-4bit", action="store_true", help="plain LoRA (MPS/CPU smoke)")
    ap.add_argument("--hf-tokenizer", default=None, help="HF tokenizer (smoke tests)")
    ap.add_argument("--lora-targets", default=None, help="comma list; default talkie layers")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(pathlib.Path(args.suite) / "train.jsonl")]
    rng = random.Random(args.seed)
    rng.shuffle(items)
    items = items[: args.budget]
    if args.hf_tokenizer:
        from run_icl_eval import HfEnc
        enc = HfEnc(args.hf_tokenizer)
        global EOT
        EOT = enc.tok.eos_token_id
    else:
        enc = load_enc(args.vocab)
    ds = SftData(items, enc, args.dialect)
    epochs = args.epochs or budget_epochs(args.budget)

    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, trust_remote_code=True, torch_dtype=torch.float32)
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, quantization_config=bnb, trust_remote_code=True,
            torch_dtype=torch.bfloat16)
        model = prepare_model_for_kbit_training(model)
    targets = args.lora_targets.split(",") if args.lora_targets else TARGETS
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=targets, task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    use_cuda = torch.cuda.is_available()
    steps_per_epoch = max(1, (len(ds) + args.bsz * args.grad_accum - 1) // (args.bsz * args.grad_accum))
    warmup = max(1, int(0.1 * steps_per_epoch * epochs))
    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.bsz,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=epochs,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=warmup,
        logging_steps=5, save_strategy="no", bf16=use_cuda, report_to=[],
        seed=args.seed, remove_unused_columns=False,
        gradient_checkpointing=use_cuda)
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collate)
    trainer.train()
    model.save_pretrained(args.out)
    with open(pathlib.Path(args.out) / "sft_config.json", "w") as f:
        json.dump({**vars(args), "epochs_used": epochs, "n_items": len(items)}, f, indent=2)
    print("saved adapter to", args.out)


if __name__ == "__main__":
    main()
