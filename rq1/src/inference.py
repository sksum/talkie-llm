
import argparse
import json

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = {
    "vintage": {
        "repo": "xlr8harder/talkie-1930-13b-base-tf",
        "revision": "7cf020702ef7fd68ac16c85aaea389206ded519e"
    },
    "modern": {
        "repo": "xlr8harder/talkie-web-13b-base-tf",
        "revision": "963f2bba0c3fceacb69f57f671015ca3eb162808"
    }
}

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["vintage", "modern"],
    default="vintage"
)
args = parser.parse_args()

if not torch.cuda.is_available():
    raise RuntimeError("Run this script on a GPU compute node.")

config = MODELS[args.model]

print("GPU:", torch.cuda.get_device_name(0))
print("Loading tokenizer...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    config["repo"],
    revision=config["revision"],
    trust_remote_code=True
)

print("Loading model...", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    config["repo"],
    revision=config["revision"],
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map={"": "cuda"},
    use_safetensors=True
)

model.eval()

print("Model loaded successfully!")
print(
    "GPU memory allocated (GB):",
    round(torch.cuda.memory_allocated() / 1024**3, 2)
)

# Load the first pilot example
with open("data/pilot.jsonl") as f:
    example = json.loads(f.readline())

prompt = (
    f"Instruction: {example['instruction']}\n"
    "Program:\n"
    "def solve(x):\n"
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to("cuda")

print("\nPrompt:")
print(prompt)

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        pad_token_id=65535,
        eos_token_id=65535
    )

generated_tokens = output[0, inputs["input_ids"].shape[1]:]

completion = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

print("\nGenerated completion:")
print(repr(completion))

print("\nGenerated program:")
print("def solve(x):\n" + completion)

print("\nReference program:")
print(example["program"])
