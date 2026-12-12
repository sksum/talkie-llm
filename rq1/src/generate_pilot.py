
import json
import random
from pathlib import Path

# Reproducibility
rng = random.Random(42)

# Dataset configuration
NUM_EXAMPLES = 20
INPUTS = [-10, -3, -1, 0, 1, 3, 5, 10, 20]

examples = []

# Sample unique combinations of constants
pairs = rng.sample(
    [(a, b) for a in range(1, 21)
            for b in range(2, 11)],
    NUM_EXAMPLES
)

for i, (a, b) in enumerate(pairs):

    # Natural language instruction
    instruction = (
        f"Add {a} to the input x and "
        f"multiply the result by {b}."
    )

    # Ground-truth Python program
    program = (
        f"def solve(x):\n"
        f"    return (x + {a}) * {b}"
    )

    # Ground-truth execution tests
    tests = [
        {"input": x, "expected": (x + a) * b}
        for x in INPUTS
    ]

    examples.append({
        "id": f"pilot_{i:03d}",
        "instruction": instruction,
        "program": program,
        "operations": ["add", "multiply"],
        "template": "multiply(add(x,A),B)",
        "depth": 2,
        "tests": tests
    })

# Save dataset
path = Path("data/pilot.jsonl")
path.parent.mkdir(parents=True, exist_ok=True)

with path.open("w") as f:
    for example in examples:
        f.write(json.dumps(example) + "\n")

print(f"Generated {len(examples)} examples")
print(f"Saved to: {path}")
print("\nFirst example:")
print(json.dumps(examples[0], indent=2))
