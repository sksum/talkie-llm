
import json
from evaluator import evaluate_program

with open("data/pilot.jsonl") as f:
    examples = [json.loads(line) for line in f]

# Validate every ground-truth program
correct = 0

for example in examples:
    result = evaluate_program(
        example["program"],
        example["tests"]
    )

    if result["execution_correct"]:
        correct += 1

print("Ground-truth evaluation:")
print(f"Passed: {correct}/{len(examples)}")
print(f"Accuracy: {correct / len(examples):.2%}")

# Test different generated programs
example = examples[0]

candidates = {
    "Reference": example["program"],
    "Equivalent": "def solve(x):\n    return 3*x + 57",
    "Incorrect": "def solve(x):\n    return (x+19)*2",
    "Invalid syntax": "def solve(x):\n    return (x+19*",
    "Disallowed": "def solve(x):\n    return print(x)"
}

for name, program in candidates.items():
    print(f"\n{name}:")
    print(json.dumps(
        evaluate_program(program, example["tests"]),
        indent=2
    ))
