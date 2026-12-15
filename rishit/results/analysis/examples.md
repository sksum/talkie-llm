# Real model outputs (selected automatically by the rules in report_tables.py)

### 1. Valid syntax, wrong behaviour (talkie-1930, fine-tuned, longer program)

Condition: talkie-1930, python, fine-tuned on 500 (seed 0), split longer, grade: other_wrong

Instruction: Add 11 to each number. Then reverse the order of the numbers. Then change every number less than 12 to 12.

Model output:
```python
def f(xs):
    xs = [12 + x for x in xs]
    xs = xs[::-1]
    return xs
```

Reference:
```python
def f(xs):
    xs = [x + 11 for x in xs]
    xs = xs[::-1]
    xs = [12 if x < 12 else x for x in xs]
    return xs
```

### 2. Skipped or reordered step (talkie-1930, fine-tuned on 500)

Condition: talkie-1930, python, fine-tuned on 500 (seed 0), split longer, grade: skipped_step

Instruction: Keep only the first 3 numbers. Then change every number less than 5 to 5. Then arrange the numbers from least to greatest.

Model output:
```python
def f(xs):
    xs = xs[:3]
    xs = [5 if x < 5 else x for x in xs]
    return xs
```

Reference:
```python
def f(xs):
    xs = xs[:3]
    xs = [5 if x < 5 else x for x in xs]
    xs = sorted(xs)
    return xs
```

### 3a. Extra parameter in Python (talkie-web, 8 examples in the prompt)

Condition: talkie-web, python, k=8 covering (seed 2), split longer, grade: wrong_signature

Instruction: Keep only the even numbers. Then add 3 to each number. Then find the greatest number.

Model output:
```python
def f(xs, n):
    xs = [x for x in xs if x % 2 == 0]
    xs = [x + 3 for x in xs]
    return xs
```

Reference:
```python
def f(xs):
    xs = [x for x in xs if x % 2 == 0]
    xs = [x + 3 for x in xs]
    xs = max(xs)
    return xs
```

### 3b. The same item with renamed keywords: correct

Condition: talkie-web, renamed, k=8 covering (seed 2), split longer, grade: pass

Instruction: Keep only the even numbers. Then add 3 to each number. Then find the greatest number.

Model output:
```python
dax f(xs): 
    xs = [x blick x fep xs zup x % 2 == 0]
    xs = [x + 3 blick x fep xs]
    xs = max(xs)
    wug xs
```

Reference:
```python
def f(xs):
    xs = [x for x in xs if x % 2 == 0]
    xs = [x + 3 for x in xs]
    xs = max(xs)
    return xs
```
