
import ast
import operator

# Supported arithmetic operations
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

MAX_VALUE = 10**12


def evaluate_expression(node, x):
    """Safely evaluate a restricted arithmetic expression."""

    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            raise ValueError("Only integer constants allowed")
        result = node.value

    elif isinstance(node, ast.Name) and node.id == "x":
        result = x

    elif isinstance(node, ast.BinOp):
        op = OPERATORS.get(type(node.op))

        if op is None:
            raise ValueError("Unsupported operator")

        left = evaluate_expression(node.left, x)
        right = evaluate_expression(node.right, x)
        result = op(left, right)

    elif isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            result = -evaluate_expression(node.operand, x)
        elif isinstance(node.op, ast.UAdd):
            result = evaluate_expression(node.operand, x)
        else:
            raise ValueError("Unsupported unary operator")

    else:
        raise ValueError("Unsupported expression")

    if abs(result) > MAX_VALUE:
        raise ValueError("Value exceeds allowed bounds")

    return result


def evaluate_program(program, tests):
    """Evaluate a generated program against hidden tests."""

    result = {
        "syntax_valid": False,
        "execution_correct": False,
        "tests_passed": 0,
        "total_tests": len(tests),
        "error": None
    }

    # Bound the size of generated programs
    if len(program) > 4096:
        result["error"] = "program_too_large"
        return result

    # Step 1: Check Python syntax
    try:
        tree = ast.parse(program)
        result["syntax_valid"] = True

    except (SyntaxError, ValueError, RecursionError):
        result["error"] = "syntax_error"
        return result

    # Step 2: Validate the supported program structure
    try:
        if sum(1 for _ in ast.walk(tree)) > 200:
            raise ValueError("Program too complex")

        if len(tree.body) != 1:
            raise ValueError("Expected one function")

        func = tree.body[0]

        if not isinstance(func, ast.FunctionDef):
            raise ValueError("Expected a function definition")

        if func.name != "solve":
            raise ValueError("Expected solve function")

        args = func.args

        if (
            len(args.args) != 1
            or args.args[0].arg != "x"
            or args.posonlyargs
            or args.kwonlyargs
            or args.vararg
            or args.kwarg
            or args.defaults
            or func.decorator_list
        ):
            raise ValueError("Expected solve(x)")

        if len(func.body) != 1:
            raise ValueError("Expected one return statement")

        if not isinstance(func.body[0], ast.Return):
            raise ValueError("Expected return statement")

        expression = func.body[0].value

        # Step 3: Evaluate every test case
        if not tests:
            raise ValueError("No test cases supplied")

        for test in tests:
            prediction = evaluate_expression(
                expression, test["input"]
            )

            if prediction == test["expected"]:
                result["tests_passed"] += 1

        result["execution_correct"] = (
            result["tests_passed"] == len(tests)
        )

        if not result["execution_correct"]:
            result["error"] = "wrong_output"

    except (ValueError, ArithmeticError, RecursionError) as e:
        result["error"] = str(e)

    return result
