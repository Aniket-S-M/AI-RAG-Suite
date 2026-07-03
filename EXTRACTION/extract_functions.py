import ast

file_path = input(
    "Python file path: "
)

with open(
    file_path,
    "r",
    encoding="utf-8"
) as f:

    code = f.read()

tree = ast.parse(code)

for node in ast.walk(tree):

    if isinstance(
        node,
        ast.FunctionDef
    ):

        print("\n")
        print("=" * 50)

        print(
            f"Function: {node.name}"
        )

        print("=" * 50)

        start = node.lineno
        end = node.end_lineno

        lines = code.splitlines()

        function_code = "\n".join(
            lines[start-1:end]
        )

        print(function_code)