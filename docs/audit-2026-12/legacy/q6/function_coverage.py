"""Per-function statement coverage of selected repository files from several coverage data files.

usage: python function_coverage.py FILE.py label1=data1[,data1b...] label2=data2 ...
Prints totals per label, the union, and per-function numbers for the first label.
"""
import ast
import sys

import coverage

REPO = "/home/user/learning-to-learn/"
target = sys.argv[1]
path = REPO + target
labels = {}
for spec in sys.argv[2:]:
    label, files = spec.split("=", 1)
    executed = set()
    statements = None
    for data_file in files.split(","):
        cov = coverage.Coverage(data_file=data_file)
        cov.load()
        _, stmts, _excluded, missing, _ = cov.analysis2(path)
        statements = set(stmts)
        executed |= statements - set(missing)
    labels[label] = executed
statements = sorted(statements)

tree = ast.parse(open(path).read())
functions = []  # (qualname, first line, last line)


def visit(node, prefix):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append((prefix + child.name, child.lineno, child.end_lineno))
            visit(child, prefix + child.name + ".<locals>.")
        elif isinstance(child, ast.ClassDef):
            visit(child, prefix + child.name + ".")
        else:
            visit(child, prefix)


visit(tree, "")


def owner(line):
    best = None
    for name, first, last in functions:
        if first <= line <= last and (best is None or first >= best[1]):
            best = (name, first, last)
    if best is None:
        return "<module>"
    if line == best[1]:
        return "<def lines>"  # the def statement itself runs at import time; do not count it as body
    # fold nested helper functions into their top-level function/method
    return best[0].split(".<locals>.")[0]


per_function = {}
for line in statements:
    per_function.setdefault(owner(line), []).append(line)

total = len(statements)
print(f"{target}: {total} statements, {len(per_function)} functions/methods (nested helpers folded in)")
union = set()
for label, executed in labels.items():
    union |= executed
    print(f"  executed by {label:28s}: {len(executed):5d} ({100 * len(executed) / total:5.1f}%)  not executed: {total - len(executed)}")
print(f"  executed by any of the above       : {len(union):5d} ({100 * len(union) / total:5.1f}%)  executed by none: {total - len(union)}")
first_label = next(iter(labels))
main_exec = labels[first_label]
others = set().union(*[v for k, v in labels.items() if k != first_label]) if len(labels) > 1 else set()
only_others = len((others - main_exec))
print(f"  executed only outside '{first_label}': {only_others}")

rows = []
for name, lines in per_function.items():
    hit = sum(1 for line in lines if line in main_exec)
    hit_other = sum(1 for line in lines if line in others)
    rows.append((name, len(lines), hit, hit_other, min(lines)))
never = [r for r in rows if r[2] == 0 and r[0] not in ("<module>", "<def lines>")]
body = [r for r in rows if r[0] not in ("<module>", "<def lines>")]
print(f"\nfunction bodies: {sum(r[1] for r in body)} statements in {len(body)} functions; "
      f"executed by '{first_label}': {sum(r[2] for r in body)}")
print(f"\nfunctions with ZERO statements executed by '{first_label}': {len(never)} functions, "
      f"{sum(r[1] for r in never)} statements")
for name, n, hit, hit_other, first in sorted(never, key=lambda r: -r[1])[:45]:
    print(f"   {n:4d} stmts  line {first:5d}  {name}   (other labels executed {hit_other})")
partial = [r for r in rows if 0 < r[2] < r[1] and r[1] - r[2] >= 12]
print(f"\nfunctions partly executed by '{first_label}' with >= 12 statements never executed:")
for name, n, hit, hit_other, first in sorted(partial, key=lambda r: -(r[1] - r[2]))[:40]:
    print(f"   {n - hit:4d} of {n:4d} stmts not executed  line {first:5d}  {name}")
