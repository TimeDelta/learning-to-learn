import ast, sys, coverage
REPO = "/home/user/learning-to-learn/"
target = sys.argv[1]
path = REPO + target
executed, stmts = set(), set()
for f in sys.argv[2:]:
    cov = coverage.Coverage(data_file=f); cov.load()
    _, s, _, missing, _ = cov.analysis2(path)
    stmts = set(s); executed |= stmts - set(missing)
tree = ast.parse(open(path).read())
funcs = []
def visit(node, prefix):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append((prefix + child.name, child.lineno, child.end_lineno))
        elif isinstance(child, ast.ClassDef):
            visit(child, prefix + child.name + ".")
visit(tree, "")
tot = 0
for name, first, last in funcs:
    body = [l for l in stmts if first < l <= last]
    tot += len(body)
    print(f"{first:5d}-{last:5d} {len(body):4d} {sum(l in executed for l in body):4d}  {name}")
print("total body statements", tot, "of", len(stmts))
