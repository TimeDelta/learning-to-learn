"""Reviewer: functions of search_space_compression.py that legacy main.py executes and the latent-guidance script does not."""
import ast, coverage
V = "/tmp/claude-0/s/053510900313/scratchpad/audit/legacy_verify"
path = "/home/user/learning-to-learn/search_space_compression.py"
def executed(f):
    cov = coverage.Coverage(data_file=f); cov.load()
    _, s, _, missing, _ = cov.analysis2(path)
    return set(s), set(s) - set(missing)
stmts, main = executed(V + "/cov/main_s5_g2.dat"); main |= executed(V + "/cov/main_s7_g2.dat")[1]
_, latent = executed(V + "/cov/latent.dat")
_, tests = executed(V + "/cov/tests.dat")
tree = ast.parse(open(path).read())
funcs = []
def visit(node, prefix, top):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = top or (prefix + child.name)
            funcs.append((name, child.lineno, child.end_lineno))
            visit(child, prefix, name)
        elif isinstance(child, ast.ClassDef):
            visit(child, prefix + child.name + ".", top)
        else:
            visit(child, prefix, top)
visit(tree, "", None)
tops = {}
for name, first, last in funcs:
    cur = tops.get(name)
    tops[name] = (min(first, cur[0]) if cur else first, max(last, cur[1]) if cur else last)
rows = []
for name, (first, last) in tops.items():
    body = [l for l in stmts if first < l <= last]
    if body:
        rows.append((name, first, len(body), sum(l in main for l in body), sum(l in latent for l in body), sum(l in tests for l in body)))
legacy_only = sorted([r for r in rows if r[3] > 0 and r[4] == 0], key=lambda r: -r[2])
print("functions executed by my main.py run and not at all by the latent-guidance script: %d functions, %d body statements" % (len(legacy_only), sum(r[2] for r in legacy_only)))
for name, first, n, m, w, t in legacy_only:
    print("   %4d statements, line %5d %s (main executed %d)" % (n, first, name, m))
neither = [r for r in rows if r[3] == 0 and r[4] == 0]
print("functions executed by neither: %d functions, %d statements (tests execute something in %d of them)" % (len(neither), sum(r[2] for r in neither), sum(1 for r in neither if r[5] > 0)))
