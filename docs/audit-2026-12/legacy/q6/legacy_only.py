"""Which statements/functions of search_space_compression.py are executed by legacy main.py runs but not by the
update-rule latent-guidance script (and vice versa)."""
import ast
import sys

import coverage

REPO = "/home/user/learning-to-learn/"
target = sys.argv[1]
path = REPO + target


def executed(files):
    out, stmts = set(), set()
    for data_file in files:
        cov = coverage.Coverage(data_file=data_file)
        cov.load()
        _, s, _, missing, _ = cov.analysis2(path)
        stmts = set(s)
        out |= stmts - set(missing)
    return out, stmts


S = "/tmp/claude-0/s/053510900313/scratchpad/audit/legacy/q6/"
main, stmts = executed([S + "cov_fast_g2.dat", S + "cov_main_g2.dat"])
tests, _ = executed([S + "cov_tests.dat"])
new, _ = executed([S + "cov_latent_guidance.dat"])
total = len(stmts)
print(f"{target}: {total} statements")
print(f"  executed by the update-rule latent-guidance script : {len(new)} ({100*len(new)/total:.1f}%)")
print(f"  executed by legacy main.py but not by that script  : {len(main - new)} ({100*len(main-new)/total:.1f}%)")
print(f"  executed only by the test suite                    : {len(tests - main - new)} ({100*len(tests-main-new)/total:.1f}%)")
print(f"  executed by nothing I ran                          : {len(stmts - main - tests - new)} ({100*len(stmts-main-tests-new)/total:.1f}%)")

tree = ast.parse(open(path).read())
funcs = []


def visit(node, prefix):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append((prefix + child.name, child.lineno, child.end_lineno))
        elif isinstance(child, ast.ClassDef):
            visit(child, prefix + child.name + ".")


visit(tree, "")
rows = []
for name, first, last in funcs:
    body = [l for l in stmts if first < l <= last]
    if not body:
        continue
    rows.append((name, first, len(body), sum(l in main for l in body), sum(l in new for l in body),
                 sum(l in tests for l in body)))
legacy_only = [r for r in rows if r[3] > 0 and r[4] == 0]
print(f"\nfunctions executed by legacy main.py and not at all by the latent-guidance script: {len(legacy_only)} "
      f"functions, {sum(r[2] for r in legacy_only)} statements")
for name, first, n, m, w, t in sorted(legacy_only, key=lambda r: -r[2])[:30]:
    print(f"   {n:4d} stmts line {first:5d} {name} (main executed {m})")
dead = [r for r in rows if r[3] == 0 and r[4] == 0]
print(f"\nfunctions executed by neither: {len(dead)} functions, {sum(r[2] for r in dead)} statements "
      f"(of which the tests execute something in {sum(1 for r in dead if r[5] > 0)})")
