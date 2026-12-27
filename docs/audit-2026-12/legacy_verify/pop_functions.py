"""Reviewer: statements per method of population.py (coverage's statement parser), grouped by purpose."""
import ast, sys, coverage
path = "/home/user/learning-to-learn/population.py"
cov = coverage.Coverage(data_file=None)
_, stmts, _, _, _ = cov.analysis2(path)
stmts = sorted(stmts)
tree = ast.parse(open(path).read())
funcs = []
def visit(node, prefix, top):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = top or (prefix + child.name)
            funcs.append((name, child.lineno, child.end_lineno, child.body[0].lineno))
            visit(child, prefix, name)          # nested helpers are folded into their top-level method
        elif isinstance(child, ast.ClassDef):
            visit(child, prefix + child.name + ".", top)
        else:
            visit(child, prefix, top)
visit(tree, "", None)
def owner(line):
    best = None
    for name, first, last, body_first in funcs:
        if first <= line <= last and (best is None or first >= best[1]):
            best = (name, first, last, body_first)
    if best is None:
        return None
    top = [f for f in funcs if f[0] == best[0]]
    top_first = min(f[1] for f in top)
    return best[0] if line > top_first else None      # the def line itself executes at import
per = {}
module_level = 0
for line in stmts:
    o = owner(line)
    if o is None:
        module_level += 1
    else:
        per[o] = per.get(o, 0) + 1
body_total = sum(per.values())
print("statements: %d; inside function bodies: %d; module/class level and def lines: %d; functions: %d" % (len(stmts), body_total, module_level, len(per)))
def grp(name):
    short = name.split(".")[-1]
    if short == "__init__" and name.startswith("GuidedPopulation."):
        return "GuidedPopulation.__init__"
    if "validator" in short.lower() or short in ("_optimizer_updates_parameters", "_build_validator_task", "_validator_batches"):
        return "validator"
    if short in ("run", "eval_genomes", "evaluate_optimizer", "_assign_penalty", "_generation_eval_steps", "_fitness_value",
                 "_normalize_state_dict", "_ensure_optimizer_state_shapes", "_reset_optimizer_state", "_reset_optimizer_step_counters",
                 "_optimizer_state_attributes", "_state_dict_is_finite", "_adjust_compatibility_threshold", "_log_memory"):
        return "run/eval/evaluate_optimizer + state helpers"
    return "other (guided generation, datasets, replay, decode/repair, debug, logging)"
groups = {}
for name, n in per.items():
    groups.setdefault(grp(name), []).append((n, name))
for g, items in sorted(groups.items(), key=lambda kv: -sum(n for n, _ in kv[1])):
    total = sum(n for n, _ in items)
    print("%-78s %5d statements (%.1f%% of function bodies), %d functions" % (g, total, 100 * total / body_total, len(items)))
    for n, name in sorted(items, reverse=True)[:9]:
        print("      %4d %s" % (n, name))
