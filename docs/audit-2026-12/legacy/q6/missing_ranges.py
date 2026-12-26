"""List statement ranges of a function that no given coverage data file executed."""
import sys

import coverage

REPO = "/home/user/learning-to-learn/"
target, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
executed, statements = set(), set()
for data_file in sys.argv[4:]:
    cov = coverage.Coverage(data_file=data_file)
    cov.load()
    _, stmts, _, missing, _ = cov.analysis2(REPO + target)
    statements = set(stmts)
    executed |= statements - set(missing)
source = open(REPO + target).read().splitlines()
missing = sorted(line for line in statements if first <= line <= last and line not in executed)
ranges = []
for line in missing:
    between = [s for s in statements if ranges and ranges[-1][1] < s < line]
    if ranges and not between:
        ranges[-1][1] = line
    else:
        ranges.append([line, line])
print(f"{target}:{first}-{last}: {len(missing)} statements never executed, in {len(ranges)} ranges")
for a, b in ranges:
    n = sum(1 for s in missing if a <= s <= b)
    print(f"  {a:5d}-{b:5d} ({n:3d} stmts): {source[a - 1].strip()[:110]}")
