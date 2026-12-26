"""Write two scratch copies of search_space_compression.py in which lines 1736-2174 are indented by one level
(4 columns) and by two levels (8 columns). The repository file is only read."""
import ast
import sys

SOURCE = "/home/user/learning-to-learn/search_space_compression.py"
lines = open(SOURCE).read().split("\n")
first, last = 1736, 2174
indent = lambda text: len(text) - len(text.lstrip(" "))
print("line 1500:", repr(lines[1499][:60]), "indent", indent(lines[1499]))
print("line 1501:", repr(lines[1500][:60]), "indent", indent(lines[1500]))
print("line 1734:", repr(lines[1733][:40]), "indent", indent(lines[1733]))
print("line 1736:", repr(lines[1735][:60]), "indent", indent(lines[1735]))
print("line 2174:", repr(lines[2173][:40]), "indent", indent(lines[2173]))
print("line 2175:", repr(lines[2174][:40]), "indent", indent(lines[2174]))
print("minimum indent of non-empty lines 1502-1734:", min(indent(l) for l in lines[1501:1734] if l.strip()))
print("minimum indent of non-empty lines 1736-2174:", min(indent(l) for l in lines[first - 1:last] if l.strip()))
for shift, target in ((4, sys.argv[1]), (8, sys.argv[2])):
    out = list(lines)
    for index in range(first - 1, last):
        if out[index].strip():
            out[index] = " " * shift + out[index]
    text = "\n".join(out)
    ast.parse(text)  # must still be valid Python
    open(target, "w").write(text)
    print("wrote", target)
