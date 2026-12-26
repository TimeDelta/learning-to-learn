"""Print where each quoted phrase occurs in the audit files, with the finding id and the key."""
import json
import pathlib
import sys

audit_directory = pathlib.Path(sys.argv[1])
phrases = [line.rstrip("\n") for line in open(sys.argv[2], encoding="utf-8") if line.strip()]


def walk(node, path, finding_id, found):
    if isinstance(node, dict):
        node_id = node.get("id", node.get("finding_id", finding_id))
        for key, value in node.items():
            walk(value, path + [str(key)], node_id, found)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            walk(value, path + [str(index)], finding_id, found)
    elif isinstance(node, str):
        found.append((finding_id, "/".join(path), node))


strings = []
for file_path in sorted(audit_directory.glob("*.json")):
    found = []
    walk(json.load(open(file_path, encoding="utf-8")), [], None, found)
    strings.extend((file_path.name,) + item for item in found)

for phrase in phrases:
    hits = [(name, finding_id, key) for name, finding_id, key, text in strings if phrase in text]
    print(f"{phrase[:70]!r}: " + ("; ".join(f"{name} {finding_id} {key}" for name, finding_id, key in hits) or "NOT FOUND"))
