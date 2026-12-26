"""Show what node 44 of the 10-generation seed-0 weights-only rule computes: its inbound connections, its
activation and aggregation, and the same for the node it reads besides state_1. Runs on the code of commit
57d8c65, extracted next to this script."""

import os
import pickle
import sys

CODE_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_57d8c65")
sys.path.insert(0, CODE_DIRECTORY)

import update_rule_graph as urg  # noqa: E402

with open("/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify/evolve_weights_only_g10_s0.pkl", "rb") as handle:
    genome = pickle.load(handle)["results"][10]["genome"]


def name_of(key):
    return urg.PIN_NAME_BY_KEY.get(key, f"n{key}")


def describe(node_key):
    node = genome.nodes[node_key]
    inbound = [(name_of(source), round(gene.weight, 4)) for (source, target), gene in genome.connections.items()
               if target == node_key and gene.enabled]
    print(f"{name_of(node_key)}: activation {node.activation}, aggregation {node.aggregation}, bias {node.bias:.3g}, "
          f"response {node.response:.4g}, inputs {inbound}")
    return [source for (source, target), gene in genome.connections.items() if target == node_key and gene.enabled]


for output_name in ("parameter_update", "next_state_0", "next_state_1"):
    describe(urg.OUTPUT_KEY_BY_NAME[output_name])
sources = describe(44)
for source in sources:
    if source >= 0:
        describe(source)
print("rule:", urg.genome_to_expression(genome) if hasattr(urg, "genome_to_expression") else "(no expression printer)")
