"""Reviewer: run the test files that legacy-1 keeps, with the modules it retires made unimportable."""
import importlib.abc, sys
BLOCK = {"population", "reproduction", "main", "genome", "graph_builder", "graph_ir", "loop_blocks", "torchscript_utils",
         "population_visualizer", "debug_guided_offspring"}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name in BLOCK:
            raise ModuleNotFoundError("No module named %r (retired in this simulation)" % name)
        return None
sys.meta_path.insert(0, Blocker())
sys.path.insert(0, "/home/user/learning-to-learn")
import pytest
T = "/home/user/learning-to-learn/tests/"
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "-W", "ignore"] + [T + f for f in (
    "test_search_space_compression.py", "test_update_rule_graph.py", "test_relative_rank_stagnation.py", "test_pareto.py")]))
