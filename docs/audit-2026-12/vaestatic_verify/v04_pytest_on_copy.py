"""Run the repository's VAE tests against a scratch copy of search_space_compression.py (argv[1] = its directory).
Run from a scratch cwd: the tests make the decoder write pin-debug files under the cwd."""
import os
import sys

assert os.path.realpath(os.getcwd()) != "/home/user/learning-to-learn"
sys.path.insert(0, "/home/user/learning-to-learn")
sys.path.insert(0, sys.argv[1])
import torch

torch.set_num_threads(1)
import search_space_compression

print("module under test:", search_space_compression.__file__)
import pytest

code = pytest.main(["-q", "-p", "no:cacheprovider", "-x", "--no-header", "-W", "ignore",
                    "/home/user/learning-to-learn/tests/test_search_space_compression.py"] + sys.argv[2:])
print("module after the run:", sys.modules["search_space_compression"].__file__, "| exit code", int(code))
