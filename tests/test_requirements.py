"""Every third-party package that the code of the repository imports is named in requirements.txt.

A package that is installed only because another package requires it is lost when that package stops requiring it
or leaves requirements.txt. PyYAML, which tests/test_update_rule_protocol.py imports, was installed only as a
requirement of other packages, astropy among them.
"""

import ast
import re
import sys
from importlib.metadata import packages_distributions

from conftest import REPOSITORY_ROOT

# the directories that hold the Python files of the repository, searched without their subdirectories, so that
# .venv/ and artifacts/ stay out
CODE_DIRECTORIES = (REPOSITORY_ROOT, REPOSITORY_ROOT / "scripts", REPOSITORY_ROOT / "tests")


def normalized_distribution_name(name: str) -> str:
    """The form in which pip compares distribution names (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def distribution_names_in_requirements() -> set:
    names = set()
    for line in (REPOSITORY_ROOT / "requirements.txt").read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if requirement:
            name = re.split(r"[\s<>=!~;@\[]", requirement, maxsplit=1)[0]
            names.add(normalized_distribution_name(name))
    return names


def third_party_imports() -> dict:
    """Top-level module name -> the files that import it, for every module outside the standard library and
    outside the repository."""
    python_files = sorted(path for directory in CODE_DIRECTORIES for path in directory.glob("*.py"))
    repository_module_names = {path.stem for path in python_files}
    importing_files_by_module = {}
    for path in python_files:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                module_names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                module_names = [node.module]
            else:
                continue
            for module_name in module_names:
                top_level_name = module_name.split(".")[0]
                if top_level_name in sys.stdlib_module_names or top_level_name in repository_module_names:
                    continue
                importing_files = importing_files_by_module.setdefault(top_level_name, set())
                importing_files.add(path.relative_to(REPOSITORY_ROOT).as_posix())
    return importing_files_by_module


def test_the_third_party_imports_are_found():
    """The search for imports works: it finds packages that the code is known to import."""
    importing_files_by_module = third_party_imports()
    assert {"torch", "neat", "torch_geometric", "yaml"} <= set(importing_files_by_module)
    assert "evolve_update_rules.py" in importing_files_by_module["torch"]


def test_every_imported_third_party_package_is_named_in_requirements():
    distribution_names = distribution_names_in_requirements()
    distributions_by_module = packages_distributions()
    undeclared = {}
    for module_name, importing_files in third_party_imports().items():
        distributions = sorted(set(distributions_by_module.get(module_name, [])))
        if not any(normalized_distribution_name(distribution) in distribution_names for distribution in distributions):
            undeclared[module_name] = {"installed by": distributions, "imported in": sorted(importing_files)}
    assert undeclared == {}
