"""The README's links within the repository and its reference numbers must lead somewhere."""

import re
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPOSITORY_ROOT / "README.md"
LINK_PATTERN = re.compile(r"\[(?P<label>[^\]]*)\]\((?P<target>[^)\s]*)\)")
REFERENCE_CITATION_PATTERN = re.compile(r"\[(?P<number>\d+)\]\(#references\)")
URL_SCHEMES = ("http://", "https://", "mailto:")


def github_heading_anchor(heading_text: str) -> str:
    """The anchor GitHub gives a heading: the text in lower case, without punctuation other than hyphens and
    underscores, and with every space replaced by a hyphen."""
    text = re.sub(r"`([^`]*)`", r"\1", heading_text)  # inline code keeps its text
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # a link keeps its label
    text = re.sub(r"[^\w\- ]", "", text.strip().lower())
    return text.replace(" ", "-")


def lines_outside_code_blocks(markdown_text: str):
    inside_code_block = False
    for line_number, line in enumerate(markdown_text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            inside_code_block = not inside_code_block
            continue
        if not inside_code_block:
            yield line_number, line


def heading_anchors(markdown_text: str) -> set:
    anchors = set()
    times_seen = {}
    for _, line in lines_outside_code_blocks(markdown_text):
        heading = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if heading is None:
            continue
        anchor = github_heading_anchor(heading.group(1))
        anchors.add(anchor if anchor not in times_seen else f"{anchor}-{times_seen[anchor]}")
        times_seen[anchor] = times_seen.get(anchor, 0) + 1
    return anchors


def links(markdown_text: str):
    for line_number, line in lines_outside_code_blocks(markdown_text):
        for match in LINK_PATTERN.finditer(line):
            yield line_number, match.group("label"), match.group("target")


def numbered_references(markdown_text: str) -> set:
    """The numbers of the entries of the list under the heading 'References'."""
    numbers = set()
    inside_references = False
    for _, line in lines_outside_code_blocks(markdown_text):
        if re.match(r"^#{1,6}\s", line):
            inside_references = line.strip("# ").strip() == "References"
            continue
        entry = re.match(r"^(\d+)\.\s", line)
        if inside_references and entry:
            numbers.add(int(entry.group(1)))
    return numbers


@pytest.fixture(scope="module")
def readme_text() -> str:
    return README_PATH.read_text(encoding="utf-8")


def test_heading_anchors_follow_the_rules_of_github():
    assert github_heading_anchor("Multi-Objective Fitness (Pareto Optimization)") == (
        "multi-objective-fitness-pareto-optimization"
    )
    assert github_heading_anchor("Update-Rule Search (added 25 December 2026)") == (
        "update-rule-search-added-25-december-2026"
    )
    assert github_heading_anchor("Other explanations to incorporate (!!TODO)") == (
        "other-explanations-to-incorporate-todo"
    )
    assert github_heading_anchor("Graph VAE on `update_rule` graphs") == "graph-vae-on-update_rule-graphs"
    assert heading_anchors("# Setup\n## Setup\n```\n# not a heading\n```\n") == {"setup", "setup-1"}


def test_every_link_to_a_section_of_the_readme_finds_its_heading(readme_text):
    anchors = heading_anchors(readme_text)
    broken = [
        (line_number, target)
        for line_number, _, target in links(readme_text)
        if target.startswith("#") and target[1:] not in anchors
    ]
    assert broken == []


def test_every_other_link_is_a_web_address_or_a_file_of_the_repository(readme_text):
    """A link without a scheme, such as ``example.org/paper.pdf``, is read by GitHub as a path in the repository."""
    broken = []
    for line_number, _, target in links(readme_text):
        if target.startswith("#") or target.startswith(URL_SCHEMES):
            continue
        if not (REPOSITORY_ROOT / target.split("#", 1)[0]).exists():
            broken.append((line_number, target))
    assert broken == []


ARCHIVED_COPY_PREFIX = "https://web.archive.org/web/"  # an archived copy names the original address inside its own


def test_no_link_holds_two_addresses(readme_text):
    joined = [
        (line_number, target)
        for line_number, _, target in links(readme_text)
        if sum(target.removeprefix(ARCHIVED_COPY_PREFIX).count(scheme) for scheme in ("http://", "https://")) > 1
    ]
    assert joined == []


def test_every_cited_reference_number_is_in_the_reference_list(readme_text):
    listed_numbers = numbered_references(readme_text)
    assert listed_numbers == set(range(1, len(listed_numbers) + 1))  # numbered without gaps
    cited_numbers = {int(number) for number in REFERENCE_CITATION_PATTERN.findall(readme_text)}
    assert cited_numbers and cited_numbers <= listed_numbers
