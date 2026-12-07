"""The documentation pages (README.md home page + docs/02..12): navigation, links, anchors, public-text rules."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HOME = REPO / "README.md"
DOCS = sorted((REPO / "docs").glob("[0-9][0-9]_*.md"))
PAGES = [HOME] + DOCS
LINKED = PAGES + [REPO / "CHANGELOG.md", REPO / "data" / "DATASET.md",
                  REPO / "results" / "leaderboard.md", REPO / "results" / "tables.md"]
LINK_RE = re.compile(r"\]\(([^)\s]+)\)|(?:src|srcset|href)=\"([^\"]+)\"")


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def slug(heading: str) -> str:
    """GitHub's heading anchor: markup removed, lower case, punctuation dropped, spaces to hyphens."""
    h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    h = re.sub(r"<[^>]+>", "", h).replace("`", "").replace("*", "")
    h = re.sub(r"[^\w\- ]", "", h.strip().lower())
    return h.replace(" ", "-")


def anchors(p: Path) -> set[str]:
    out, seen, fence = set(), {}, False
    for line in read(p).splitlines():
        if line.startswith("```"):
            fence = not fence
        m = re.match(r"^#{1,6} (.*)$", line)
        if m and not fence:
            s = slug(m.group(1))
            n = seen.get(s, 0)
            out.add(s if n == 0 else f"{s}-{n}")
            seen[s] = n + 1
    return out


def test_twelve_pages():
    assert len(PAGES) == 12
    assert [p.name[:2] for p in DOCS] == [f"{i:02d}" for i in range(2, 13)]


@pytest.mark.parametrize("i", range(len(DOCS)))
def test_every_docs_page_has_home_previous_next_at_top_and_bottom(i):
    lines = [l for l in read(DOCS[i]).splitlines() if l.strip()]
    top, bottom = lines[0], lines[-1]
    assert top == bottom, DOCS[i].name
    assert "[Home](../README.md)" in top
    prev = "../README.md" if i == 0 else DOCS[i - 1].name
    if i > 0:
        assert f"]({prev})" in top and "←" in top, DOCS[i].name
    if i + 1 < len(DOCS):
        assert f"]({DOCS[i + 1].name})" in top and "→" in top, DOCS[i].name


def test_home_page_starts_with_its_title_and_links_to_the_first_page_at_the_bottom():
    lines = [l for l in read(HOME).splitlines() if l.strip()]
    assert lines[0].startswith("# ") and f"](docs/{DOCS[0].name})" in lines[-1]
    for p in DOCS:
        assert f"docs/{p.name}" in read(HOME), p.name          # every page is reachable from the home page


@pytest.mark.parametrize("page", LINKED, ids=lambda p: str(p.relative_to(REPO)))
def test_relative_links_and_anchors_resolve(page):
    bad = []
    text = re.sub(r"^[ \t]*```.*?^[ \t]*```", "", read(page), flags=re.S | re.M)   # skip code blocks (templates)
    for m in LINK_RE.finditer(text):
        t = m.group(1) or m.group(2)
        if re.match(r"^(https?:|mailto:)", t) or t.startswith("<"):
            continue
        path, _, frag = t.partition("#")
        target = (page.parent / path).resolve() if path else page
        if not target.exists():
            bad.append(t)
        elif frag and target.suffix == ".md" and frag not in anchors(target):
            bad.append(t)
    assert not bad, bad


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_public_text_rules(page):
    text = read(page)
    assert not re.search(r"[\u3400-\u9fff]", text), "Chinese text"
    assert not re.search(r"[A-Za-z]:\\\\Users|/c/Users|/home/\w+/", text), "local path"


def test_generated_blocks_are_present():
    home = read(HOME)
    for name in ("HEADLINE", "CHOICE"):
        assert f"<!-- {name}:BEGIN -->" in home and f"<!-- {name}:END -->" in home
    for p in DOCS[1:7]:                                       # the six question pages carry their own tables
        assert "<!-- TABLES:BEGIN -->" in read(p), p.name


def test_no_markdown_links_inside_html_captions():
    """A caption directly under </picture> is raw HTML on GitHub: Markdown links in it are shown as literal text."""
    for p in PAGES:
        for cap in re.findall(r"<sub>.*?</sub>", read(p), flags=re.S):
            assert not re.search(r"\]\(", cap), (p.name, cap[:60])


def test_related_projects_section():
    """The same three sentences on the home page of each repository of the series; this one carries no link to itself."""
    home = " ".join(read(HOME).split())
    assert "## Related projects" in home
    assert ("- SEM-FM-Bench (this repository): which ready-made image model to use on SEM defect images, and how many "
            "labelled images it needs.") in home
    assert ("- [RoughBench](https://github.com/Howard159357/roughbench): simulated SEM images of rough lines with known "
            "true edges, to check how well roughness is measured.") in home
    assert "- SAM2-CD: how much a cleaner outline improves the measured line width." in home


def test_licence_statements_agree():
    """Home page, data-and-licences page and LICENSE-DATA: code MIT; results, figures and documentation pages CC BY 4.0;
    third-party material under its authors' licence."""
    home, page, data = read(HOME), read(REPO / "docs" / "11_data_and_licences.md"), read(REPO / "LICENSE-DATA")
    for text in (home, page):
        assert "MIT" in text and "CC BY 4.0" in text and "documentation pages" in text and "CC BY-NC 4.0" in text
    assert "README.md, docs/*.md" in data and "CC BY 4.0" in data and "CC BY-NC 4.0" in data
    for word in ("Carinthia", "MIIC", "NIST", "DINOv3 License"):
        assert word in page, word
