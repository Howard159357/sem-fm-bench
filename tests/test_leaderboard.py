"""results/make_leaderboard.py: CI-overlap stars, block injection, freshness, reference list."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "results"))
import make_leaderboard as lb  # noqa: E402


def test_star_marks_best_and_overlapping_only():
    rows = [[lb.Cell(0.90, 0.88, 0.92, "a")], [lb.Cell(0.87, 0.85, 0.89, "b")], [lb.Cell(0.80, 0.78, 0.82, "c")]]
    lb.star_columns(rows)
    assert [r[0].text for r in rows] == ["★ a", "★ b", "c"]


def test_star_lower_is_better():
    rows = [[lb.Cell(0.70, 0.68, 0.77, "a", False)], [lb.Cell(0.80, 0.75, 0.83, "b", False)],
            [lb.Cell(0.82, 0.78, 0.87, "c", False)]]
    lb.star_columns(rows)
    assert [r[0].text for r in rows] == ["★ a", "★ b", "c"]   # CI overlap rule


def test_inject_replaces_only_the_block():
    text = f"head\n{lb.BEGIN}\nold\n{lb.END}\ntail\n"
    assert lb.inject(text, "new\n") == f"head\n{lb.BEGIN}\nnew\n{lb.END}\ntail\n"
    with pytest.raises(ValueError):
        lb.inject("no markers", "x")


def test_readme_leaderboard_is_up_to_date():
    if not (lb.RAW / "segmentation.csv").exists():
        pytest.skip("no results")
    assert lb.main(["--check"]) == 0


def test_reference_list_is_complete_and_every_entry_is_cited():
    """IEEE style over the split documentation: the list in docs/11 is numbered 1..N, every entry is cited somewhere
    in the README or a docs/ page, and every cited number exists."""
    import re

    pages = [lb.REPO / "README.md"] + sorted(lb.DOCS.glob("[0-9][0-9]_*.md"))
    text = {p: p.read_text(encoding="utf-8") for p in pages}
    refs_page = lb.DOCS / "11_data_and_licences.md"
    begin, _ = lb.markers("REFERENCES")
    listed = [int(n) for n in re.findall(r"^\[(\d+)\] ", text[refs_page][text[refs_page].index(begin):], flags=re.M)]
    assert listed == list(range(1, len(lb.REFS) + 1))
    body = " ".join(t if p != refs_page else t[:t.index(begin)] for p, t in text.items())
    cited = {int(n) for n in re.findall(r"\[(\d+)\](?!\()", body)}
    assert cited == set(listed), sorted(set(listed) ^ cited)
