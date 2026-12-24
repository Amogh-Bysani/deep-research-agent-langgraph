"""
Report parsing - are claims matched to the right sources?
"""

from pathlib import Path

import pytest

from agent.report import match_statement, parse_report

SOURCES = "\n\n## Sources\n1. [A](https://a.example)\n[2] B - https://b.example/x\n[^3]: https://c.example\n- [4] D: https://d.example."


@pytest.mark.parametrize("citation, expected", [
    ("[1]", [1]), ("[1][2]", [1, 2]), ("[1, 3]", [1, 3]), ("[1-3]", [1, 2, 3]), ("[^3]", [3]),
    ("[2](https://b.example/x)", [2]), ("[1], [4]", [1, 4]),
])
def test_citation_styles(citation, expected):
    statements, sources = parse_report(f"The rate rose to 4.5% in March {citation}.{SOURCES}")
    assert [s.number for s in sources] == [1, 2, 3, 4]
    assert sources[3].url == "https://d.example"
    assert statements[0].text == "The rate rose to 4.5% in March."
    assert sorted(statements[0].cites) == expected


def test_links_missing_from_the_source_list_get_new_numbers():
    statements, sources = parse_report(f"See the [city notice](https://new.example/n) for details.{SOURCES}")
    assert statements[0].cites == [5]
    assert sources[-1].url == "https://new.example/n"


def test_sentences_keep_their_own_citations():
    statements, _ = parse_report("Dr. Lee said the U.S. rate fell. [1] These cuts were small [2]. No source here.")
    assert [(s.text, s.cites) for s in statements] == [
        ("Dr. Lee said the U.S. rate fell.", [1]), ("These cuts were small.", [2]),
    ]
    assert statements[1].context == "Dr. Lee said the U.S. rate fell."


def test_reads_a_real_generated_report():
    statements, sources = parse_report(Path("examples/sample_report.md").read_text(encoding="utf-8"))
    assert len(sources) == 8
    assert len(statements) == 14


def test_match_statement_tolerates_small_edits_but_not_other_claims():
    statements, _ = parse_report("Output grew 4% in the third quarter [1].\nThe plant employs 300 people [2].")
    assert match_statement("Output grew 4% in the third quarter of 2025", statements).cites == [1]
    assert match_statement("Shipping costs doubled last winter", statements) is None
