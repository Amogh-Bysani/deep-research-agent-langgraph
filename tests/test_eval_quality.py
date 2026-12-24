"""
Structure tests - does the output keep its required shape?

These use scripted models (see conftest.py), so they check the pipeline, not writing quality.
"""

import re

def test_report_has_required_sections():
    """Report contains expected structure."""
    from agent.graph import run_research
    
    result = run_research(
        query="What is artificial intelligence?",
        search_provider="stub",
        enable_cove=False,
    )
    
    report = result["report"]
    assert report is not None
    
    # Check for key sections (case-insensitive)
    report_lower = report.lower()
    assert "tl;dr" in report_lower or "summary" in report_lower
    assert "source" in report_lower


def test_report_has_citations():
    """Report includes citation markers."""
    from agent.graph import run_research
    
    result = run_research(
        query="Explain cloud computing",
        search_provider="stub",
        enable_cove=False,
    )
    
    report = result["report"]
    
    # Check for citation patterns like [1], [2], etc.
    citation_pattern = r'\[\d+\]'
    citations = re.findall(citation_pattern, report)
    assert len(citations) >= 1, "Report should contain at least one citation"


def test_minimum_sources():
    """Pipeline retrieves minimum number of sources."""
    from agent.graph import run_research
    
    result = run_research(
        query="What is blockchain?",
        search_provider="stub",
        enable_cove=False,
    )
    
    assert len(result["sources"]) >= 2


def test_cove_produces_verification_results():
    """CoVe pipeline produces verification results."""
    from agent.graph import run_research
    
    result = run_research(
        query="What is quantum computing?",
        search_provider="stub",
        enable_cove=True,
    )
    
    # Should have verification results
    assert result.get("verification_results") is not None
    assert len(result["verification_results"]) > 0


def test_verification_claims_have_status():
    """Each verified claim has a status."""
    from agent.render import STATUS_LABELS
    from agent.graph import run_research
    
    result = run_research(
        query="Explain neural networks",
        search_provider="stub",
        enable_cove=True,
    )
    
    for claim in result.get("verification_results", []):
        assert claim.get("status") in STATUS_LABELS


def test_sources_have_required_fields():
    """Each source has url, title, and domain."""
    from agent.graph import run_research
    
    result = run_research(
        query="What is data science?",
        search_provider="stub",
        enable_cove=False,
    )
    
    for source in result["sources"]:
        assert "url" in source
        assert "title" in source
        assert "domain" in source


def test_report_style_reaches_the_writer():
    """The chosen style's instructions are in the writer prompt."""
    from langchain_core.runnables import RunnableLambda

    from agent.graph import run_research
    from agent.prompts import REPORT_STYLE_HEADERS
    from tests.conftest import fake_reply

    prompts_seen = []

    def record(messages):
        prompts_seen.append(messages[0].content)
        return fake_reply(messages)

    run_research(
        query="What is AI?",
        search_provider="stub",
        enable_cove=False,
        report_style="executive",
        draft_model=RunnableLambda(record),
    )

    assert any(REPORT_STYLE_HEADERS["executive"] in p for p in prompts_seen)
