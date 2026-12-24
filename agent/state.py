"""
State def. for the Deep Research Agent

defines the typed state flowing from LangGraph pipeline

nodes read from / write to this state making the graph inspectable & studio accessible
"""

from typing import TypedDict, Annotated, Literal
from operator import add


class Source(TypedDict):
    # normalized source with metadata
    url: str
    title: str
    domain: str
    snippet: str
    content: str  # full page text when the search provider returns it, else the snippet
    published: str | None

class Note(TypedDict):
    # extracted factual notes from a source
    source_url: str
    bullets: list[str]
    quote: str | None
    relevance: str
    caveats: list[str]

class SearchResult(TypedDict):
    # raw search result from web search
    query: str
    results: list[dict]

class VerificationClaim(TypedDict, total=False):
    # claim to verify in CoVe pipeline
    claim: str
    source_in_draft: str
    verification_query: str
    evidence: list[dict]  # one PageVerdict per page checked, plus its url
    source_summary: str  # how many separate sources back the claim
    status: Literal[
        "pending", "supported", "partial", "contradicted", "disputed",
        "not_found", "unclear", "unreadable", "uncited",
    ]

class VerificationSpec(TypedDict, total=False):
    # output from CoVe prompt compiler
    claims: list[VerificationClaim]
    verification_focus: str

class ResearchState(TypedDict):
    """
    Main state object that goes through research graph
    Uses Annotated[list, add] for messages to use LangGraph's auto list accumulation across nodes
    """

    # core input
    messages: Annotated[list[dict], add]
    query: str

    # planning
    plan: list[str]
    outline: list[str] | None

    # search & sources
    search_results: list[SearchResult]
    sources: list[Source]
    notes: list[Note]
    repeated_sources: list[str]  # sources that share text, described in words

    # report
    report_draft: str | None
    report: str | None

    # CoVe
    verification_spec: VerificationSpec | None
    verification_results: list[VerificationClaim] | None
    verification_checklist: str | None

    # metadata
    status: str | Literal["planning", "searching", "extracting", "drafting", "verifying", "revising", "complete", "error"]
    error: str | None
    report_style: str
    
