"""
State defs. for the Deep Research Agent

defines the typed state flowing from LangGraph pipeline

nodes read from / write to this state making the graph inspectable & studio accessible

Keys marked Annotated[list, add] are filled by steps that run at the same time: LangGraph
joins their lists in the order the steps were started. Everything here is plain data (no
custom classes) so any checkpointer can save it.
"""

from operator import add
from typing import Annotated, Literal, TypedDict


class Source(TypedDict):
    # normalized source with metadata
    url: str
    title: str
    domain: str
    snippet: str
    content: str  # full page text when the search provider returns it, else the snippet
    published: str | None
    kind: str  # who published it, e.g. "research"; empty if it wasn't rated

class PageRating(TypedDict):
    # a small model's view of a search result, from its address, title and opening words
    fit: int  # 0 is about something else, 1 is partly about the question, 2 is about it
    kind: str  # who published it, e.g. "research"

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

class Claim(TypedDict, total=False):
    # one statement to check against pages
    claim: str
    cites: list[int]  # page numbers the report cites for it
    context: str  # the sentence before it
    extra: list[int]  # pages found by searching, which the report doesn't cite
    sentence: str  # the report sentence it came from
    query: str  # search that could turn up more evidence

class ResearchInput(TypedDict):
    query: str

class ResearchState(TypedDict, total=False):
    """
    Main state object that goes through research graph
    Only `query` is needed to start
    """

    # core input
    messages: Annotated[list[dict], add]
    query: str

    # planning
    plan: list[str]
    outline: list[str] | None

    # search & sources
    search_results: Annotated[list[SearchResult], add]
    page_ratings: dict[str, PageRating]  # every page found so far, by address
    sources: list[Source]
    notes: Annotated[list[Note], add]
    rounds: int  # search rounds finished
    open_questions: list[str]  # gaps the next round should search for
    repeated_sources: list[str]  # sources that share text, described in words

    # report
    report_draft: str  # the version before the latest revision
    report: str
    revisions: int

    # CoVe
    claims: list[Claim]  # being checked now
    evidence: Annotated[list[SearchResult], add]  # extra searches, one per claim
    pages: list[dict]  # every page claims are checked against
    checks: list[dict]  # results for `claims`, from the citation check subgraph
    verification_results: list[dict]  # results for the current text of the report
    corrections: Annotated[list[dict], add]  # claims that were reworded or removed

    # metadata
    status: Literal["searching", "reading", "drafting", "verifying", "revising", "complete"]


class AuditInput(TypedDict, total=False):
    """
    Input to the citation check
    Give it a markdown `report`, or `claims` you've already picked out
    """

    report: str
    claims: list[Claim]
    cited_sources: list[dict]  # {number, title, url}
    pages: Annotated[list[dict], add]  # pages already read; other sources are downloaded

class AuditOutput(TypedDict, total=False):
    claims: list[Claim]
    cited_sources: list[dict]
    pages: Annotated[list[dict], add]
    failures: Annotated[list[dict], add]  # {number, reason} for pages that couldn't be read
    page_links: list[dict]  # signs that pages share a source
    checks: list[dict]  # one ClaimCheck per claim

class AuditState(AuditInput, AuditOutput, total=False):
    verdicts: Annotated[list[dict], add]  # one PageVerdict per claim and page
