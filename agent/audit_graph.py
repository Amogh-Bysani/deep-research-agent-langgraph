"""
The citation check as a LangGraph graph

    read_report -> fetch_page (one per source) -> compare_pages -> judge_claim (one per
    claim and page) -> combine_results

It runs on its own behind `research-audit`, as a step inside the research graph, and as a
node in any other LangGraph app whose state has the same keys:

    from agent import audit_graph
    builder.add_node("check_citations", audit_graph)
"""

from dataclasses import asdict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from .audit import PageVerdict, check_claim, judge_page
from .errors import RETRY
from .fetch import PageError, fetch_page as download_page
from .origins import Page, PageLink, find_page_links
from .report import ReportSource, parse_report
from .search import extract_domain
from .settings import AuditSettings
from .state import AuditInput, AuditOutput, AuditState

MAX_CLAIMS = 40  # most statements to check when the graph picks them itself
MAX_CONCURRENCY = 8


def read_report(state: AuditInput) -> dict:
    if state.get("claims") is not None:
        return {"cited_sources": state.get("cited_sources") or []}  # the caller already chose the claims
    statements, sources = parse_report(state.get("report") or "")
    return {
        "claims": [
            {"claim": s.text, "cites": s.cites, "context": s.context} for s in statements[:MAX_CLAIMS]
        ],
        "cited_sources": [asdict(s) for s in sources],
    }


def pages_to_fetch(state: AuditState) -> list[Send] | str:
    have = {page["number"] for page in state["pages"]}
    missing = [s for s in state["cited_sources"] if s["number"] not in have]
    return [Send("fetch_page", source) for source in missing] or "compare_pages"


def fetch_page(source: dict, runtime: Runtime[AuditSettings]) -> dict:
    runtime.stream_writer(f"Reading [{source['number']}] {extract_domain(source['url'])}")
    try:
        return {"pages": [asdict(download_page(ReportSource(**source)))]}
    except PageError as error:
        return {"failures": [{"number": source["number"], "reason": str(error)}]}


def compare_pages(state: AuditState) -> dict:
    # waits for every page, then looks for ones that repeat each other
    pages = sorted((Page(**p) for p in state["pages"]), key=lambda p: p.number)
    return {"page_links": [asdict(link) for link in find_page_links(pages)]}


def claims_to_judge(state: AuditState) -> list[Send] | str:
    pages = {page["number"]: page for page in state["pages"]}
    tasks = []
    for index, claim in enumerate(state["claims"]):
        cites = claim.get("cites") or []
        for number in dict.fromkeys([*cites, *(claim.get("extra") or [])]):
            if number in pages:
                tasks.append(Send("judge_claim", {
                    "index": index, "claim": claim, "page": pages[number], "cited": number in cites,
                }))
    return tasks or "combine_results"


def judge_claim(task: dict, runtime: Runtime[AuditSettings]) -> dict:
    page = Page(**task["page"])
    place = extract_domain(page.url) or page.title
    source = f"[{page.number}] {place}" if task["cited"] else f"a search result from {place}"
    runtime.stream_writer(f"Checking claim {task['index'] + 1} against {source}")
    settings = runtime.context or AuditSettings()
    verdict = judge_page(
        task["claim"]["claim"], task["claim"].get("context", ""), page, task["cited"], settings.verify_model,
    )
    return {"verdicts": [{"index": task["index"], **asdict(verdict)}]}


def combine_results(state: AuditState) -> dict:
    verdicts: list[list[PageVerdict]] = [[] for _ in state["claims"]]
    for verdict in state["verdicts"]:
        fields = {k: v for k, v in verdict.items() if k != "index"}
        verdicts[verdict["index"]].append(PageVerdict(**fields))
    if state["verdicts"] and all(v["failed"] for v in state["verdicts"]):
        # a wrong setting, not a finding about the report
        raise RuntimeError(state["verdicts"][0]["note"])

    pages = {p["number"]: Page(**p) for p in state["pages"]}
    failures = {f["number"]: f["reason"] for f in state["failures"]}
    links = [PageLink.from_dict(link) for link in state["page_links"]]
    return {"checks": [
        asdict(check_claim(claim["claim"], claim.get("cites") or [], found, pages, failures, links))
        for claim, found in zip(state["claims"], verdicts)
    ]}


def build_audit_graph(checkpointer=None):
    builder = StateGraph(
        AuditState, context_schema=AuditSettings, input_schema=AuditInput, output_schema=AuditOutput,
    )
    builder.add_node("read_report", read_report)
    builder.add_node("fetch_page", fetch_page)
    builder.add_node("compare_pages", compare_pages)
    builder.add_node("judge_claim", judge_claim, retry_policy=RETRY)
    builder.add_node("combine_results", combine_results)

    builder.add_edge(START, "read_report")
    builder.add_conditional_edges("read_report", pages_to_fetch, ["fetch_page", "compare_pages"])
    builder.add_edge("fetch_page", "compare_pages")
    builder.add_conditional_edges("compare_pages", claims_to_judge, ["judge_claim", "combine_results"])
    builder.add_edge("judge_claim", "combine_results")
    builder.add_edge("combine_results", END)
    return builder.compile(checkpointer=checkpointer, name="citation_check").with_config(
        max_concurrency=MAX_CONCURRENCY,
    )


audit_graph = build_audit_graph()
