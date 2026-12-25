"""
LangGraph definition for the research agent

    plan -> review plan -> search (one step per question) -> rate pages -> choose sources
         -> read (one step per source) -> find gaps -> back to search, or draft
    draft -> pick claims -> search for evidence (one step per claim) -> citation check
         -> revise and check again, or finish

"One step per" means LangGraph runs them at the same time with Send. If one fails, only
that one is retried, and a saved run continues from there.
"""

import json
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from .audit import ClaimCheck, describe_link, pick_excerpts
from .audit_graph import audit_graph
from .errors import RETRY, is_rejected
from .extract import (
    KIND_LABELS, count_kinds, format_notes_for_report, format_pages_for_rating, formatted_sources_list,
    read_rating, select_sources,
)
from .llm import ask, parse_json, strip_fences
from .origins import Page, find_page_links, normalize_url
from .prompts import (
    COVE_COMPILER_SYSTEM, COVE_COMPILER_USER,
    COVE_REVISER_SYSTEM, COVE_REVISER_USER,
    EXTRACTOR_SYSTEM, EXTRACTOR_USER,
    GAP_FINDER_SYSTEM, GAP_FINDER_USER,
    PAGE_RATER_SYSTEM, PAGE_RATER_USER,
    PLANNER_SYSTEM, PLANNER_USER,
    REPORT_STYLE_HEADERS, WRITER_SYSTEM, WRITER_USER,
)
from .render import describe_sources, render_checklist, render_source_list
from .report import ReportSource, drop_source_list, match_statement, parse_report, similarity
from .search import get_search_provider, page_text, run_search
from .settings import ResearchSettings
from .state import Claim, Note, ResearchInput, ResearchState

MAX_FOLLOW_UPS = 3  # questions per round after the first
MAX_VERIFIED_CLAIMS = 5  # each one costs a search plus a model call per page
EXTRACT_WORDS = 1200  # how much of each page the extractor reads
RESULTS_PER_SEARCH = 10  # more to pick from; Tavily charges per search, not per result
EXTRA_PAGE = 1000  # pages the report doesn't cite are numbered from here, so a made-up [12] can't match one
MAX_CONCURRENCY = 8
MAX_STEPS = 100  # LangGraph's own stop for runaway loops, well above any allowed setting


def _settings(runtime: Runtime[ResearchSettings]) -> ResearchSettings:
    return runtime.context or ResearchSettings()


def _source_pages(sources: list[dict]) -> list[Page]:
    # sources as numbered pages, matching the report's citation numbers
    return [
        Page(i, s["url"], s["title"], s["content"], published=s.get("published"))
        for i, s in enumerate(sources, 1)
    ]


def _questions(state: ResearchState) -> list[str]:
    # what the current round searches for: the plan first, then the gaps
    return state.get("open_questions") or state["plan"]


# --- research ---

def plan_research(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    settings = _settings(runtime)
    get_search_provider(settings.search_provider)  # a missing key should fail before any model is paid for
    runtime.stream_writer("Planning the research")
    content = strip_fences(ask(
        settings.draft_model, PLANNER_SYSTEM, PLANNER_USER.format(query=state["query"]),
    ))

    parsed = parse_json(content)
    if parsed:
        questions, originals = (
            [q.strip() for q in parsed.get(key) or [] if isinstance(q, str) and q.strip()]
            for key in ("subquestions", "source_searches")
        )
        # up to half the searches go straight to where the facts were first published
        originals = originals[:settings.max_searches // 2]
        plan = questions[:settings.max_searches - len(originals)] + originals
        outline = [str(section) for section in parsed.get("outline") or []]
    else:
        # plaintext fallback by newline
        plan = [line.strip() for line in content.split("\n") if len(line.strip()) > 10]
        outline = None

    return {
        "plan": plan[:settings.max_searches] or [state["query"]],
        "outline": outline,
        "messages": [{"role": "user", "content": state["query"]}],
        "status": "searching",
    }


def review_plan(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    # LangGraph saves the run here and waits. The answer, a list of questions, becomes the plan
    if not _settings(runtime).review_plan:
        return {}
    answer = interrupt({"questions": state["plan"], "outline": state["outline"]})
    if isinstance(answer, str):  # LangGraph Studio sends plain text
        answer = answer.splitlines()
    questions = [q.strip() for q in answer if q.strip()]
    return {"plan": questions or state["plan"]}


def search_each_question(state: ResearchState) -> list[Send]:
    return [Send("search_web", {"question": q}) for q in _questions(state)]


def search_web(task: dict, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    question = task["question"]
    runtime.stream_writer(f"Searching: {question}")
    return {"search_results": [_search(question, runtime, RESULTS_PER_SEARCH)]}


def _search(query: str, runtime: Runtime[ResearchSettings], max_results: int) -> dict:
    try:
        return run_search(query, get_search_provider(_settings(runtime).search_provider), max_results)
    except Exception as error:
        if not is_rejected(error):
            raise
        runtime.stream_writer(f"Skipped a search the provider rejected: {query}")
        return {"query": query, "results": []}


def rate_pages(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    # waits for every search, then has the small model rate each page
    if _settings(runtime).search_provider == "stub":
        return {}  # its pages are made up, so a real model would reject them all
    known = state.get("page_ratings") or {}
    found = {
        r["url"]: r for search in state["search_results"] for r in search["results"]
        if r.get("url") and r["url"] not in known
    }
    if not found:
        return {}
    runtime.stream_writer(f"Rating {len(found)} pages")
    pages = list(found.values())
    try:
        reply = parse_json(ask(_settings(runtime).verify_model, PAGE_RATER_SYSTEM, PAGE_RATER_USER.format(
            query=state["query"], pages=format_pages_for_rating(pages),
        ))) or {}
    except Exception as error:
        if not is_rejected(error):
            raise
        reply = {}
    # a page without a usable rating is picked by its place in the search results
    ratings = {p["url"]: read_rating(reply.get(str(i))) for i, p in enumerate(pages, 1)}
    return {"page_ratings": known | {url: r for url, r in ratings.items() if r}}


def choose_sources(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    # picks what to read
    settings = _settings(runtime)
    rounds = state.get("rounds", 0) + 1
    limit = settings.max_sources
    if rounds == 1 and settings.max_rounds > 1:
        limit -= max(1, limit // 4)  # leave room for what the follow-up round finds

    chosen = state.get("sources") or []
    questions = _questions(state)
    sources = select_sources(
        [r for r in state["search_results"] if r["query"] in questions],
        max_sources=limit,
        min_unique_domains=settings.min_unique_domains,
        chosen=chosen,
        ratings=state.get("page_ratings"),
    )
    kinds = count_kinds(sources)
    runtime.stream_writer(
        f"Sources chosen: {len(sources) - len(chosen)} new, {len(sources)} in total" + (f" ({kinds})" if kinds else "")
    )
    return {"sources": sources, "rounds": rounds, "status": "reading"}


def read_each_new_source(state: ResearchState) -> list[Send] | str:
    done = {note["source_url"] for note in state["notes"]}
    return [
        Send("read_source", {"query": state["query"], "source": source})
        for source in state["sources"] if source["url"] not in done
    ] or "find_gaps"


def read_source(task: dict, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    source = task["source"]
    runtime.stream_writer(f"Reading {source['domain']}: {source['title']}")
    # long reports open with covers and contents pages, so read the parts that match the question
    content, _ = pick_excerpts(source["content"], f"{task['query']} {source['snippet']}", EXTRACT_WORDS)
    try:
        content = strip_fences(ask(_settings(runtime).draft_model, EXTRACTOR_SYSTEM, EXTRACTOR_USER.format(
            query=task["query"],
            url=source["url"],
            title=source["title"],
            content=content,
        )))
    except Exception as error:
        if not is_rejected(error):
            raise
        content, parsed, problem = "", None, "The model refused this page"
    else:
        parsed, problem = parse_json(content), "Extraction parsing failed"

    if parsed:
        note = Note(
            source_url=source["url"],
            bullets=parsed.get("bullets") or [],
            quote=parsed.get("quote"),
            relevance=parsed.get("relevance") or "",
            caveats=parsed.get("caveats") or [],
        )
    else:
        note = Note(
            source_url=source["url"], bullets=[content[:500]] if content else [],
            quote=None, relevance=problem, caveats=[],
        )
    return {"notes": [note]}


def find_gaps(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    # waits for every source, then decides whether another round of searching is worth it
    settings = _settings(runtime)
    if state["rounds"] >= settings.max_rounds or len(state["sources"]) >= settings.max_sources:
        return {"open_questions": []}

    runtime.stream_writer("Looking for gaps in the notes")
    searched = [r["query"] for r in state["search_results"]]
    parsed = parse_json(ask(settings.draft_model, GAP_FINDER_SYSTEM, GAP_FINDER_USER.format(
        query=state["query"],
        searched="\n".join(f"- {q}" for q in searched),
        notes=format_notes_for_report(state["notes"], state["sources"]) or "None",
    ))) or {}
    asked = {q.lower().strip() for q in searched}
    gaps = [
        q.strip() for q in parsed.get("questions") or []
        if isinstance(q, str) and q.strip() and q.lower().strip() not in asked
    ][:MAX_FOLLOW_UPS]
    runtime.stream_writer(f"Gaps found: {len(gaps)}. Searching again" if gaps else "No gaps found")
    return {"open_questions": gaps}


def search_gaps_or_draft(state: ResearchState) -> list[Send] | str:
    return search_each_question(state) if state["open_questions"] else "draft_report"


def draft_report(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    sources = state["sources"]
    if not sources:
        # a model asked to write from nothing would make things up
        return {
            "report": f"# {state['query']}\n\nNo usable sources were found, so no report was written.",
            "repeated_sources": [],
        }

    # find repeats before writing, so copies aren't mistaken for confirmation
    repeats = [describe_link(k) for k in find_page_links(_source_pages(sources)) if k.is_strong]

    settings = _settings(runtime)
    style_header = REPORT_STYLE_HEADERS.get(settings.report_style, REPORT_STYLE_HEADERS["default"])
    runtime.stream_writer("Writing the report")
    report = ask(settings.draft_model, WRITER_SYSTEM.format(style_header=style_header), WRITER_USER.format(
        query=state["query"],
        outline="\n".join(state["outline"]) if state.get("outline") else "Use your judgment",
        notes=format_notes_for_report(state["notes"], sources),
        sources=formatted_sources_list(sources),
        repeats="\n".join(f"- {r}" for r in repeats) or "None found",
    ))
    report = drop_source_list(report)  # finish_report adds the real one
    return {"report": report, "report_draft": report, "repeated_sources": repeats, "status": "drafting"}


def verify_or_finish(state: ResearchState, runtime: Runtime[ResearchSettings]) -> str:
    return "pick_claims" if _settings(runtime).enable_cove and state["sources"] else "finish_report"


# --- verification ---

def pick_claims(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    if state.get("revisions"):
        return _pick_revised_claims(state)

    runtime.stream_writer("Picking claims to check")
    statements, _ = parse_report(state["report"])
    parsed = parse_json(ask(_settings(runtime).verify_model, COVE_COMPILER_SYSTEM, COVE_COMPILER_USER.format(
        query=state["query"], draft=state["report"],
    ))) or {}
    picked = [c for c in parsed.get("claims") or [] if isinstance(c, dict) and c.get("claim")]

    claims = []
    for item in picked[:MAX_VERIFIED_CLAIMS]:
        # the report's own sentence knows which sources it cites
        statement = match_statement(item["claim"], statements)
        claims.append(Claim(
            claim=item["claim"],
            cites=statement.cites if statement else [],
            context=statement.context if statement else "",
            sentence=statement.text if statement else "",
            query=item.get("verification_query") or item["claim"],
        ))
    if not claims:
        # never skip verification just because the model's reply was unusable
        claims = [
            Claim(claim=s.text, cites=s.cites, context=s.context, sentence=s.text, query=s.text)
            for s in statements[:MAX_VERIFIED_CLAIMS]
        ]
    return {"claims": claims, "status": "verifying"}


def _pick_revised_claims(state: ResearchState) -> dict[str, Any]:
    # after a revision, keep results for sentences that didn't change and check the ones that did
    statements, _ = parse_report(state["report"])
    before = {s.text for s in parse_report(state["report_draft"])[0]}
    now = {s.text for s in statements}
    kept, replaced = [], []
    for result in state["verification_results"]:
        same = result["sentence"] in now if result["sentence"] else result["claim"] in state["report"]
        (kept if same else replaced).append(result)

    # sentences closest to the ones that were wrong matter most
    changed = sorted(
        (s for s in statements if s.text not in before),
        key=lambda s: -max((similarity(s.text, r["claim"]) for r in replaced), default=0),
    )
    return {
        "claims": [
            Claim(claim=s.text, cites=s.cites, context=s.context, sentence=s.text, query="")
            for s in changed[:MAX_VERIFIED_CLAIMS]
        ],
        "verification_results": kept,
        "corrections": [
            {"claim": r["claim"], "status": r["status"]} for r in replaced if r["status"] != "supported"
        ],
        "status": "verifying",
    }


def search_for_evidence(state: ResearchState) -> list[Send] | str:
    return [
        Send("search_evidence", {"query": c["query"]}) for c in state["claims"] if c["query"]
    ] or "gather_pages"


def search_evidence(task: dict, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    runtime.stream_writer(f"Looking for evidence: {task['query']}")
    return {"evidence": [_search(task["query"], runtime, max_results=3)]}


def gather_pages(state: ResearchState) -> dict[str, Any]:
    # number every page a claim can be checked against
    pages = _source_pages(state["sources"])
    number_of = {normalize_url(p.url): p.number for p in pages}
    found: dict[str, list[int]] = {}
    for search in state["evidence"]:
        numbers = found.setdefault(search["query"], [])
        for result in search["results"]:
            if not (url := result.get("url")):
                continue
            key = normalize_url(url)
            if key not in number_of:
                number_of[key] = EXTRA_PAGE + len(pages)
                pages.append(Page(
                    number_of[key], url, result.get("title") or "Untitled", page_text(result),
                    published=result.get("published_date"),
                ))
            numbers.append(number_of[key])

    return {
        "pages": [vars(p) for p in pages],
        "claims": [{**c, "extra": found.get(c["query"], [])} for c in state["claims"]],
    }


def record_checks(state: ResearchState) -> dict[str, Any]:
    # add the subgraph's results to those for sentences that didn't change
    new = [{**check, "sentence": claim["sentence"]} for claim, check in zip(state["claims"], state["checks"])]
    kept = state["verification_results"] if state.get("revisions") else []
    return {"verification_results": kept + new}


def revise_or_finish(state: ResearchState, runtime: Runtime[ResearchSettings]) -> str:
    problems = any(r["status"] != "supported" for r in state["verification_results"])
    can_revise = state.get("revisions", 0) < _settings(runtime).max_revisions
    return "revise_report" if problems and can_revise else "finish_report"


def revise_report(state: ResearchState, runtime: Runtime[ResearchSettings]) -> dict[str, Any]:
    runtime.stream_writer("Correcting the report")
    urls = {p["number"]: p["url"] for p in state["pages"]}
    results = [
        {
            "claim": result["claim"],
            "status": result["status"],
            "sources": describe_sources(ClaimCheck.from_dict(_check(result))),
            "evidence": [
                {
                    "page": f"[{v['page']}]" if v["page"] < EXTRA_PAGE else urls[v["page"]],
                    "verdict": v["verdict"],
                    "quote": v["quote"],
                }
                for v in result["verdicts"]
            ],
        }
        for result in state["verification_results"]
    ]
    revised = drop_source_list(strip_fences(ask(_settings(runtime).draft_model, COVE_REVISER_SYSTEM, COVE_REVISER_USER.format(
        query=state["query"],
        draft=state["report"],
        verification_results=json.dumps(results, indent=2),
    ))))
    if not parse_report(revised)[0] and parse_report(state["report"])[0]:
        revised = state["report"]  # the reply lost every citation, so it isn't a usable report
    return {
        "report_draft": state["report"],
        "report": revised,
        "revisions": state.get("revisions", 0) + 1,
        "status": "revising",
    }


def _check(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "sentence"}


def finish_report(state: ResearchState) -> dict[str, Any]:
    report = state["report"]
    results = state.get("verification_results") or []
    sections = [report.rstrip()]
    if state["sources"]:
        # written here because models drop links and rename pages when they write it
        sections.append(render_source_list([
            ReportSource(i, s["title"], s["url"]) for i, s in enumerate(state["sources"], 1)
        ], [KIND_LABELS.get(s.get("kind") or "", "") for s in state["sources"]]))
    if results or state["corrections"]:
        sentences = [s.text for s in parse_report(report)[0]]
        checked = {r["sentence"] for r in results}
        sections.append(render_checklist(
            [ClaimCheck.from_dict(_check(r)) for r in results], state["corrections"],
            cited=len(sentences), checked=sum(s in checked for s in sentences),
        ))
    report = "\n\n".join(sections) + "\n"
    return {
        "report": report,
        "status": "complete",
        "messages": [{"role": "assistant", "content": report}],
    }


# --- graph ---

def build_graph(checkpointer=None):
    # the graph never changes between runs; ResearchSettings decides which path a run takes
    builder = StateGraph(ResearchState, context_schema=ResearchSettings, input_schema=ResearchInput)

    builder.add_node("plan_research", plan_research, retry_policy=RETRY)
    builder.add_node("review_plan", review_plan)
    builder.add_node("search_web", search_web, retry_policy=RETRY)
    builder.add_node("rate_pages", rate_pages, retry_policy=RETRY)
    builder.add_node("choose_sources", choose_sources)
    builder.add_node("read_source", read_source, retry_policy=RETRY)
    builder.add_node("find_gaps", find_gaps, retry_policy=RETRY)
    builder.add_node("draft_report", draft_report, retry_policy=RETRY)
    builder.add_node("pick_claims", pick_claims, retry_policy=RETRY)
    builder.add_node("search_evidence", search_evidence, retry_policy=RETRY)
    builder.add_node("gather_pages", gather_pages)
    builder.add_node("check_citations", audit_graph)
    builder.add_node("record_checks", record_checks)
    builder.add_node("revise_report", revise_report, retry_policy=RETRY)
    builder.add_node("finish_report", finish_report)

    # research, repeated while there are gaps worth filling
    builder.add_edge(START, "plan_research")
    builder.add_edge("plan_research", "review_plan")
    builder.add_conditional_edges("review_plan", search_each_question, ["search_web"])
    builder.add_edge("search_web", "rate_pages")
    builder.add_edge("rate_pages", "choose_sources")
    builder.add_conditional_edges("choose_sources", read_each_new_source, ["read_source", "find_gaps"])
    builder.add_edge("read_source", "find_gaps")
    builder.add_conditional_edges("find_gaps", search_gaps_or_draft, ["search_web", "draft_report"])

    # verification, repeated after each revision so the results describe the final text
    builder.add_conditional_edges("draft_report", verify_or_finish, ["pick_claims", "finish_report"])
    builder.add_conditional_edges("pick_claims", search_for_evidence, ["search_evidence", "gather_pages"])
    builder.add_edge("search_evidence", "gather_pages")
    builder.add_edge("gather_pages", "check_citations")
    builder.add_edge("check_citations", "record_checks")
    builder.add_conditional_edges("record_checks", revise_or_finish, ["revise_report", "finish_report"])
    builder.add_edge("revise_report", "pick_claims")
    builder.add_edge("finish_report", END)

    return builder.compile(checkpointer=checkpointer, name="research").with_config(
        max_concurrency=MAX_CONCURRENCY, recursion_limit=MAX_STEPS,
    )


research_graph = build_graph()


def run_research(query: str, **settings) -> ResearchState:
    # Convenience function to run research on a query; settings are ResearchSettings fields
    context = ResearchSettings(**settings)
    if context.review_plan:
        raise ValueError("review_plan pauses the run, so use build_graph with a checkpointer")
    return research_graph.invoke({"query": query}, context=context)
