# LangGraph Definition for Agent

import json
from dataclasses import asdict
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import StateGraph, START, END

from .audit import check_claims, describe_link
from .llm import make_llm, parse_json, response_text, strip_fences
from .origins import Page, find_page_links, normalize_url
from .render import describe_sources, render_checklist
from .report import Statement, match_statement, parse_report
from .state import ResearchState, Note, VerificationClaim
from .prompts import (
    PLANNER_SYSTEM, PLANNER_USER,
    EXTRACTOR_SYSTEM, EXTRACTOR_USER,
    WRITER_SYSTEM, REPORT_STYLE_HEADERS, WRITER_USER,
    COVE_COMPILER_SYSTEM, COVE_COMPILER_USER,
    COVE_REVISER_SYSTEM, COVE_REVISER_USER,
)
from .search import SearchProvider, get_search_provider, page_text, run_search
from .extract import select_sources, format_notes_for_report, formatted_sources_list

MAX_VERIFIED_CLAIMS = 5  # each one costs a search plus a model call per page
EXTRACT_CHARS = 6000  # how much of each page the extractor reads

class ResearchAgent:
    # research agent w configable models / search

    def __init__(
            self,
            draft_model: str = "gpt-4o",
            verify_model: str = "gpt-4o-mini",
            search_provider: str | SearchProvider = "tavily",
            max_searches: int = 6,
            max_sources: int = 8,
            min_unique_domains: int = 4,
            enable_cove: bool = True,
            report_style: str = "default",
            draft_llm: Runnable | None = None,
            verify_llm: Runnable | None = None,
    ):
        self.draft_llm = draft_llm or make_llm(draft_model)
        self.verify_llm = verify_llm or make_llm(verify_model)
        self.search = (
            get_search_provider(search_provider) if isinstance(search_provider, str) else search_provider
        )
        self.max_searches = max_searches
        self.max_sources = max_sources
        self.min_unique_domains = min_unique_domains
        self.enable_cove = enable_cove
        self.report_style = report_style

    def plan_research(self, state: ResearchState) -> dict[str, Any]:
        messages = [
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(content=PLANNER_USER.format(query=state["query"])),
        ]

        response = self.draft_llm.invoke(messages)
        content = strip_fences(response_text(response))

        parsed = parse_json(content)
        if parsed:
            plan = parsed.get("subquestions", [])
            outline = parsed.get("outline", [])
        else:
            # plaintext fallback by newline
            plan = [line.strip() for line in content.split("\n") if line.strip() and len(line.strip()) > 10]
            outline = None
        
        return {
            "plan": plan[:self.max_searches],
            "outline": outline,
            "status": "searching",
            "messages": [{"role": "assistant", "content": f"Planned {len(plan[:self.max_searches])} subquestions."}],
        }
    
    def run_searches(self, state: ResearchState) -> dict[str, Any]:
        # do web searches for subquestions
        search_results = []

        for subquestion in state["plan"]:
            result = run_search(subquestion, self.search, max_results = 5)
            search_results.append(result)
        
        return {
            "search_results": search_results,
            "status": "extracting",
            "messages": [{"role": "assistant", "content": f"Ran {len(search_results)} searches."}],
        }

    def select_and_extract(self, state: ResearchState) -> dict[str, Any]:
        sources = select_sources(
            state["search_results"],
            max_sources=self.max_sources,
            min_unique_domains=self.min_unique_domains,
        )

        notes = []
        for source in sources:
            messages = [
                SystemMessage(content=EXTRACTOR_SYSTEM),
                HumanMessage(content=EXTRACTOR_USER.format(
                    query=state["query"],
                    url=source["url"],
                    title=source["title"],
                    content=source["content"][:EXTRACT_CHARS],
                )),
            ]

            response = self.draft_llm.invoke(messages)
            content = strip_fences(response_text(response))

            parsed = parse_json(content)
            if parsed:
                notes.append(Note(
                    source_url=source["url"],
                    bullets=parsed.get("bullets", []),
                    quote=parsed.get("quote"),
                    relevance=parsed.get("relevance", ""),
                    caveats=parsed.get("caveats") or [],
                ))
            else:
                notes.append(Note(
                    source_url=source["url"],
                    bullets=[content[:500]],
                    quote=None,
                    relevance="Extraction parsing failed",
                    caveats=[],
                ))

        # find repeats before writing, so copies aren't mistaken for confirmation
        repeats = [
            describe_link(link) for link in find_page_links(self._pages(sources)) if link.is_strong
        ]

        return {
            "sources": sources,
            "notes": notes,
            "repeated_sources": repeats,
            "status": "drafting",
            "messages": [{"role": "assistant", "content": f"Extracted notes from {len(sources)} sources."}],
        }

    @staticmethod
    def _pages(sources: list[dict]) -> list[Page]:
        # sources as numbered pages, matching the report's citation numbers
        return [
            Page(i, s["url"], s["title"], s["content"], published=s.get("published"))
            for i, s in enumerate(sources, 1)
        ]

    def draft_report(self, state: ResearchState) -> dict[str, Any]:
        # Generate the initial report draft.

        outline_str = "\n".join(state["outline"]) if state.get("outline") else "Use your judgment"
        notes_str = format_notes_for_report(state["notes"], state["sources"])
        sources_str = formatted_sources_list(state["sources"])

        # Inject report style guidance into the writer system prompt
        style = state.get("report_style", "default")
        style_header = REPORT_STYLE_HEADERS.get(style, REPORT_STYLE_HEADERS["default"])
        writer_system = WRITER_SYSTEM.format(style_header=style_header)

        messages = [
            SystemMessage(content=writer_system),
            HumanMessage(
                content=WRITER_USER.format(
                    query=state["query"],
                    outline=outline_str,
                    notes=notes_str,
                    sources=sources_str,
                    repeats="\n".join(f"- {r}" for r in state["repeated_sources"]) or "None found",
                )
            ),
        ]

        response = self.draft_llm.invoke(messages)
        content = response_text(response)

        next_status = "verifying" if self.enable_cove else "complete"

        return {
            "report_style": style,  # optional: keep it in state for downstream/debugging
            "report_draft": content,
            "report": None if self.enable_cove else content,
            "status": next_status,
            "messages": [] if self.enable_cove else [{"role": "assistant", "content": content}],
        }
    
    def compile_verification(self, state: ResearchState) -> dict[str, Any]:
        # Generate verification spec using CoVe approach
        messages = [
            SystemMessage(content=COVE_COMPILER_SYSTEM),
            HumanMessage(content=COVE_COMPILER_USER.format(
                query=state["query"],
                draft=state["report_draft"],
            )),
        ]
        
        parsed = parse_json(response_text(self.verify_llm.invoke(messages))) or {}
        claims = [
            VerificationClaim(
                claim=c["claim"],
                source_in_draft=c.get("source_in_draft") or "",
                verification_query=c.get("verification_query") or c["claim"],
                status="pending",
            )
            for c in parsed.get("claims") or []
            if isinstance(c, dict) and c.get("claim")
        ]
        verification_focus = parsed.get("verification_focus", "")

        if not claims:
            # never skip verification just because the model's reply was unusable
            statements, _ = parse_report(state["report_draft"])
            claims = [
                VerificationClaim(
                    claim=s.text, source_in_draft="", verification_query=s.text, status="pending",
                )
                for s in statements
            ]
            verification_focus = "First cited statements in the draft"

        return {
            "verification_spec": {
                "claims": claims[:MAX_VERIFIED_CLAIMS],
                "verification_focus": verification_focus,
            },
            "status": "verifying",
        }

    def verify_claims(self, state: ResearchState) -> dict[str, Any]:
        # Check each claim against the pages it cites, plus a fresh search
        claims = state["verification_spec"]["claims"]
        statements, _ = parse_report(state["report_draft"])
        pages = self._pages(state["sources"])
        number_of = {normalize_url(p.url): p.number for p in pages}
        # number new pages past anything the draft cites, so a made-up [12] can't match one
        next_number = max([len(pages), *(n for s in statements for n in s.cites)]) + 1

        to_check = []
        for claim in claims:
            result = run_search(claim["verification_query"], self.search, max_results=3)
            found = []
            for r in result["results"]:
                url = r.get("url", "")
                if not url:
                    continue
                key = normalize_url(url)
                if key not in number_of:
                    number_of[key] = next_number
                    pages.append(Page(
                        next_number, url, r.get("title") or "Untitled", page_text(r),
                        published=r.get("published_date"),
                    ))
                    next_number += 1
                found.append(number_of[key])

            # the draft's own sentence knows which sources it cites
            statement = match_statement(claim["claim"], statements)
            cites = statement.cites if statement else []
            context = statement.context if statement else ""
            to_check.append((Statement(claim["claim"], cites, context), cites, found))

        checks = check_claims(to_check, pages, self.verify_llm)
        by_number = {p.number: p for p in pages}

        return {
            "verification_results": [
                VerificationClaim(
                    claim=claim["claim"],
                    source_in_draft=claim["source_in_draft"],
                    verification_query=claim["verification_query"],
                    status=check.status,
                    source_summary=describe_sources(check),
                    evidence=[
                        {
                            "url": by_number[v.page].url if v.page in by_number else "",
                            **asdict(v),
                        }
                        for v in check.verdicts
                    ],
                )
                for claim, check in zip(claims, checks)
            ],
            "verification_checklist": render_checklist(checks) if checks else "",
            "status": "revising",
        }

    def revise_report(self, state: ResearchState) -> dict[str, Any]:
        # Produce final report incorporating verification results.
        verification_str = json.dumps(
            [
                {
                    "claim": c["claim"],
                    "status": c["status"],
                    "sources": c["source_summary"],
                    "evidence": [
                        {
                            "page": f"[{e['page']}]" if e["page"] <= len(state["sources"]) else e["url"],
                            "verdict": e["verdict"],
                            "quote": e["quote"],
                        }
                        for e in c["evidence"]
                    ],
                }
                for c in (state.get("verification_results") or [])
            ],
            indent=2,
        )
        
        messages = [
            SystemMessage(content=COVE_REVISER_SYSTEM),
            HumanMessage(content=COVE_REVISER_USER.format(
                query=state["query"],
                draft=state["report_draft"],
                verification_results=verification_str,
            )),
        ]
        
        content = strip_fences(response_text(self.draft_llm.invoke(messages)))
        if checklist := state.get("verification_checklist"):
            content += f"\n\n{checklist}\n"

        return {
            "report": content,
            "status": "complete",
            "messages": [{"role": "assistant", "content": content}],
        }


def build_graph(
    draft_model: str = "gpt-4o",
    verify_model: str = "gpt-4o-mini",
    search_provider: str | SearchProvider = "tavily",
    max_searches: int = 6,
    max_sources: int = 8,
    min_unique_domains: int = 4,
    enable_cove: bool = True,
    report_style: str = "default",
    draft_llm: Runnable | None = None,
    verify_llm: Runnable | None = None,
) -> StateGraph:
    # Build and return the research agent graph
    
    agent = ResearchAgent(
        draft_model=draft_model,
        verify_model=verify_model,
        search_provider=search_provider,
        max_searches=max_searches,
        max_sources=max_sources,
        min_unique_domains=min_unique_domains,
        enable_cove=enable_cove,
        report_style=report_style,
        draft_llm=draft_llm,
        verify_llm=verify_llm,
    )
    
    # Create graph
    graph = StateGraph(ResearchState)
    
    # Add nodes
    graph.add_node("plan_research", agent.plan_research)
    graph.add_node("run_searches", agent.run_searches)
    graph.add_node("select_and_extract", agent.select_and_extract)
    graph.add_node("draft_report", agent.draft_report)
    
    if enable_cove:
        graph.add_node("compile_verification", agent.compile_verification)
        graph.add_node("verify_claims", agent.verify_claims)
        graph.add_node("revise_report", agent.revise_report)
    
    # Add edges; baseline flow
    graph.add_edge(START, "plan_research")
    graph.add_edge("plan_research", "run_searches")
    graph.add_edge("run_searches", "select_and_extract")
    graph.add_edge("select_and_extract", "draft_report")
    
    if enable_cove:
        # CoVe verification flow
        graph.add_edge("draft_report", "compile_verification")
        graph.add_edge("compile_verification", "verify_claims")
        graph.add_edge("verify_claims", "revise_report")
        graph.add_edge("revise_report", END)
    else:
        graph.add_edge("draft_report", END)
    
    return graph.compile()


def run_research(
    query: str,
    **config_kwargs,
) -> ResearchState:
    # Convenience function to run research on a query.
    graph = build_graph(**config_kwargs)
    
    initial_state: ResearchState = {
        "messages": [{"role": "user", "content": query}],
        "query": query,
        "plan": [],
        "outline": None,
        "search_results": [],
        "sources": [],
        "notes": [],
        "repeated_sources": [],
        "report_draft": None,
        "report": None,
        "verification_spec": None,
        "verification_results": None,
        "verification_checklist": None,
        "status": "planning",
        "error": None,
        "report_style": config_kwargs.get("report_style", "default"),
    }
    
    final_state = graph.invoke(initial_state)
    return final_state