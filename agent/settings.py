"""
Run settings, passed to the graphs as LangGraph context

The graphs are the same for every run. Nodes read these through `runtime.context`,
and LangGraph Studio shows them as a form.
"""

from dataclasses import dataclass


@dataclass
class AuditSettings:
    # models can be names, or LangChain model objects when called from Python
    verify_model: str = "gpt-5.4-mini"


@dataclass
class ResearchSettings(AuditSettings):
    draft_model: str = "gpt-4o"
    search_provider: str = "tavily"  # or "stub", or any object with a search() method
    max_searches: int = 6  # in the first round, up to half of them for original sources
    max_sources: int = 8
    min_unique_domains: int = 4
    max_rounds: int = 2  # search rounds; rounds after the first follow up on gaps
    enable_cove: bool = True
    max_revisions: int = 1  # times the report may be fixed and checked again
    report_style: str = "default"
    review_plan: bool = False  # pause for approval before searching; needs a checkpointer
