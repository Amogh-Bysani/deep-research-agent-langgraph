"""
Pipeline behaviour - does the research graph use what the checks find?
"""

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent import prompts
from agent.extract import read_rating, select_sources
from agent.graph import run_research
from agent.search import page_text
from tests.conftest import fake_reply

STORY = (
    "The harbor ferry will stop running on Sundays from the first of May because ridership has fallen by half "
    "since the new bridge opened. Weekday crossings are unchanged. Monthly passes stay valid on the bus. "
    "The terminal cafe will also close on Sundays, but the ticket office will open as usual."
)


def result(url, text, **extra):
    return {"url": url, "title": url, "content": text[:80], "raw_content": text, **extra}


class Search:
    def __init__(self, *results):
        self.results = list(results)

    def search(self, query, max_results=5):
        return self.results


def test_reprints_do_not_use_up_source_slots():
    other = "Dredging of the inner channel begins in June. " * 10
    sources = select_sources([{"query": "q", "results": [
        result("https://a.example/1", STORY), result("https://b.example/2", STORY), result("https://c.example/3", other),
    ]}], max_sources=2)
    assert [s["domain"] for s in sources] == ["a.example", "c.example"]


def test_every_question_gets_a_source_before_any_gets_two():
    found = [
        {"query": q, "results": [result(f"https://{q}{i}.example/", f"Words about {q} number {i}.") for i in range(5)]}
        for q in "abc"
    ]
    first = select_sources(found, max_sources=4)
    assert [s["domain"] for s in first] == ["a0.example", "b0.example", "c0.example", "a1.example"]
    # sources already chosen keep their place, and so their citation numbers
    more = select_sources(found[2:], max_sources=5, chosen=first)
    assert more[:4] == first and more[4]["domain"] == "c1.example"


def found(*pages):
    # one search result per (address, fit, kind), and the ratings that go with them
    results = [result(url, f"Words about {url} and nothing else.") for url, _, _ in pages]
    return {"query": "q", "results": results}, {url: {"fit": fit, "kind": kind} for url, fit, kind in pages}


def picked(*searches, **options):
    ratings = {url: rating for _, rated in searches for url, rating in rated.items()}
    sources = select_sources([search for search, _ in searches], ratings=ratings, **options)
    return [s["url"].removeprefix("https://") for s in sources]


def test_reliable_pages_come_first_and_other_topics_are_left_out():
    search = found(
        ("https://vendor.example", 2, "company"), ("https://feed.example", 0, "official"),
        ("https://paper.example", 1, "news"), ("https://agency.example", 2, "official"),
    )
    assert picked(search, max_sources=8) == ["agency.example", "paper.example", "vendor.example"]


def test_company_pages_only_fill_in_until_there_are_enough_sites():
    good = [(f"https://good{i}.example", 2, "news") for i in range(2)]
    weak = [(f"https://weak{i}.example", 2, "company") for i in range(5)]
    assert picked(found(*weak, *good), min_unique_domains=3) == ["good0.example", "good1.example", "weak0.example"]
    assert len(picked(found(*weak), min_unique_domains=4)) == 4  # still a report when nothing better exists


def test_one_site_gets_extra_pages_only_when_nothing_else_is_left():
    one_site = [(f"https://agency.example/{name}", 2, "official") for name in ("a", "b", "c")]
    other = ("https://other.example", 1, "news")
    assert picked(found(*one_site, other)) == [
        "agency.example/a", "agency.example/b", "other.example", "agency.example/c",
    ]


@pytest.mark.parametrize("first, second", [
    ("filings.example/1338042/R17.htm", "filings.example/1535527/R17.htm"),
    ("trials.example/NCT02945410/plan_000.pdf", "trials.example/NCT02846558/plan_000.pdf"),
    ("news.example/2024", "news.example/reports/2024/storms"),
    ("agency.example/reports/800-118", "agency.example/reports/800-118/chapter-two"),
])
def test_similar_addresses_can_be_different_documents(first, second):
    search = found((f"https://{first}", 2, "official"), (f"https://{second}", 2, "official"))
    assert picked(search) == [first, second]


def test_a_paper_and_its_landing_page_are_one_source():
    papers = [(f"https://{path}", 2, "research") for path in (
        "nber.example/papers/w36067", "nber.example/files/w36067/w36067.pdf", "nber.example/papers/w35331",
        "elsewhere.example/w36067",
    )]
    assert picked(found(*papers)) == [
        "nber.example/papers/w36067", "nber.example/papers/w35331", "elsewhere.example/w36067",
    ]


@pytest.mark.parametrize("reply, rating", [
    ([2, "news"], {"fit": 2, "kind": "news"}), ([0, "official"], {"fit": 0, "kind": "official"}),
    ([3, "news"], None), ([2, "blog"], None), ("news", None), ([2, ["news"]], None), (None, None),
])
def test_only_usable_ratings_are_kept(reply, rating):
    assert read_rating(reply) == rating


def test_page_text_drops_menus():
    raw = "[Home](/) [News](/n)\nSports\nWeather\n" + STORY + "\nMore stories\n"
    assert page_text({"raw_content": raw, "content": "short"}) == STORY
    assert page_text({"raw_content": None, "content": "short"}) == "short"


def test_writer_is_told_which_sources_repeat():
    quote = STORY.split(". Weekday")[0]
    article = (
        "Commuters gathered at the dock on Friday to share their worries. Some have used the boat for thirty "
        "years, and several said the bus takes twice as long in winter. A petition had two hundred names by noon. "
        "The mayor has promised to raise the question at the next council session, though she warned that the "
        f'budget is tight. "{quote}," the port said.'
    )
    seen = []

    def record(messages):
        seen.append(messages)
        return fake_reply(messages)

    run_research("ferry", search_provider=Search(
        result("https://port.example/notice", STORY), result("https://news.example/ferry", article),
    ), enable_cove=False, draft_model=RunnableLambda(record))
    writer_prompt = seen[-1][1].content
    assert "[2] repeats [1] word for word" in writer_prompt
    assert "Caveat: Stub data" in writer_prompt


def test_unreadable_claim_list_still_gets_checked():
    def reply(messages):
        if messages[0].content == prompts.COVE_COMPILER_SYSTEM:
            return AIMessage(content="Sorry, I can't do that.")
        return fake_reply(messages)

    state = run_research("topic", search_provider="stub", verify_model=RunnableLambda(reply))
    assert len(state["verification_results"]) == 2
    assert "## Verification Checklist" in state["report"]


def test_made_up_citation_is_not_checked_against_a_search_result():
    def write(messages):
        if messages[0].content in (prompts.PLANNER_SYSTEM, prompts.EXTRACTOR_SYSTEM):
            return fake_reply(messages)
        return AIMessage(content="The ferry stops on Sundays from May [2].\n\n## Sources\n1. [A](https://a.example/1)")

    class Growing(Search):
        def search(self, query, max_results=5):
            url = "https://a.example/1" if query != "check" else "https://new.example/2"
            return [result(url, STORY)]

    def verify(messages):
        if messages[0].content == prompts.COVE_COMPILER_SYSTEM:
            return AIMessage(content=json.dumps({"claims": [
                {"claim": "The ferry stops on Sundays from May", "verification_query": "check"},
            ]}))
        return fake_reply(messages)

    state = run_research(
        "ferry", search_provider=Growing(), draft_model=RunnableLambda(write), verify_model=RunnableLambda(verify),
    )
    claim = state["verification_results"][0]
    assert claim["status"] == "unreadable"
    assert {v["page"]: v["cited"] for v in claim["verdicts"]} == {2: True, 1001: False}
