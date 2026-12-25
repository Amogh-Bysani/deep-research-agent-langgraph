"""
LangGraph behaviour - parallel steps, loops, retries, pausing and resuming
"""

import json
import re
import threading

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import ResearchSettings, build_graph, prompts, run_research
from agent.cli import main
from agent.report import parse_report
from tests.conftest import fake_reply


class Search:
    """Two pages per question on their own sites. `before(query)` can wait or fail."""

    def __init__(self, before=lambda query: None):
        self.before = before
        self.queries = []

    def search(self, query, max_results=5):
        self.queries.append(query)
        self.before(query)
        name = re.sub(r"\W+", "-", query.lower()).strip("-")
        return [
            {"url": f"https://{name}-{i}.example/", "title": f"{query} {i}", "content": f"Page {i} is about {query}."}
            for i in (1, 2)
        ]


def model(**replies):
    """The usual scripted model with some replies replaced, e.g. PLANNER={...} or WRITER=lambda prompt: ..."""
    def reply(messages):
        system, user = messages[0].content, messages[1].content
        for name, value in replies.items():
            # the writer's prompt has the report style filled in, so compare how it starts
            if system.startswith(getattr(prompts, f"{name}_SYSTEM").split("{")[0][:60]):
                value = value(user) if callable(value) else value
                return AIMessage(content=value if isinstance(value, str) else json.dumps(value))
        return fake_reply(messages)
    return RunnableLambda(reply)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    # retries wait between attempts; skip that here
    monkeypatch.setattr("langgraph.pregel._retry.time.sleep", lambda seconds: None)


# --- parallel steps ---

def test_searches_run_at_the_same_time():
    together = threading.Barrier(2, timeout=5)  # breaks unless both searches are running at once
    run_research("q", search_provider=Search(lambda q: together.wait()), enable_cove=False, max_rounds=1)


def test_results_keep_their_order_when_steps_finish_out_of_order():
    # sleeping on the real clock: the first question finishes last
    pause = threading.Event()
    search = Search(lambda q: pause.wait(0.2) if q == "What is it?" else None)
    state = run_research("q", search_provider=search, enable_cove=False, max_rounds=1)
    assert [r["query"] for r in state["search_results"]] == ["What is it?", "Why does it matter?"]
    assert [n["source_url"] for n in state["notes"]] == [s["url"] for s in state["sources"]]


def test_unusable_plan_falls_back_to_the_query():
    search = Search()
    odd = model(PLANNER={"subquestions": [{"q": "not text"}, None, " "], "outline": [1]})
    run_research("harbor ferries", search_provider=search, draft_model=odd, enable_cove=False, max_rounds=1)
    assert search.queries == ["harbor ferries"]


# --- searching again for gaps ---

def test_gaps_are_searched_and_new_sources_are_added_at_the_end():
    search = Search()
    gaps = {"questions": ["what is it?", "How much does it cost?"]}  # the first was already searched
    state = run_research(
        "q", search_provider=search, draft_model=model(GAP_FINDER=gaps), enable_cove=False, max_sources=4,
    )
    assert search.queries.count("How much does it cost?") == 1
    assert len(search.queries) == 3
    assert state["rounds"] == 2
    assert len(state["sources"]) == len(state["notes"]) == 4
    assert "cost" in state["sources"][3]["url"] and "cost" not in state["sources"][2]["url"]


def test_half_the_searches_go_to_original_sources():
    plan = model(PLANNER={
        "subquestions": [f"question {i}" for i in range(8)],
        "source_searches": [f"report site:agency{i}.example" for i in range(5)],
    })
    for limit, questions, originals in ((6, 3, 3), (3, 2, 1), (1, 1, 0)):
        search = Search()
        run_research(
            "q", search_provider=search, draft_model=plan, enable_cove=False, max_rounds=1, max_searches=limit,
        )
        assert sum("site:" in q for q in search.queries) == originals
        assert sum("site:" not in q for q in search.queries) == questions


def test_ratings_decide_what_is_read_and_are_shown_in_the_report():
    def rate(prompt):
        lines = re.findall(r"^(\d+)\. (\S+)", prompt, re.M)
        return {n: [2, "official"] if url.endswith("-2.example/") else [0, "company"] for n, url in lines}

    state = run_research("q", search_provider=Search(), verify_model=model(PAGE_RATER=rate), enable_cove=False)
    assert len(state["sources"]) == 2 and all(s["url"].endswith("-2.example/") for s in state["sources"])
    assert state["report"].count("-2.example/ (official)") == 2


@pytest.mark.parametrize("reply", ["not json", "[]", {"1": "news", "7": [2]}])
def test_unusable_ratings_fall_back_to_search_order(reply):
    state = run_research("q", search_provider=Search(), verify_model=model(PAGE_RATER=reply), enable_cove=False)
    assert [s["title"] for s in state["sources"]] == [
        "What is it? 1", "Why does it matter? 1", "What is it? 2", "Why does it matter? 2",
    ]
    assert state["sources"][0]["kind"] == ""


def test_pages_that_all_miss_the_topic_leave_no_report_except_offline():
    def reject(prompt):
        return {n: [0, "news"] for n in re.findall(r"^(\d+)\. ", prompt, re.M)}

    for provider, found in ((Search(), False), ("stub", True)):
        state = run_research("q", search_provider=provider, verify_model=model(PAGE_RATER=reject), enable_cove=False)
        assert bool(state["sources"]) == found
        assert ("no report was written" in state["report"]) != found


def test_the_reader_sees_the_part_of_a_long_document_that_matters():
    class Report:
        def search(self, query, max_results=5):
            filler = "This chapter lists the members of the committee and the dates of its meetings. " * 300
            text = filler + "Ferry ridership fell by 41 percent after the bridge opened. " + filler
            return [{"url": "https://a.example/", "title": "Report", "content": "Ferry ridership", "raw_content": text}]

    read = []
    reader = model(EXTRACTOR=lambda prompt: read.append(prompt) or {"bullets": ["x"]})
    run_research("ferry ridership", search_provider=Report(), draft_model=reader, enable_cove=False, max_rounds=1)
    assert "41 percent" in read[0] and len(read[0].split()) < 1500


def test_search_rounds_are_limited():
    endless = model(GAP_FINDER=lambda prompt: {"questions": [f"More after {prompt.count('- ')}?"]})
    state = run_research("q", search_provider=Search(), draft_model=endless, enable_cove=False, max_rounds=3, max_sources=50)
    assert state["rounds"] == 3
    asked = model(GAP_FINDER=lambda prompt: pytest.fail("asked for gaps with no rounds left"))
    assert run_research("q", search_provider=Search(), draft_model=asked, enable_cove=False, max_rounds=1)["rounds"] == 1


def test_nothing_found_means_no_report_is_made_up():
    class Empty:
        def search(self, query, max_results=5):
            return []

    writes = model(WRITER=lambda prompt: pytest.fail("wrote a report from nothing"))
    state = run_research("q", search_provider=Empty(), draft_model=writes)
    assert state["status"] == "complete"
    assert "No usable sources" in state["report"]


# --- checking again after a correction ---

DRAFT = "The ferry runs daily [1].\n\nTickets cost four dollars [2].\n\n## Sources\n1. https://a.example\n2. https://b.example"
FIXED = DRAFT.replace("The ferry runs daily", "The ferry runs on weekdays")


def judge(prompt):
    claim = re.search(r"^Claim: (.*)$", prompt, re.M).group(1)
    page = re.search(r"<page>\n(.*?)\n</page>", prompt, re.DOTALL).group(1)
    return {"verdict": "contradicted" if "daily" in claim else "supported", "quote": page, "credited_to": None}


def checker(judged, claims=("The ferry runs daily", "Tickets cost four dollars")):
    return model(
        COVE_COMPILER={"claims": [{"claim": c} for c in claims]},
        CLAIM_JUDGE=lambda prompt: judged.append(re.search(r"^Claim: (.*)$", prompt, re.M).group(1)) or judge(prompt),
    )


def test_corrected_claims_are_checked_again_and_the_checklist_matches_the_final_text():
    judged = []
    state = run_research(
        "q", search_provider=Search(), draft_model=model(WRITER=DRAFT, COVE_REVISER=FIXED), verify_model=checker(judged),
    )
    assert [(r["claim"], r["status"]) for r in state["verification_results"]] == [
        ("Tickets cost four dollars", "supported"), ("The ferry runs on weekdays.", "supported"),
    ]
    assert judged.count("The ferry runs on weekdays.") == 1  # checked once, against its cited page
    body, checklist = state["report"].split("## Verification Checklist")
    assert "daily" not in body
    table, corrected = checklist.split("Reworded or removed after checking:")
    assert "daily" not in table and "The ferry runs daily (contradicted by the cited page)" in corrected


def test_report_with_nothing_wrong_is_not_rewritten():
    drafts = model(WRITER=FIXED, COVE_REVISER=lambda prompt: pytest.fail("rewrote a correct report"))
    check = checker([], claims=["The ferry runs on weekdays"])
    state = run_research("q", search_provider=Search(), draft_model=drafts, verify_model=check)
    assert "The ferry runs on weekdays [1].\n\nTickets cost four dollars [2]." in state["report"]
    assert state["verification_results"][0]["status"] == "supported"


def test_corrections_stop_at_the_limit_and_the_problem_is_still_shown():
    stubborn = model(WRITER=DRAFT, COVE_REVISER=DRAFT)
    state = run_research("q", search_provider=Search(), draft_model=stubborn, verify_model=checker([]), max_revisions=2)
    assert state["revisions"] == 2
    assert "| The ferry runs daily | Contradicted by the cited page |" in state["report"]


def test_a_revision_that_loses_the_citations_is_thrown_away():
    broken = model(WRITER=DRAFT, COVE_REVISER="Sorry, I can't help with that.")
    state = run_research("q", search_provider=Search(), draft_model=broken, verify_model=checker([]))
    assert "The ferry runs daily [1].\n\nTickets cost four dollars [2]." in state["report"]


def test_the_source_list_is_the_real_one_whatever_the_model_writes():
    renamed = DRAFT.replace("https://a.example", "Official Ferry Report").replace("https://b.example", "City Hall")
    for cove in (False, True):
        state = run_research(
            "q", search_provider=Search(), draft_model=model(WRITER=renamed, COVE_REVISER=renamed),
            verify_model=checker([]), enable_cove=cove,
        )
        assert "Official Ferry Report" not in state["report"] and state["report"].count("## Sources") == 1
        _, listed = parse_report(state["report"])
        assert [(s.number, s.title, s.url) for s in listed] == [
            (i, s["title"], s["url"]) for i, s in enumerate(state["sources"], 1)
        ]


def test_the_checklist_says_when_some_sentences_were_not_checked():
    def checklist(claims):
        drafts = model(WRITER=FIXED)
        return run_research("q", search_provider=Search(), draft_model=drafts, verify_model=checker([], claims))["report"]

    assert "Checked 1 of the report's 2 cited sentences." in checklist(["Tickets cost four dollars"])
    assert "not checked" not in checklist(["The ferry runs on weekdays", "Tickets cost four dollars"])


# --- failures ---

class Failure(Exception):
    def __init__(self, status_code):
        super().__init__(f"error {status_code}")
        self.status_code = status_code


def failing(status_code, times):
    left = [times]

    def before(query):
        if query == "Why does it matter?" and left[0]:
            left[0] -= 1
            raise Failure(status_code)
    return Search(before)


def test_temporary_errors_are_retried_without_repeating_other_steps():
    search = failing(429, times=2)
    assert run_research("q", search_provider=search, enable_cove=False, max_rounds=1)["status"] == "complete"
    assert sorted(search.queries) == ["What is it?"] + ["Why does it matter?"] * 3


def test_a_wrong_key_stops_at_once():
    search = failing(401, times=9)
    with pytest.raises(Failure):
        run_research("q", search_provider=search, enable_cove=False)
    assert search.queries.count("Why does it matter?") == 1


def test_a_rejected_question_is_skipped():
    state = run_research("q", search_provider=failing(400, times=9), enable_cove=False, max_rounds=1)
    assert state["status"] == "complete"
    assert [len(r["results"]) for r in state["search_results"]] == [2, 0]


# --- pausing and resuming ---

def test_a_stopped_run_continues_with_only_the_step_that_failed():
    search = failing(401, times=1)
    graph, config = build_graph(InMemorySaver()), {"configurable": {"thread_id": "1"}}
    settings = ResearchSettings(search_provider=search, enable_cove=False, max_rounds=1)
    with pytest.raises(Failure):
        graph.invoke({"query": "q"}, config, context=settings)
    state = graph.invoke(None, config, context=settings)
    assert state["status"] == "complete"
    assert sorted(search.queries) == ["What is it?", "Why does it matter?", "Why does it matter?"]


def test_the_plan_can_be_changed_before_searching():
    search = Search()
    graph, config = build_graph(InMemorySaver()), {"configurable": {"thread_id": "1"}}
    settings = ResearchSettings(search_provider=search, enable_cove=False, review_plan=True)
    graph.invoke({"query": "q"}, config, context=settings)
    assert graph.get_state(config).interrupts[0].value["questions"] == ["What is it?", "Why does it matter?"]
    assert search.queries == []

    state = graph.invoke(Command(resume=["Only this?", " "]), config, context=settings)
    assert search.queries == ["Only this?"]
    assert state["status"] == "complete"


def test_command_pauses_for_the_plan_and_resumes_with_its_own_settings(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("agent.runs.RUNS_FILE", tmp_path / "runs.sqlite")
    out = tmp_path / "report.md"

    def run(*args, answers=()):
        replies = iter(answers)

        def answer(prompt):
            try:
                return next(replies)
            except StopIteration:
                raise EOFError from None
        monkeypatch.setattr("builtins.input", answer)
        monkeypatch.setattr("sys.argv", ["research", *args])
        main()

    with pytest.raises(SystemExit):
        run("ferry", "--search-provider", "stub", "--style", "bullet", "--review-plan")
    run_id = re.search(r"research --resume (\w+)", capsys.readouterr().err).group(1)

    styles = []
    monkeypatch.setattr("agent.llm.chat_model", lambda name: RunnableLambda(
        lambda messages: styles.append(prompts.REPORT_STYLE_HEADERS["bullet"] in messages[0].content) or fake_reply(messages)
    ))
    # drop the first question, add one, then start
    run("--resume", run_id, "-o", str(out), answers=["1", "What changed?", ""])
    printed = capsys.readouterr()
    assert "Searching: What changed?" in printed.err and "Searching: What is it?" not in printed.err
    assert any(styles)
    assert "Stub report" in out.read_text()


def test_command_only_offers_to_resume_when_something_was_saved(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("agent.runs.RUNS_FILE", tmp_path / "runs.sqlite")
    monkeypatch.setattr("sys.argv", ["research", "ferry", "--search-provider", "stub"])
    for broken_step, offered in ((prompts.PLANNER_SYSTEM, False), (prompts.EXTRACTOR_SYSTEM, True)):
        def reply(messages, broken=broken_step):
            if messages[0].content == broken:
                raise Failure(401)
            return fake_reply(messages)
        monkeypatch.setattr("agent.llm.chat_model", lambda name, reply=reply: RunnableLambda(reply))
        with pytest.raises(SystemExit):
            main()
        printed = capsys.readouterr().err
        assert "error 401" in printed
        assert ("--resume" in printed) == offered


def test_progress_is_reported_from_inside_the_citation_check():
    graph = build_graph()
    lines = [line for _, line in graph.stream(
        {"query": "q"}, context=ResearchSettings(search_provider="stub"), stream_mode="custom", subgraphs=True,
    )]
    assert lines[0] == "Planning the research"
    assert "Checking claim 1 against [1] example.com" in lines
