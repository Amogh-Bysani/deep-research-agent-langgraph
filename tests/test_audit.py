"""
Claim checks - can a wrong or made-up answer from the model get through?
"""

import json
import re
from pathlib import Path
from typing import TypedDict

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import START, StateGraph

from agent.audit import ClaimCheck, find_quote, pick_excerpts
from agent.audit_cli import main
from agent.audit_graph import audit_graph
from agent.origins import Page
from agent.render import describe_sources, render_claim
from agent.settings import AuditSettings

WALL_MYTH = Page(1, "https://space.example/wall", "Wall myths", (
    "It is a popular myth that the Great Wall of China is visible from the Moon. "
    "Astronauts have said that no single structure can be made out from that distance."
))


def judge(*answers):
    """A model that gives these answers in order, one per page checked."""
    replies = iter(answers)

    def reply(_):
        answer = next(replies)
        if isinstance(answer, Exception):
            raise answer
        return AIMessage(content=answer if isinstance(answer, str) else json.dumps(answer))

    return RunnableLambda(reply)


def answer(verdict, quote=None, credited_to=None):
    return {"verdict": verdict, "quote": quote, "credited_to": credited_to}


class Rejected(Exception):
    status_code = 400


@pytest.fixture(autouse=True)
def separate_runs_file(monkeypatch, tmp_path):
    monkeypatch.setattr("agent.runs.RUNS_FILE", tmp_path / "runs.sqlite")


def check(pages, llm, cites=None, claim="The claim being checked"):
    result = audit_graph.invoke(
        {
            "claims": [{"claim": claim, "cites": cites or [p.number for p in pages]}],
            "pages": [vars(p) for p in pages],
        },
        # one at a time, so answers line up with pages
        {"max_concurrency": 1},
        context=AuditSettings(verify_model=llm),
    )
    return ClaimCheck.from_dict(result["checks"][0])


def test_evidence_that_debunks_a_claim_does_not_confirm_it():
    # the old word-matching check marked exactly this case "confirmed"
    result = check([WALL_MYTH], judge(answer("contradicted", "It is a popular myth")))
    assert result.status == "contradicted"
    assert result.groups == []


def test_unrelated_page_does_not_confirm_a_claim():
    page = Page(1, "https://food.example", "Pasta", "The best pasta recipe uses the freshest basil.")
    assert check([page], judge(answer("not_found"))).status == "not_found"


def test_made_up_quote_is_rejected():
    result = check([WALL_MYTH], judge(answer("supported", "The wall is easily seen from the Moon")))
    assert result.status == "unclear"
    assert "isn't on the page" in result.verdicts[0].note


@pytest.mark.parametrize("reply", ["not json", "[]", '{"verdict": "definitely"}', '{"verdict": "supported"}'])
def test_unusable_answers_never_count_as_support(reply):
    assert check([WALL_MYTH], judge(reply)).status == "unclear"


def test_one_refused_page_is_reported_but_refusing_every_page_raises():
    good = answer("supported", "It is a popular myth")
    two = [WALL_MYTH, Page(2, "https://b.example", "B", "Something else entirely.")]
    result = check(two, judge(good, Rejected("flagged")))
    assert [v.verdict for v in result.verdicts] == ["supported", "unclear"]
    assert "refused" in result.verdicts[1].note
    with pytest.raises(RuntimeError, match="no such model"):
        check(two, judge(Rejected("no such model"), Rejected("no such model")))


def test_citation_to_a_missing_source_is_flagged():
    result = check([WALL_MYTH], judge(answer("not_found")), cites=[1, 9])
    assert result.verdicts[1].verdict == "unreadable"
    assert "isn't in the source list" in result.verdicts[1].note


def test_find_quote_ignores_punctuation_and_allows_gaps():
    text = "Rates rose, sharply;\nthen they   fell in “early” March."
    assert find_quote(text, "rates rose sharply then they fell") is not None
    assert find_quote(text, "Rates rose ... early March") is not None
    assert find_quote(text, "early March ... Rates rose") is None
    assert find_quote(text, "") is None


def test_quote_joined_from_two_passages_shows_the_gap():
    page = Page(1, "https://a.example", "Outage", (
        "The outage came from a gap in how updates were tested. Nobody was hurt. "
        "Reading the missing field pushed the driver past valid memory."
    ))
    joined = "The outage came from a gap in how updates were tested. Reading the missing field pushed the driver"
    result = check([page], judge(answer("supported", joined)))
    assert result.verdicts[0].quote == (
        "The outage came from a gap in how updates were tested ... Reading the missing field pushed the driver"
    )


def test_quote_with_a_changed_ending_is_rejected():
    text = "Phone bans in schools do not improve grades, the study found. Sleep did improve over the summer."
    assert find_quote(text, "Phone bans in schools do improve grades") is None
    assert find_quote(text, "Phone bans in schools do not improve sleep") is None


def test_long_pages_keep_the_relevant_part():
    filler = "Nothing of interest happened on this ordinary day in town. " * 400
    text = filler + "The turbine output reached 412 megawatts in testing. " + filler
    excerpt, shortened = pick_excerpts(text, "Turbine output reached 412 megawatts")
    assert shortened and "412 megawatts" in excerpt
    assert len(excerpt.split()) < 1000


# --- how many sources is that really? ---

def test_pages_crediting_the_same_party_are_one_source():
    # both reworded, so text matching can't see it
    a = Page(1, "https://a.example", "A", "Fuel use dropped by a tenth, according to the Harbor Transit Board.")
    b = Page(2, "https://b.example", "B", "The Harbor Transit Board says it now burns 10% less diesel.")
    result = check([a, b], judge(
        answer("supported", "Fuel use dropped by a tenth", "the Harbor Transit Board"),
        answer("supported", "it now burns 10% less diesel", "The Harbor Transit Board"),
    ))
    assert [g.pages for g in result.groups] == [[1, 2]]
    assert result.groups[0].original is None
    assert "Harbor Transit Board" in result.groups[0].credited


def test_vague_credits_do_not_merge_pages():
    a = Page(1, "https://a.example", "A", "Fuel use dropped by a tenth, officials said.")
    b = Page(2, "https://b.example", "B", "Officials reported that it now burns less diesel.")
    result = check([a, b], judge(
        answer("supported", "Fuel use dropped by a tenth", "officials"),
        answer("supported", "it now burns less diesel", "Officials"),
    ))
    assert len(result.groups) == 2


def test_being_mentioned_in_a_headline_is_not_being_the_publisher():
    a = Page(1, "https://news.example", "Regulators sue Acme Turbines over blade failures", "The suit was filed Monday.")
    b = Page(2, "https://b.example", "B", "The blades passed testing, according to Acme Turbines.")
    result = check([a, b], judge(
        answer("supported", "The suit was filed Monday"),
        answer("supported", "The blades passed testing", "Acme Turbines"),
    ))
    assert len(result.groups) == 2


def test_shared_text_only_counts_where_the_claim_rests_on_it():
    # the article quotes the notice about hours, but did its own reporting on the cause
    shared = "the bridge will be closed to all traffic from nine in the evening until five in the morning"
    notice = Page(1, "https://city.example", "Notice", f"Tonight {shared}. The cause is a damaged joint.")
    article = Page(2, "https://news.example", "News", f'"Tonight {shared}," the city said. Our photos show a cracked joint.')
    same = check([notice, article], judge(
        answer("supported", "closed to all traffic from nine"), answer("supported", "closed to all traffic from nine"),
    ))
    own = check([notice, article], judge(
        answer("supported", "The cause is a damaged joint"), answer("supported", "Our photos show a cracked joint"),
    ))
    assert len(same.groups) == 1
    assert len(own.groups) == 2


def test_output_never_calls_pages_independent():
    a = Page(1, "https://a.example", "A", "Fuel use dropped by a tenth.")
    b = Page(2, "https://b.example", "B", "It now burns less diesel.")
    result = check([a, b], judge(
        answer("supported", "Fuel use dropped by a tenth"), answer("supported", "It now burns less diesel"),
    ))
    assert describe_sources(result) == "2 pages back this. No shared source found between them."
    assert "independent" not in render_claim(1, result)


# --- the graph in someone else's app ---

def test_works_as_a_node_in_another_graph():
    class Host(TypedDict):
        report: str
        checks: list[dict]
        verdict: str

    builder = StateGraph(Host)
    builder.add_node("write", lambda state: {"report": Path("examples/audit/report.md").read_text()})
    builder.add_node("check_citations", audit_graph)
    builder.add_node("decide", lambda state: {"verdict": state["checks"][0]["status"]})
    builder.add_edge(START, "write")
    builder.add_edge("write", "check_citations")
    builder.add_edge("check_citations", "decide")

    # no settings passed, and the example's addresses don't exist
    result = builder.compile().invoke({"report": ""})
    assert result["verdict"] == "unreadable"
    assert len(result["checks"]) == 4


# --- the command ---

EXAMPLE = ["examples/audit/report.md", "--pages", "examples/audit/pages.json"]
EXAMPLE_ANSWERS = [
    answer("supported", "the Eastgate location is unavailable for two weeks in March", "Riverton Public Library"),
    answer("supported", "will close its Eastgate branch from Monday, March 9 through Friday, March 20", "the library"),
    answer("supported", "will close its Eastgate branch from Monday, March 9 through Friday, March 20"),
    answer("supported", "the existing boiler dates from 1978 and failed inspection in November"),
    answer("contradicted", "by five votes to one"),
    answer("not_found"),
]


@pytest.fixture
def example_model(monkeypatch):
    """Answers for the example report, matched to pages so the order of calls doesn't matter."""
    down = set()

    def reply(messages):
        user = messages[1].content
        claim = re.search(r"^Claim: (.*)$", user, re.M).group(1)
        title = re.search(r"^Page title: (.*)$", user, re.M).group(1)
        calls.append((claim[:20], title[:20]))
        if title in down:
            raise ConnectionError("network is down")
        order = {"Is the": 0, "Eastgate library to": 1, "Eastgate branch": 2}
        if claim.startswith("Only"):
            index = next(i for start, i in order.items() if title.startswith(start))
        else:
            index = next(i for start, i in {"The boiler": 3, "The committee": 4, "The branch": 5}.items()
                         if claim.startswith(start))
        return AIMessage(content=json.dumps(EXAMPLE_ANSWERS[index]))

    calls = []
    monkeypatch.setattr("agent.llm.chat_model", lambda name: RunnableLambda(reply))
    monkeypatch.setattr("langgraph.pregel._retry.time.sleep", lambda seconds: None)
    return calls, down


def assert_example_result(out):
    claims = json.loads(out.read_text())["claims"]
    assert [c["status"] for c in claims] == ["supported", "supported", "contradicted", "not_found"]
    assert claims[0]["groups"][0]["pages"] == [1, 2, 3]
    assert claims[0]["groups"][0]["original"] == 3


def test_example_audit_end_to_end(example_model, tmp_path):
    out = tmp_path / "audit.json"
    assert main([*EXAMPLE, "--json", "-o", str(out)]) == 0
    assert_example_result(out)


def test_interrupted_audit_resumes_with_only_the_unfinished_checks(example_model, tmp_path, capsys):
    calls, down = example_model
    out = tmp_path / "audit.json"
    down.add("Capital projects committee minutes")
    assert main([*EXAMPLE, "--json", "-o", str(out)]) == 1
    run_id = re.search(r"research-audit --resume (\w+)", capsys.readouterr().err).group(1)

    down.clear()
    finished = {c for c in calls if not c[1].startswith("Capital")}
    calls.clear()
    assert main(["--resume", run_id, "--json", "-o", str(out)]) == 0
    assert_example_result(out)
    assert calls and not finished & set(calls)

    # a finished run is cleared away
    assert main(["--resume", run_id]) == 1
    assert "no unfinished" in capsys.readouterr().err


def test_sources_only_needs_no_model(monkeypatch, capsys):
    monkeypatch.setattr("agent.llm.chat_model", lambda name: pytest.fail("a model was created"))
    before = Path("examples/audit/pages.json").read_text()
    assert main([*EXAMPLE, "--sources-only"]) == 0
    assert "4 readable pages, 3 after grouping" in capsys.readouterr().out
    assert Path("examples/audit/pages.json").read_text() == before


def test_nothing_readable_is_not_reported_as_nothing_shared(capsys):
    assert main(["examples/audit/report.md", "--sources-only"]) == 0
    out = capsys.readouterr().out
    assert "Nothing to compare" in out and "No shared passages" not in out


def test_missing_key_points_to_the_mode_that_needs_none(monkeypatch, capsys):
    monkeypatch.setattr("agent.llm.chat_model", lambda name: (_ for _ in ()).throw(ValueError("no API key")))
    assert main(EXAMPLE) == 1
    assert "--sources-only" in capsys.readouterr().err


def test_report_without_sources_is_an_error(tmp_path, capsys):
    report = tmp_path / "r.md"
    report.write_text("Nothing cited here.")
    assert main([str(report)]) == 1
    assert "No sources" in capsys.readouterr().err
