"""
Streamlit app - can a run finish, pause for the plan, and pick up after an error?
"""

import pytest
from langchain_core.runnables import RunnableLambda

from agent import prompts
from agent.search import StubSearch
from tests.conftest import fake_reply

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture
def app():
    app = AppTest.from_file("../app.py", default_timeout=20).run()
    next(s for s in app.selectbox if s.label == "Search Provider").select("stub")
    app.text_area[0].input("ferry").run()
    return app


def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def shown(app):
    return " ".join(m.value for m in app.markdown)


def test_run_shows_the_report_and_counts(app):
    app.checkbox[0].check()
    press(app, "Run Research")
    assert "Stub report" in shown(app)
    assert {m.label: m.value for m in app.metric} == {
        "Searches Run": "3", "Sources Used": "3", "Claims Supported": "1/1",
    }


def test_sources_show_who_published_them(app, monkeypatch):
    monkeypatch.setattr("agent.graph.get_search_provider", lambda name: StubSearch())
    next(s for s in app.selectbox if s.label == "Search Provider").select("tavily").run()
    press(app, "Run Research")
    assert any(c.value.endswith(" · news") for c in app.caption)


def test_plan_can_be_edited_first(app):
    next(c for c in app.checkbox if c.label == "Review Plan First").check()
    press(app, "Run Research")
    assert "Stub report" not in shown(app)
    app.text_area[1].input("Only this?").run()
    press(app, "Start Searching")
    assert "Stub report" in shown(app)
    assert app.metric[0].value == "1"


def test_run_continues_after_an_error(app, monkeypatch):
    broken = [True]

    def reply(messages):
        if messages[0].content == prompts.EXTRACTOR_SYSTEM and broken[0]:
            raise ValueError("wrong key")
        planned.append(messages[0].content == prompts.PLANNER_SYSTEM)
        return fake_reply(messages)

    planned = []
    monkeypatch.setattr("agent.llm.chat_model", lambda name: RunnableLambda(reply))
    press(app, "Run Research")
    assert "wrong key" in app.error[0].value

    broken[0] = False
    press(app, "Continue From Last Step")
    assert not app.error
    assert "Stub report" in shown(app)
    assert planned.count(True) == 1  # the plan wasn't made again
