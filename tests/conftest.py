"""
Scripted stand-ins for the models, so tests need no API key, network or spend

They check that the pipeline handles replies correctly, not that a real model writes
good ones.
"""

import json
import re

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent import prompts

DRAFT = """# Stub report

**TL;DR**: A short summary.

**Key Findings**:
- The first page describes the topic in general terms [1].
- The second page adds more information about it [2], [3].

**Sources**:
1. [Stub Result 1](https://example.com/result-1)
2. [Stub Result 2](https://example.com/result-2)
3. [Stub Result 3](https://example.com/result-3)
"""


def fake_reply(messages) -> AIMessage:
    system, user = messages[0].content, messages[1].content
    if system == prompts.PLANNER_SYSTEM:
        reply = json.dumps({"subquestions": ["What is it?", "Why does it matter?"], "outline": ["Basics"]})
    elif system == prompts.EXTRACTOR_SYSTEM:
        reply = json.dumps({"bullets": ["A fact"], "quote": None, "relevance": "On topic", "caveats": ["Stub data"]})
    elif system == prompts.PAGE_RATER_SYSTEM:
        numbers = re.findall(r"^(\d+)\. ", user, re.M)
        reply = json.dumps({n: [2, "news"] for n in numbers})
    elif system == prompts.GAP_FINDER_SYSTEM:
        reply = json.dumps({"questions": []})
    elif system == prompts.COVE_COMPILER_SYSTEM:
        # fenced on purpose: real models do this even when told not to
        claims = [{"claim": "The first page describes the topic in general terms", "verification_query": "topic"}]
        reply = "```json\n" + json.dumps({"claims": claims, "verification_focus": "facts"}) + "\n```"
    elif system == prompts.CLAIM_JUDGE_SYSTEM:
        page = re.search(r"<page>\n(.*?)\n</page>", user, re.DOTALL).group(1)
        reply = json.dumps({"verdict": "supported", "quote": page.split(".")[0], "credited_to": None})
    else:  # writer and reviser
        reply = DRAFT
    return AIMessage(content=reply)


@pytest.fixture
def fake_llm():
    return RunnableLambda(fake_reply)


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch, fake_llm):
    monkeypatch.setattr("agent.llm.chat_model", lambda name: fake_llm)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("tests don't use the network")

    monkeypatch.setattr("agent.fetch.new_client", lambda: httpx.Client(transport=httpx.MockTransport(refuse)))
    monkeypatch.setattr(
        "agent.fetch.socket.getaddrinfo",
        lambda host, port, **_: [(2, 1, 6, "", ("10.0.0.5" if host.startswith("intranet") else "93.184.216.34", port))],
    )
