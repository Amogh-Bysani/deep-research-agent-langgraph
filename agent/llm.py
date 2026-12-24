# Model setup and JSON parsing shared by every node

import json
from typing import Any

from langchain_core.runnables import Runnable


def make_llm(model: str) -> Runnable:
    # imported here so source checks that need no model also need no API key
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model)


def response_text(response: Any) -> str:
    content = response.content if hasattr(response, "content") else response
    return content if isinstance(content, str) else str(content)


def strip_fences(text: str) -> str:
    # models often wrap JSON in a markdown code block even when told not to
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def parse_json(text: str) -> dict | None:
    # a JSON object from a model reply, or None if there isn't one
    try:
        parsed = json.loads(strip_fences(text))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
