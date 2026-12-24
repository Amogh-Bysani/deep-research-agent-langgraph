"""
What to do when a step fails

- Temporary (rate limit, timeout, dropped connection): LangGraph retries the step.
- Rejected input (one page or question the service won't accept): skip that item.
- Anything else: stop. With a checkpointer the finished steps are kept, so the run can
  continue from there once the problem is fixed.
"""

from langgraph.types import RetryPolicy

# matched by name so no provider's package has to be imported here
TEMPORARY = {
    "ConnectionError", "TimeoutError", "Timeout", "TransportError",
    "APIConnectionError", "UsageLimitExceededError",
}


def _status(error: Exception) -> int | None:
    # HTTP status, wherever the client library keeps it
    status = getattr(error, "status_code", None)
    return status or getattr(getattr(error, "response", None), "status_code", None)


def _names(error: Exception) -> set[str]:
    return {c.__name__ for c in type(error).__mro__}


def is_temporary(error: Exception) -> bool:
    if getattr(error, "code", None) == "insufficient_quota":
        return False  # OpenAI reports an empty balance as a rate limit; waiting won't help
    if status := _status(error):
        return status in (408, 409, 429) or status >= 500
    return bool(_names(error) & TEMPORARY)


def is_rejected(error: Exception) -> bool:
    return _status(error) in (400, 413, 422) or "BadRequestError" in _names(error)


RETRY = RetryPolicy(max_attempts=3, retry_on=is_temporary)
