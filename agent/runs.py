"""
Run a graph from the command line with live progress, saving every finished step

Steps are saved by LangGraph's SQLite checkpointer. A run that stops part way, or waits
for an answer, can be continued by its id. Finished runs are deleted from the file.
"""

import sys
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .settings import AuditSettings

RUNS_FILE = Path(".research/runs.sqlite")


class RunStopped(Exception):
    """The run didn't finish; the message says why and how to continue it."""


def run_saved(
    build: Callable,
    command: str,
    settings: AuditSettings,
    start: dict | None = None,
    resume: str | None = None,
    answer: Callable[[Any], Any] | None = None,
) -> dict:
    """
    Start a run from `start`, or continue the one called `resume` with its own settings

    `answer` is asked whenever the graph pauses. Returning None leaves the run paused.
    """
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(RUNS_FILE)) as saver:
        graph = build(saver)
        run_id = resume or uuid4().hex[:8]
        config = {"configurable": {"thread_id": run_id}, "metadata": {"command": command, **asdict(settings)}}
        how_to_continue = f"Finished steps are saved. To continue: {command} --resume {run_id}"

        if resume:
            saved = graph.get_state(config)
            if saved.created_at is None or saved.metadata.get("command") != command:
                raise RunStopped(f'There is no unfinished {command} run called "{resume}".')
            settings = type(settings)(
                **{f.name: saved.metadata[f.name] for f in fields(settings) if f.name in saved.metadata}
            )
            config["metadata"].update(asdict(settings))

        step = None if resume else start
        while True:
            try:
                for _, line in graph.stream(
                    step, config, context=settings, stream_mode="custom", subgraphs=True,
                ):
                    print(f"  {line}", file=sys.stderr, flush=True)
            except KeyboardInterrupt:
                raise RunStopped(f"Stopped. {how_to_continue}") from None
            except Exception as error:
                if graph.get_state(config).metadata.get("step", 0) < 1:
                    saver.delete_thread(run_id)  # the first step failed, so there's nothing to keep
                    raise RunStopped(str(error)) from error
                raise RunStopped(f"{error}\n{how_to_continue}") from error

            state = graph.get_state(config)
            if not state.interrupts:
                break
            reply = answer(state.interrupts[0].value) if answer else None
            if reply is None:
                raise RunStopped(f"Paused. {how_to_continue}")
            step = Command(resume=reply)

        saver.delete_thread(run_id)
        return state.values
