# deep-research-agent-langgraph
A deep research agent built on LangGraph. It searches in parallel, goes back for what it missed, and checks its own citations before finishing. The citation check is a separate graph you can add to your own LangGraph app or run on any markdown report.
---

## Features

- **Parallel steps**: every search, page and claim check is its own LangGraph task
- **Source picking**: looks for original sources, rates every page it finds, and labels each source in the report (official, research, news, company page and so on)
- **Search loop**: reviews its notes, then searches again for gaps
- **Correction loop** (`--cove`): fixes claims their sources don't support, then checks the new wording
- **Citation check as a subgraph**: `builder.add_node("check_citations", audit_graph)`
- **Resume**: a run that crashes or is stopped continues from the last finished step
- **Plan review**: pause to edit the planned searches before they run
- **Live progress** in the CLI and Streamlit app, streamed from the graph
- **LangGraph Studio** support, with every setting as a form
- **Multiple report styles** (`default`, `executive`, `academic`, `bullet`)
- **Stub search provider** for testing without a search key

---

## How it works

```mermaid
graph TD
    start([query]) --> plan[plan_research] --> review["review_plan<br/>(can pause for you)"]
    review --> search["search_web<br/>one per question"]
    search --> rate[rate_pages] --> choose[choose_sources] --> read["read_source<br/>one per page"] --> gaps{find_gaps}
    gaps -->|gaps left| search
    gaps -->|enough| draft[draft_report]
    draft -->|without --cove| finish[finish_report]
    draft -->|with --cove| pick[pick_claims]
    pick --> evidence["search_evidence<br/>one per claim"] --> gather[gather_pages] --> compare
    subgraph check_citations [check_citations subgraph]
        compare[compare_pages] --> judge["judge_claim<br/>one per claim and page"] --> combine[combine_results]
    end
    combine --> record{record_checks}
    record -->|problems| revise[revise_report] --> pick
    record -->|all fine, or limit reached| finish
```

| LangGraph feature | What it does here |
|---|---|
| `Send` | Runs searches, page reads and claim checks at the same time |
| Conditional edges | Loop back to search for gaps, and to re-check after a correction |
| Subgraph | The citation check, shared by the agent, the `research-audit` command and your own graphs |
| Checkpointer | Saves each finished step, so `--resume` only repeats what didn't finish |
| `interrupt` | Pauses for plan review |
| `RetryPolicy` | Retries rate limits, timeouts and server errors, only for the step that failed |
| Runtime context | Holds the settings, so one compiled graph serves every run |
| Custom streaming | Progress lines, including those from inside the subgraph |

---
## Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/deep-research-agent-langgraph.git
cd deep-research-agent-langgraph
```

### 2. Create a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -e .          # command line
pip install -e ".[ui]"    # with the Streamlit app
pip install -e ".[studio]"  # with LangGraph Studio (Python 3.11 or newer)
```

## Environment Variables

Create a `.env` file in the project root by copying the example:
```bash
cp .env.example .env
```

Fill in the required keys:
```env
OPENAI_API_KEY=your_openai_key
TAVILY_API_KEY=your_tavily_key        # optional if using stub mode
LANGCHAIN_API_KEY=your_langsmith_key  # optional
LANGCHAIN_TRACING_V2=true             # optional
LANGCHAIN_PROJECT=deep-research-agent # optional
```

**Notes:**
- Tavily is optional if you use `--search-provider stub`
- LangSmith is optional but recommended for debugging and graph inspection

## CLI Usage

Run a research query directly from the command line:
```bash
research "What are the latest developments in quantum computing?"
```

### Common options
```bash
research "Your query here" \
  --search-provider tavily \
  --max-searches 6 \
  --max-sources 8 \
  --style executive \
  --cove
```

### Available flags

| Flag | Description |
|------|-------------|
| `--search-provider {tavily, stub}` | Search backend to use |
| `--max-searches N` | Searches in the first round, up to half of them for original sources (default 6) |
| `--max-rounds N` | Search rounds; later ones follow up on gaps with up to 3 questions each (default 2, use 1 to turn off) |
| `--max-sources N` | Maximum sources to include |
| `--style {default, executive, academic, bullet}` | Report format style |
| `--model NAME` | Model that plans and writes (default `gpt-4o`) |
| `--verify-model NAME` | Model that rates pages and checks claims (default `gpt-5.4-mini`) |
| `--review-plan` | Edit the planned searches before they run |
| `--cove` | Check key claims against the pages they cite, and correct the report |
| `--max-revisions N` | With `--cove`, how many times the report can be corrected (default 1) |
| `--resume ID` | Continue a run that stopped or was paused |
| `--output report.md` | Save report to file |
| `--interactive` | Prompt for input |

### Stopping and resuming

Finished steps are saved in `.research/runs.sqlite` in the current folder. If a run stops, the command prints how to continue it:

```
Error: Connection error.
Finished steps are saved. To continue: research --resume 564466b7
```

The run keeps its original settings and is deleted from the file once it finishes.

## Use the citation check in your own graph

`audit_graph` is a compiled LangGraph graph. Add it as a node to any graph whose state has a `report` key holding markdown with citations:

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from agent import audit_graph

class State(TypedDict):
    report: str
    checks: list[dict]  # filled in by audit_graph

def needs_work(state: State) -> str:
    return "write" if any(c["status"] == "contradicted" for c in state["checks"]) else END

builder = StateGraph(State)
builder.add_node("write", write_report)  # your node
builder.add_node("check_citations", audit_graph)
builder.add_edge(START, "write")
builder.add_edge("write", "check_citations")
builder.add_conditional_edges("check_citations", needs_work)
```

Each item in `checks` has the claim, a `status` and one verdict per cited page with its quote. Statuses are `supported`, `partial`, `contradicted`, `disputed`, `not_found`, `unclear`, `unreadable` and `uncited`.

The check downloads the cited pages itself. If you already have them, pass `pages` as a list of `{number, url, title, text}`. To change the model, invoke your graph with `context=AuditSettings(verify_model="...")`.

## Check an existing report

`research-audit` runs the same graph on a markdown file from any tool. It opens every page the report cites and answers two questions:

1. **Does the cited page say this?** Each result comes with a quote that is confirmed to be on the page. If the model gives a quote that isn't there, the claim is marked "could not be judged".
2. **How many separate sources is that?** Pages that copy, quote or credit the same original are grouped, so three reprints of one press release don't look like three confirmations.

```bash
research-audit report.md                  # full audit, needs OPENAI_API_KEY
research-audit report.md --sources-only   # only find repeated sources, no key needed
```

Try it offline on the example, which uses made-up pages:

```bash
research-audit examples/audit/report.md --pages examples/audit/pages.json --sources-only
```

```
4 readable pages, 3 after grouping pages that share text.

- [2] repeats [3] word for word: "The Riverton Public Library will close its Eastgate branch from
  Monday, March 9 through Friday, March 20 to replace the building's boiler" ([2] puts the passage
  in quotation marks)
```

| Flag | Description |
|------|-------------|
| `--sources-only` | Skip claim checks; no model or API key |
| `--pages FILE` | Save fetched pages to a JSON file and reuse them, so an audit can be repeated |
| `--max-claims N` | Most statements to check (default 40) |
| `--verify-model NAME` | Model that reads each page (default `gpt-5.4-mini`) |
| `--resume ID` | Continue an audit that stopped part way |
| `--json` | Output JSON |
| `--output FILE` | Write the result to a file |

A full audit makes one model call for each statement and page it cites.

**What it can't tell you**

- "Supported" means the page says it, not that it is true.
- Text matching misses reworded copies. The full audit also groups pages that credit the same party, but a reworded copy that credits no one goes unnoticed. That's why it says "no shared source found" and never "independent".
- PDFs, and pages that need a login or JavaScript, are listed as unreadable.
- Languages written without spaces between words, such as Chinese and Japanese, aren't supported.

[evals/README.md](evals/README.md) has accuracy numbers for the text matching and the claim checks. The claim numbers come from a small set of labels that still needs checking by a person.

## Streamlit UI

To run the minimal web UI:
```bash
python -m streamlit run app.py
```

The UI allows you to:
- Enter research queries
- Configure search limits and report style
- Enable/disable CoVe verification
- Edit the plan before searching
- Watch each step as it runs, and continue after an error
- View and download generated reports
- Inspect sources and metadata

## LangGraph Studio

```bash
langgraph dev
```

This needs the `studio` install and a `.env` file. Studio shows both graphs, `research` and `citation_check`, with the settings as a form. You can step through a run, inspect the state after each node and edit it.

## Stub Search Mode (Testing)

For development and testing without API calls:
```bash
research "Test query" --search-provider stub
```

This uses static fake search results so you can iterate on prompts, structure, and formatting without external dependencies.

## LangSmith Tracing (Optional)

If LangSmith is enabled, you can:
- Inspect the LangGraph execution
- See node-by-node state transitions
- Debug prompt failures and parsing issues
- Track token usage

This is especially helpful when tuning prompts or debugging extraction errors.

## Project Structure
```
agent/
├── graph.py       # Research graph
├── audit_graph.py # Citation check graph, used on its own and as a subgraph
├── state.py       # Typed state for both graphs
├── settings.py    # Run settings (LangGraph context)
├── errors.py      # What to retry, skip or stop on
├── runs.py        # Saved runs, live progress and resume for the commands
├── prompts.py     # All prompt templates
├── search.py      # Search provider abstraction
├── extract.py     # Source selection & formatting
├── cli.py         # `research` command
├── report.py      # Reads statements and sources out of a markdown report
├── fetch.py       # Downloads cited pages safely
├── origins.py     # Finds pages that repeat each other (no model)
├── audit.py       # Judges a claim against a page and groups its sources
├── render.py      # Writes audit results in plain language
├── llm.py         # Model setup & JSON parsing
└── audit_cli.py   # `research-audit` command

app.py             # Streamlit UI
langgraph.json     # LangGraph Studio config
tests/             # Test suite (offline, no API key)
evals/             # Accuracy measurements
examples/          # Sample outputs
```

## Limitations

- Source ratings are a model's judgment, made from each page's address, title and first few lines. It sometimes calls a trade blog "news"
- When only company or personal pages turn up, the report uses fewer sources, and the labels show it
- The model decides which source each sentence cites. The source list itself is written by code
- `--cove` checks up to 5 claims per round, not every sentence. The checklist says how many were checked
- Claim checking has only been scored on a small set of labels, and no person has reviewed them

These are discussed in more detail in [DESIGN.md](DESIGN.md).
