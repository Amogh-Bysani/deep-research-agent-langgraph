# deep-research-agent-langgraph
A LangGraph-based deep research agent that writes source-grounded reports, and an auditor that checks any report's citations and counts how many separate sources are really behind them.
---

## Features

- **Web-grounded research** using search APIs (Tavily or stub mode)
- **Explicit LangGraph pipeline** for planning, searching, extraction, writing, and verification
- **Citation audit** for any markdown report, from this agent or another tool
- **Repeated-source detection**: five links to one press release count as one source
- **Optional CoVe (Chain-of-Verification)** layer that checks key claims against the pages they cite
- **Multiple report styles** (`default`, `executive`, `academic`, `bullet`)
- **CLI interface** for fast iteration
- **Minimal Streamlit UI** for interactive usage
- **LangSmith tracing support** for debugging and inspection
- **Stub search provider** for testing without API calls

---

## High-Level Flow
plan → search → extract → draft → (optional) verify → revise

Each step reads from and writes to an explicit shared state, making the pipeline easy to debug, modify, and extend.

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
| `--max-searches N` | Maximum number of search queries |
| `--max-sources N` | Maximum sources to include |
| `--style {default, executive, academic, bullet}` | Report format style |
| `--model NAME` | Model that plans and writes (default `gpt-4o`) |
| `--verify-model NAME` | Model that checks claims (default `gpt-4o-mini`) |
| `--cove` | Check key claims against the pages they cite |
| `--output report.md` | Save report to file |
| `--interactive` | Prompt for input |

## Audit an existing report

`research-audit` reads a markdown report, opens every page it cites, and answers two questions:

1. **Does the cited page say this?** Each result comes with a quote that is confirmed to be on the page. If the model gives a quote that isn't there, the claim is marked "could not be judged".
2. **How many separate sources is that?** Pages that copy, quote or credit the same original are grouped, and the likely original is named when there is a sign of it (quotation marks, a link, an earlier date).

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
| `--verify-model NAME` | Model that reads each page (default `gpt-4o-mini`) |
| `--json` | Output JSON |
| `--output FILE` | Write the result to a file |

A full audit makes one model call for each statement and page it cites.

**What it can't tell you**

- "Supported" means the page says it, not that it is true.
- Text matching misses reworded copies. The full audit also groups pages that credit the same party, but a reworded copy that credits no one goes unnoticed. That's why it says "no shared source found" and never "independent".
- PDFs, and pages that need a login or JavaScript, are listed as unreadable.
- Languages written without spaces between words, such as Chinese and Japanese, aren't supported.

Accuracy of the text matching is measured in [evals/README.md](evals/README.md). The claim checks have been tested only with scripted model replies so far.

## Streamlit UI

To run the minimal web UI:
```bash
python -m streamlit run app.py
```

The UI allows you to:
- Enter research queries
- Configure search limits and report style
- Enable/disable CoVe verification
- View and download generated reports
- Inspect sources and metadata

> **Note:** The progress bar is intentionally simulated to avoid blocking UI responsiveness.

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
├── graph.py       # LangGraph definition
├── state.py       # Typed state definition
├── prompts.py     # All prompt templates
├── search.py      # Search provider abstraction
├── extract.py     # Source selection & formatting
├── cli.py         # `research` command
├── report.py      # Reads statements and sources out of a markdown report
├── fetch.py       # Downloads cited pages safely
├── origins.py     # Finds pages that repeat each other (no model)
├── audit.py       # Checks claims against pages and groups their sources
├── render.py      # Writes audit results in plain language
├── llm.py         # Model setup & JSON parsing
└── audit_cli.py   # `research-audit` command

app.py             # Streamlit UI
tests/             # Test suite (offline, no API key)
evals/             # Accuracy measurements
examples/          # Sample outputs
```

## Limitations

- No explicit source authority scoring yet
- Citations are writer-managed (not programmatic)
- No automatic multi-hop follow-up searches
- Claim checking hasn't been scored against human judgments yet

These are discussed in more detail in [DESIGN.md](DESIGN.md).
