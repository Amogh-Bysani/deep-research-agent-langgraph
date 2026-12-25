# Design Document: Deep Research Agent

## What I Built

I built a LangGraph pipeline that routes through planning, searching, extracting, and then draft/verify/revision. Over the course of development, I started with a CLI interface and then developed a minimal Streamlit UI for convenience during testing and demo purposes.

The primary goal of this tool is to produce web-grounded research reports with citations that actually show what sources they're from - not just "[1]" pointing to nothing, but real URLs with titles that you can verify.

I also found it interesting to implement a CoVe (Chain-of-Verification) layer for claim checking that you can optionally enable, as well as multiple report styles (default, executive, academic, bullet) that adjust the output format without changing the underlying pipeline.

**Interfaces exposed:**
- CLI (`research "query"`) for power users and scripting
- Streamlit app (`streamlit run app.py`) for interactive demo

## Architecture Decisions

### Why LangGraph?

LangGraph lets me inspect each node individually, see and follow token costs (which is valuable so I'm not stressing about how much my prompts cost), and state flows explicitly between nodes with no hidden side effects.

The first version was a straight line of nodes with `for` loops inside them, which didn't use much of what LangGraph is good at. Now the graph itself does the work:

- **Fan-out with `Send`.** Each search, page and claim check is a separate task. They run at the same time, and LangGraph joins their results in the order they were started, so citation numbers stay the same from run to run.
- **Loops.** `find_gaps` can send the graph back to search, and `record_checks` can send it back to revise. Both have limits (`max_rounds`, `max_revisions`).
- **Saved steps.** When one task fails, the others in that step are already saved. Resuming runs only the one that failed. This is why a failed call stops the run instead of being papered over: nothing is lost, and the report doesn't quietly end up with less behind it.
- **A subgraph for the citation check.** It's useful outside this agent, so it has its own state, input and output.
- **One compiled graph.** Settings are runtime context, so turning CoVe on or off changes the path taken, not the graph.

LangSmith integration was also a big factor. Being able to see the full trace of what happened at each step made debugging way easier than print statements everywhere.

### Node Structure
```
START
  -> plan_research -> review_plan (pauses if asked to)
  -> search_web (one per question) -> rate_pages -> choose_sources
  -> read_source (one per page) -> find_gaps
        -> (gaps left) -> back to search_web
  -> draft_report
        -> (if CoVe enabled) -> pick_claims -> search_evidence (one per claim) -> gather_pages
           -> check_citations (subgraph) -> record_checks
                 -> (problems) -> revise_report -> back to pick_claims
  -> finish_report
  -> END

check_citations:
  read_report -> fetch_page (one per page not already read) -> compare_pages
  -> judge_claim (one per claim and page) -> combine_results
```

The README has a diagram. `research_graph.get_graph(xray=True).draw_mermaid()` prints one from the code.

### LangSmith Studio Traces

<img width="1728" height="957" alt="Screenshot 2026-01-23 at 5 37 06 PM" src="https://github.com/user-attachments/assets/c8b6f8bf-474e-45ca-add1-06acc3583782" />


**Why this flow:**
- Planner decomposes query into subquestions → better search coverage
- Extraction enforces grounding → writer only sees structured notes, not raw HTML
- Writer is constrained to notes/sources → reduces hallucination
- CoVe adds second-pass accuracy check → surfaces weak claims
- Gap check happens on the notes, before writing → a missing angle is cheaper to fix there than in a draft
- Sources are picked one per question first → before, the first two questions could use up every slot
- A few source slots are held back in round one → follow-up searches have somewhere to put what they find

### Re-checking After a Revision

The checklist used to describe the draft, so after a revision it could list a claim that was no longer in the report, or miss the sentence that replaced it. Now the graph checks again after revising. Results for sentences that didn't change are kept, only new or reworded sentences are judged (closest to the corrected ones first, five at most), and the checklist lists what was reworded or removed.

### Checking Claims and Counting Sources

The first version of `verify_claims` searched the web for each claim and marked it "confirmed" if any of its first five words, including "the" and "of", showed up in two results. Evidence that debunked a claim confirmed it. It also never looked at the pages the report cited.

Now there are two separate checks:

- **Support** needs a model. It reads the cited page and returns a verdict and a quote. Code then looks for that quote on the page and throws the verdict out if it isn't there.
- **Shared sources** mostly don't. Text matching finds copies and quoted passages, and each match can be shown to the reader. The model only adds who a page credits, and that name must also be on the page.

Choices worth knowing about:

- **The model quotes and compares before it gives a verdict.** Asked for the verdict first, it picked one and then looked for a quote to match. Changing the order, and moving to a newer small model, took it from 73% to 92% on my test claims (see [evals](evals/README.md)).
- **Code writes the source list.** In live runs the writer sometimes dropped the links, and once it renamed an outage tracker's page "CrowdStrike, July 2024 Outage Report".
- **Grouping is per claim.** An article can quote a notice for one fact and do its own reporting for another, so a shared passage only merges two pages when the claim rests on that passage.
- **Weak signs never merge pages.** A link, or matching figures, is shown as something to check.
- **It never says "independent".** Finding nothing shared doesn't prove it, and people tend to trust a label like that.
- **Original sources get their own searches.** Ordinary questions mostly brought back blogs, so the planner also writes up to half the searches for the site that first published the facts (`site:ntsb.gov` for an air accident).
- **Fit and publisher are rated separately.** With one score, an official page about something else got in because it was official. Pages that don't fit are dropped, and company or personal pages only fill in when there aren't enough other sites.
- **One site gets two pages until every other page has had a turn.** A paper's landing page and its PDF count as one source.
- **Repeats are found before writing.** The writer is told which sources repeat each other, and reprints don't take up source slots.

Other tools already check whether a cited page supports a claim (citeguard 0.1.3 and citefact 0.3.0, for example). Neither groups citations by shared source. Two 2026 papers describe why it matters: [Evidence Laundering](https://aclanthology.org/2026.emnlp-main.509/) and [Copies Are Not Confirmations](https://arxiv.org/abs/2611.09203).

### State Design

| Field | Generated By | Consumed By |
|-------|--------------|-------------|
| `query` | User input | Planner, Reader, Gap check, Writer |
| `plan` | Planner, or you at plan review | Search |
| `outline` | Planner | Writer (optional structure hint) |
| `search_results` | Search (joined) | Source choice, Gap check |
| `page_ratings` | `rate_pages` | Source choice |
| `sources` | Source choice | Reader, Writer, displayed in output |
| `notes` | Reader (joined) | Gap check, Writer |
| `open_questions` | Gap check | Search |
| `repeated_sources` | Writer | Shown in state for debugging |
| `report`, `report_draft` | Writer, Reviser | Claim picker; the draft is the version before the last revision |
| `claims`, `pages` | Claim picker, `gather_pages` | Citation check |
| `checks` | Citation check | `record_checks` |
| `verification_results` | `record_checks` | Reviser, checklist |
| `corrections` | Claim picker, after a revision | Checklist |
| `status` | Each stage | Progress tracking, debugging |

Fields marked "joined" are filled by tasks running at the same time and use a list reducer. State is plain dicts and lists so any checkpointer can save it. Settings aren't in the state; they're LangGraph context (`agent/settings.py`).

## What I Tried, What Broke, What I Changed

Over the course of the project, I started with the base implementation so I used a stub search provider with fake static data so I didn't have to deal with that when trying to figure out the folow, started with an src/agent layout and experienced some import issues
I changed it to flat agent/ at repo route, and then I also had to handle issues with JSON data from LLMs, and implemented stripping logic for markdown fences in multiple nodes as well as more explicit instruction.
Sometimes Tavily just refused to return anything, and I had to implementa  fallback in search/extraction as that would cause a crash. Eventually I realized I also had to ensure source quality / variability as early runs pulled too many single domains and I added min unique domains for this reason.

## What Worked Well

The report structure is very consistent across runs, and specific prompting leads to specific output.
Stub search mode lets me run tests fast without wasting search credits.
Report styles show configurability with minimal backend changes via prompt modification
CoVe verification protects against hallucination / minimally evaluated topics by demonstrating understanding of conflicting research.
LangSmith tracing made debugging failures easier / tracking what was happening

## Known Shortcomings & Future Direction

Source ratings come from a small model that sees only the address, title and first few lines, so they can be wrong, and there's no outside measure of a site's authority behind them
The writer still decides which source each sentence cites, though the source list itself is now programmatic
Report quality evaluations are mostly structural, eventually I'd want to build some analytical parameters to judge output on metrics
The gap check trusts the model to say when notes are enough. I haven't measured how often the second round improves a report
Reworded copies that credit no one aren't detected, and the labels used to score claim checks haven't been reviewed by a person
Extraction occasionally fails JSON parsing and falls to raw text. Made tighter, more strict prompts to fix that, and haven't experienced it, but possibly something to consider tightening.

## References

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Chain-of-Verification (CoVe) Paper](https://arxiv.org/abs/2309.11495)
- [Tavily API](https://tavily.com/)
