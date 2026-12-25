# Turn audit results into plain-language markdown

from collections import Counter

from .audit import ClaimCheck, describe_link
from .origins import PageLink, group_pages
from .report import ReportSource

STATUS_LABELS = {
    "supported": "Supported",
    "partial": "Partly supported",
    "contradicted": "Contradicted by the cited page",
    "disputed": "Cited pages disagree",
    "not_found": "Not found in the cited page",
    "unclear": "Could not be judged",
    "unreadable": "Cited page could not be read",
    "uncited": "No citation",
}
NEEDS_ATTENTION = ("contradicted", "disputed", "not_found", "partial", "uncited")


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _numbers(pages: list[int]) -> str:
    return ", ".join(f"[{n}]" for n in pages)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def describe_sources(check: ClaimCheck) -> str:
    # how many separate sources back a claim; never claims they are independent
    pages, groups = sum(len(g.pages) for g in check.groups), len(check.groups)
    if pages == 0:
        return "No page backs this."
    if pages == 1:
        return "1 page backs this."
    if groups < pages:
        return f"{pages} pages back this, but they trace back to {_count(groups, 'source')}."
    return f"{pages} pages back this. No shared source found between them."


def render_claim(index: int, check: ClaimCheck) -> str:
    lines = [f"### {index}. {STATUS_LABELS[check.status]}", "", f"> {check.claim}", "", describe_sources(check), ""]
    for verdict in check.verdicts:
        found = "" if verdict.cited else " (found by searching, not cited)"
        line = f"- [{verdict.page}]{found} {STATUS_LABELS[verdict.verdict].split(' by ')[0].lower()}"
        if verdict.quote:
            line += f': "{_cell(verdict.quote)}"'
        if verdict.note:
            line += f" ({verdict.note})"
        lines.append(line)

    for group in check.groups:
        if len(group.pages) < 2:
            continue
        lines += ["", f"{_numbers(group.pages)} count as one source:"]
        lines += [f"- {_cell(reason)}" for reason in group.reasons]
        if group.original is not None:
            lines.append(f"- Read [{group.original}] first. It looks like the original.")
        elif group.credited:
            lines.append(f'- The original, "{group.credited}", isn\'t one of these pages. Try to find it.')
    if check.hints:
        lines += ["", "Might also share a source, worth checking:"]
        lines += [f"- {_cell(hint)}" for hint in check.hints]
    return "\n".join(lines)


def render_page_links(sources: list[int], links: list[PageLink]) -> str:
    if len(sources) < 2:
        return f"Nothing to compare: {_count(len(sources), 'page')} could be read."
    strong = [link for link in links if link.is_strong]
    if not strong:
        return "No shared passages found. That doesn't prove the pages are independent."
    groups = group_pages(sources, strong)
    lines = [f"{_count(len(sources), 'readable page')}, {len(groups)} after grouping pages that share text."]
    lines += ["", *(f"- {_cell(describe_link(link))}" + (f" ({link.why_original})" if link.why_original else "") for link in strong)]
    return "\n".join(lines)


def render_audit(
    name: str,
    checks: list[ClaimCheck],
    sources: list[ReportSource],
    page_links: list[PageLink],
    failures: dict[int, str],
    statements: int,
    judged: bool = True,
) -> str:
    readable = [s.number for s in sources if s.number not in failures]
    lines = [f"# Source check: {name}", ""]
    lines.append(f"{_count(statements, 'cited statement')}, {_count(len(sources), 'source')}.")

    if judged:
        if len(checks) < statements:
            lines.append(f"Only the first {len(checks)} statements were checked.")
        tally = Counter(c.status for c in checks)
        lines += ["", *(f"- {STATUS_LABELS[k]}: {tally[k]}" for k in STATUS_LABELS if tally[k])]
        repeated = sum(1 for c in checks if len(c.groups) == 1 and len(c.groups[0].pages) > 1)
        if repeated:
            lines += ["", f"{_count(repeated, 'statement')} cited several pages that trace back to one source."]
    else:
        lines += ["", "Claims were not checked against the pages because no model was used."]

    lines += ["", "## Pages that repeat each other", "", render_page_links(readable, page_links)]

    if failures:
        titles = {s.number: s.title or s.url for s in sources}
        lines += ["", "## Pages that could not be read", ""]
        lines += [f"- [{n}] {titles.get(n, 'unknown source')}: {why}" for n, why in sorted(failures.items())]

    if judged:
        numbered = list(enumerate(checks, 1))
        first = [(i, c) for i, c in numbered if c.status in NEEDS_ATTENTION]
        rest = [(i, c) for i, c in numbered if c.status not in NEEDS_ATTENTION]
        for heading, group in (("Check these first", first), ("Everything else", rest)):
            if group:
                lines += ["", f"## {heading}"]
                for index, check in group:
                    lines += ["", render_claim(index, check)]

    meaning = '"Supported" means the cited page says it, not that it is true. ' if judged else ""
    caution = "Reworded copies can go unnoticed, so pages with no shared source found may still have one."
    lines += ["", "---", "", meaning + caution]
    return "\n".join(lines) + "\n"


def render_source_list(sources: list[ReportSource], kinds: list[str]) -> str:
    # `kinds` says who published each page, or is empty where that isn't known
    lines = [f"{s.number}. {_cell(s.title)} - {s.url}" + (f" ({k})" if k else "") for s, k in zip(sources, kinds)]
    return "\n".join(["## Sources", "", *lines])


def render_checklist(checks: list[ClaimCheck], corrections: list[dict], cited: int, checked: int) -> str:
    # added to the end of a generated report; `checks` describe its final text
    lines = ["## Verification Checklist"]
    if checked < cited:
        lines += ["", f"Checked {checked} of the report's {_count(cited, 'cited sentence')}. The rest were not checked."]
    if checks:
        lines += ["", "| Claim | Result | Sources | Quote |", "|---|---|---|---|"]
    for check in checks:
        quote = next((f'"{_cell(v.quote)}" [{v.page}]' for v in check.verdicts if v.quote and v.cited), "")
        lines.append(
            f"| {_cell(check.claim)} | {STATUS_LABELS[check.status]} | {describe_sources(check)} | {quote} |"
        )
    if corrections:
        lines += ["", "Reworded or removed after checking:", ""]
        lines += [f"- {_cell(c['claim'])} ({STATUS_LABELS[c['status']].lower()})" for c in corrections]
    return "\n".join(lines)
