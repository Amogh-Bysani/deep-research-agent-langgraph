"""
Check a report's claims against the pages it cites

For each claim: does the cited page say it, and how many separate sources is that
really? Every verdict carries a quote that is confirmed to be on the page.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from math import log
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from .llm import parse_json, response_text
from .origins import WEAK_KINDS, Page, PageLink, find_page_links, group_pages
from .prompts import CLAIM_JUDGE_SYSTEM, CLAIM_JUDGE_USER
from .report import Statement
from .search import extract_domain

Verdict = Literal["supported", "partial", "contradicted", "not_found", "unclear", "unreadable"]
MODEL_VERDICTS = {"supported", "partial", "contradicted", "not_found"}

EXCERPT_WORDS = 900  # how much of a page the model reads per claim
CHUNK_WORDS = 120
MAX_CONCURRENCY = 8

TOKEN = re.compile(r"\w+")
STOPWORDS = set(
    "a an and are as at be been but by can for from had has have he her his in into is it its may more "
    "most not of on or our said says she so such than that the their them then there these they this to "
    "was we were what when which while who will with would you your".split()
)
# credits too vague to tell whether two pages mean the same party
VAGUE_CREDITS = set(
    "analyst analysts agency agencies article articles author authors authority authorities company "
    "companies data department expert experts government group insider insiders media ministry news "
    "official officials paper people person police post president professor publication report reporter "
    "reporters reports research researcher researchers scientist scientists source sources spokesman "
    "spokesperson spokeswoman staff statement studies study survey team university website witness "
    "witnesses anonymous familiar matter press release local state federal company's new recent".split()
)


@dataclass
class PageVerdict:
    # what one page says about one claim
    page: int
    verdict: Verdict
    quote: str = ""
    credits: str = ""  # who the page itself says this came from
    note: str = ""
    cited: bool = True


@dataclass
class SourceGroup:
    # pages that trace back to one source for this claim
    pages: list[int]
    original: int | None = None
    credited: str = ""  # an original that is named but isn't one of these pages
    reasons: list[str] = field(default_factory=list)


@dataclass
class ClaimCheck:
    claim: str
    status: str
    verdicts: list[PageVerdict]
    groups: list[SourceGroup]  # only the pages that support the claim
    hints: list[str] = field(default_factory=list)  # weak signs of sharing, for a person to check


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text)]


def pick_excerpts(text: str, claim: str, max_words: int = EXCERPT_WORDS) -> tuple[str, bool]:
    # the parts of a long page most likely to bear on the claim; True if anything was left out
    words = list(re.finditer(r"\S+", text))
    if len(words) <= max_words:
        return text, False

    chunks = [
        text[words[i].start():words[min(i + CHUNK_WORDS, len(words)) - 1].end()]
        for i in range(0, len(words), CHUNK_WORDS)
    ]
    chunk_tokens = [set(_tokens(c)) for c in chunks]
    seen_in = Counter(t for tokens in chunk_tokens for t in tokens)
    wanted = set(_tokens(claim)) - STOPWORDS
    scores = [
        sum(log(1 + len(chunks) / seen_in[t]) for t in wanted & tokens) for tokens in chunk_tokens
    ]
    best = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:max_words // CHUNK_WORDS]

    parts, last = [], None
    for i in sorted(best):
        # neighbouring chunks stay joined so a quote can run across them
        parts.append(chunks[i] if last is None else (" " if i == last + 1 else "\n[...]\n") + chunks[i])
        last = i
    return "".join(parts), True


def find_quote(text: str, quote: str) -> tuple[int, int] | None:
    # where a quote sits in a page, ignoring case, spacing and punctuation
    words = [(m.group().lower(), m.start(), m.end()) for m in TOKEN.finditer(text)]
    tokens = [w[0] for w in words]
    start = end = None
    position = 0
    for part in re.split(r"\.{3}|…|\[|\]", quote):
        wanted = _tokens(part)
        if not wanted:
            continue
        for i in range(position, len(tokens) - len(wanted) + 1):
            if tokens[i:i + len(wanted)] == wanted:
                start = words[i][1] if start is None else start
                position = i + len(wanted)
                end = words[position - 1][2]
                break
        else:
            return None
    return None if start is None else (start, end)


def _read_verdict(reply: Any, page: Page, cited: bool, shortened: bool) -> PageVerdict:
    # turn a model reply into a verdict, trusting nothing it can't show on the page
    def unclear(note: str) -> PageVerdict:
        return PageVerdict(page.number, "unclear", note=note, cited=cited)

    if isinstance(reply, Exception):
        return unclear(f"the model call failed ({type(reply).__name__})")
    parsed = parse_json(response_text(reply))
    if not parsed or parsed.get("verdict") not in MODEL_VERDICTS:
        return unclear("the model's answer could not be read")

    verdict = parsed["verdict"]
    if verdict == "not_found":
        note = "only the most relevant parts of this long page were read" if shortened else ""
        return PageVerdict(page.number, "not_found", note=note, cited=cited)

    span = find_quote(page.text, str(parsed.get("quote") or ""))
    if span is None:
        return unclear("the model gave a quote that isn't on the page")

    credits = str(parsed.get("credited_to") or "").strip()
    if credits and find_quote(page.text, credits) is None:
        credits = ""
    return PageVerdict(page.number, verdict, page.text[span[0]:span[1]], credits, cited=cited)


def judge_claims(
    claims: list[tuple[Statement, list[Page], list[Page]]], llm: Runnable,
) -> list[list[PageVerdict]]:
    # ask the model about every (claim, page) pair; each claim has its cited and extra pages
    jobs, prompts = [], []
    for index, (statement, cited, extra) in enumerate(claims):
        for page in cited + extra:
            excerpt, shortened = pick_excerpts(page.text, statement.text)
            jobs.append((index, page, any(page is c for c in cited), shortened))
            prompts.append([
                SystemMessage(content=CLAIM_JUDGE_SYSTEM),
                HumanMessage(content=CLAIM_JUDGE_USER.format(
                    context=statement.context or "(none)",
                    claim=statement.text,
                    title=page.title,
                    content=excerpt,
                )),
            ])

    replies = llm.batch(
        prompts, config={"max_concurrency": MAX_CONCURRENCY}, return_exceptions=True,
    ) if prompts else []
    if replies and all(isinstance(r, Exception) for r in replies):
        raise replies[0]  # a bad key or outage, not a finding about the report

    results: list[list[PageVerdict]] = [[] for _ in claims]
    for (index, page, cited, shortened), reply in zip(jobs, replies):
        results[index].append(_read_verdict(reply, page, cited, shortened))
    return results


def _credit_key(credit: str) -> frozenset[str]:
    # the distinctive words of a credit; empty if it's too vague to match on
    words = frozenset(_tokens(credit)) - STOPWORDS
    return words if words - VAGUE_CREDITS else frozenset()


def _is_credited_page(credit: str, page: Page) -> bool:
    # is this page published by the party being credited? A title that merely mentions
    # them ("Regulators sue Acme Corp") doesn't count, so look for a name-like part of it
    key = _credit_key(credit)
    if not key:
        return False
    if "".join(t for t in _tokens(credit) if t not in STOPWORDS) in extract_domain(page.url).split("."):
        return True
    parts = (set(_tokens(part)) - STOPWORDS for part in re.split(r"\s[-–—|]\s|[|:]", page.title))
    return any(key <= part and len(part) <= len(key) + 1 for part in parts)


def _credit_links(verdicts: list[PageVerdict], pages: dict[int, Page]) -> list[PageLink]:
    # pages that name the same party, or each other, as where the claim came from
    links = []
    keys = {v.page: _credit_key(v.credits) for v in verdicts}
    for i, a in enumerate(verdicts):
        for b in verdicts[i + 1:]:
            a_key, b_key = keys[a.page], keys[b.page]
            if _is_credited_page(b.credits, pages[a.page]):
                links.append(PageLink(
                    a.page, b.page, "credit", b.credits, a.page, f'[{b.page}] credits "{b.credits}"',
                ))
            elif _is_credited_page(a.credits, pages[b.page]):
                links.append(PageLink(
                    a.page, b.page, "credit", a.credits, b.page, f'[{a.page}] credits "{a.credits}"',
                ))
            elif a_key and b_key and (a_key <= b_key or b_key <= a_key):
                links.append(PageLink(a.page, b.page, "credit", a.credits))
    return links


def _shares_quote(link: PageLink, quotes: dict[int, tuple[int, int] | None]) -> bool:
    # was the reused passage the part that supports this claim? a word or two of overlap
    # is chance, so at least half of the shorter one has to match
    for passage in link.passages:
        for span, quote in ((passage.a_span, quotes.get(link.a)), (passage.b_span, quotes.get(link.b))):
            if quote:
                common = min(span[1], quote[1]) - max(span[0], quote[0])
                if common * 2 >= min(span[1] - span[0], quote[1] - quote[0]):
                    return True
    return False


def describe_link(link: PageLink) -> str:
    a, b = f"[{link.a}]", f"[{link.b}]"
    if link.original is not None:
        a, b = f"[{link.original}]", f"[{link.b if link.original == link.a else link.a}]"
    return {
        "same_page": f"{a} and {b} are the same page",
        "copy": f"most of {b} matches {a} word for word" if link.original is not None
        else f"{a} and {b} are mostly the same text",
        "passage": f'{b} repeats {a} word for word: "{link.evidence}"' if link.original is not None
        else f'{a} and {b} share this passage: "{link.evidence}"',
        "credit": link.why_original or f'{a} and {b} both credit "{link.evidence}"',
        "figures": f"{a} and {b} give the same figures in different words ({link.evidence})",
        "hyperlink": f"{b} links to {a}" if link.original is not None else f"{a} and {b} link to each other",
    }[link.kind]


def _pick_original(numbers: list[int], links: list[PageLink]) -> int | None:
    # the one page others trace to that doesn't itself trace to another
    derived = {link.b if link.original == link.a else link.a for link in links if link.original is not None}
    originals = {link.original for link in links if link.original is not None} - derived
    return originals.pop() if len(originals) == 1 else None


def group_sources(
    verdicts: list[PageVerdict], pages: dict[int, Page], page_links: list[PageLink],
) -> tuple[list[SourceGroup], list[str]]:
    # how many separate sources stand behind the pages that support a claim
    numbers = [v.page for v in verdicts]
    quotes = {v.page: find_quote(pages[v.page].text, v.quote) for v in verdicts}

    links, hints = [], []
    for link in page_links:
        if link.a not in numbers or link.b not in numbers:
            continue
        if link.kind in WEAK_KINDS:
            hints.append(link)
        elif link.kind == "passage" and not _shares_quote(link, quotes):
            continue  # they share text, but not the text this claim rests on
        else:
            links.append(link)
    links += _credit_links(verdicts, pages)

    groups = []
    for members in group_pages(numbers, links):
        inside = [link for link in links if link.a in members]
        original = _pick_original(members, inside)
        credited = ""
        if original is None:
            credited = next((link.evidence for link in inside if link.kind == "credit"), "")
        reasons = list(dict.fromkeys(describe_link(link) for link in inside))
        groups.append(SourceGroup(members, original, credited, reasons))

    group_of = {n: i for i, g in enumerate(groups) for n in g.pages}
    return groups, [describe_link(h) for h in hints if group_of[h.a] != group_of[h.b]]


def claim_status(verdicts: list[PageVerdict]) -> str:
    # one word for the claim, judged on its cited pages
    found = {v.verdict for v in verdicts if v.cited}
    if "contradicted" in found:
        return "disputed" if "supported" in found else "contradicted"
    for verdict in ("supported", "partial", "not_found", "unclear"):
        if verdict in found:
            return verdict
    return "unreadable" if found else "uncited"


def check_claims(
    claims: list[tuple[Statement, list[int], list[int]]],
    pages: list[Page],
    llm: Runnable,
    failures: dict[int, str] | None = None,
    page_links: list[PageLink] | None = None,
) -> list[ClaimCheck]:
    """
    Check each (statement, cited page numbers, extra page numbers)

    Extra pages are ones found by searching rather than cited by the report. They can
    back up a claim but never decide its status, which is about the report's citations.
    """
    failures = failures or {}
    by_number = {p.number: p for p in pages}
    if page_links is None:
        page_links = find_page_links(pages)

    judged = judge_claims([
        (
            statement,
            [by_number[n] for n in cited if n in by_number],
            [by_number[n] for n in extra if n in by_number and n not in cited],
        )
        for statement, cited, extra in claims
    ], llm)

    checks = []
    for (statement, cited, _), verdicts in zip(claims, judged):
        for number in cited:
            if number not in by_number:
                note = failures.get(number, "this number isn't in the source list")
                verdicts.append(PageVerdict(number, "unreadable", note=note))
        verdicts.sort(key=lambda v: (not v.cited, v.page))

        supporting = [v for v in verdicts if v.verdict in ("supported", "partial")]
        groups, hints = group_sources(supporting, by_number, page_links)
        checks.append(ClaimCheck(statement.text, claim_status(verdicts), verdicts, groups, hints))
    return checks
