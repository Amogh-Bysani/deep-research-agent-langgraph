"""
Work out which pages repeat each other

Five links to one press release are one piece of evidence, not five. This module
looks for signs that pages share a source, using text matching only (no LLM).

It reports sharing it can show you. It never says two pages ARE independent:
finding nothing in common is not proof of that.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit

from .search import extract_domain

# Thresholds were tuned on the Reuters training split; see evals/README.md
SHINGLE_WORDS = 5
COPY_OVERLAP = 0.5  # share of the longer page's 5-word runs that are also in the shorter one
PASSAGE_WORDS = 12  # shortest word-for-word passage that counts as reuse
MIN_PAGE_WORDS = 40  # below this a page is too short to call a copy
MAX_REPEATS = 20  # places to try for one phrase, so a page that repeats itself can't stall us
MIN_FIGURES = 3  # matching figures needed to hint at a reworded copy
FIGURE_OVERLAP = 0.5  # and the share of the shorter list of figures they must cover

# Page furniture that many unrelated sites share word for word
BOILERPLATE = re.compile(
    r"cookie|newsletter|subscri|copyright|all rights reserved|privacy policy|terms of (use|service)"
    r"|javascript|sign (in|up)|log in|ad ?blocker",
    re.IGNORECASE,
)

WORD = re.compile(r"\w+(?:[.,:'’]\w+)*")
FIGURE = re.compile(r"\d+(?:[.,:]\d+)*")
OPEN_QUOTES = "\"“«"
CLOSE_QUOTES = "\"”»"

LinkKind = Literal["same_page", "copy", "passage", "credit", "figures", "hyperlink"]
WEAK_KINDS = {"figures", "hyperlink"}


@dataclass
class Page:
    # a readable source page; `number` is its citation number
    number: int
    url: str
    title: str = ""
    text: str = ""
    published: str | None = None  # ISO date
    canonical: str | None = None
    links: list[str] = field(default_factory=list)


@dataclass
class Passage:
    # one word-for-word run shared by two pages, as character spans in each
    a_span: tuple[int, int]
    b_span: tuple[int, int]
    words: int


@dataclass
class PageLink:
    """
    A sign that two pages share a source, with the evidence for it

    original is the page number the material seems to come from, or None if unknown.
    Weak links are hints only and never merge pages: a page can link to another, or
    give the same figures, and still have done its own reporting.
    """

    a: int
    b: int
    kind: LinkKind
    evidence: str = ""
    original: int | None = None
    why_original: str = ""
    passages: list[Passage] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "PageLink":
        # graph state holds plain dicts
        return cls(**{**data, "passages": [Passage(**p) for p in data["passages"]]})

    @property
    def is_strong(self) -> bool:
        return self.kind not in WEAK_KINDS


def normalize_url(url: str) -> str:
    # drop the parts of a URL that don't change which page it is
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()  # malformed links turn up on real pages; they just match nothing
    query = urlencode([
        (k, v) for k, v in parse_qsl(parts.query)
        if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid", "ref"}
    ])
    path = parts.path.rstrip("/")
    return extract_domain(url).lower() + path + (f"?{query}" if query else "")


# cached because every page is compared with every other
@lru_cache(maxsize=256)
def _words(text: str) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (m.group().lower().replace("’", "'"), m.start(), m.end())
        for m in WORD.finditer(text)
    )


@lru_cache(maxsize=256)
def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    tokens = [w[0] for w in _words(text)]
    return frozenset(
        tuple(tokens[i:i + SHINGLE_WORDS]) for i in range(len(tokens) - SHINGLE_WORDS + 1)
    )


def overlap(a: str, b: str) -> float:
    """
    how far two texts are the same text (0 to 1)

    Measured against the longer one, so an article that quotes a short notice in full
    isn't mistaken for a copy of it. shared_passages finds those.
    """
    first, second = _shingles(a), _shingles(b)
    if not first or not second:
        return 0.0
    return len(first & second) / max(len(first), len(second))


def is_copy(a: str, b: str) -> bool:
    long_enough = min(len(_words(a)), len(_words(b))) >= MIN_PAGE_WORDS
    return long_enough and overlap(a, b) >= COPY_OVERLAP


def shared_passages(a: str, b: str, min_words: int = PASSAGE_WORDS) -> list[Passage]:
    # longest word-for-word runs that appear in both texts, longest first
    if min_words >= SHINGLE_WORDS and _shingles(a).isdisjoint(_shingles(b)):
        return []  # most pairs, and much quicker than the full search

    a_words, b_words = _words(a), _words(b)
    a_tokens, b_tokens = [w[0] for w in a_words], [w[0] for w in b_words]

    starts: dict[tuple[str, ...], list[int]] = {}
    for j in range(len(b_tokens) - min_words + 1):
        places = starts.setdefault(tuple(b_tokens[j:j + min_words]), [])
        if len(places) < MAX_REPEATS:
            places.append(j)

    passages = []
    i = 0
    while i <= len(a_tokens) - min_words:
        best_length, best_j = 0, 0
        for j in starts.get(tuple(a_tokens[i:i + min_words]), []):
            length = min_words
            while (
                i + length < len(a_tokens)
                and j + length < len(b_tokens)
                and a_tokens[i + length] == b_tokens[j + length]
            ):
                length += 1
            if length > best_length:
                best_length, best_j = length, j
        if not best_length:
            i += 1
            continue

        a_span = (a_words[i][1], a_words[i + best_length - 1][2])
        b_span = (b_words[best_j][1], b_words[best_j + best_length - 1][2])
        if not BOILERPLATE.search(a[a_span[0]:a_span[1]]):
            passages.append(Passage(a_span, b_span, best_length))
        i += best_length

    return sorted(passages, key=lambda p: -p.words)


def shared_figures(a: str, b: str) -> list[str]:
    # specific numbers both pages give, if there are enough to suggest a reworded copy
    def figures(text: str) -> set[str]:
        found = {f.replace(",", "") for f in FIGURE.findall(text)}
        # years, dates and small counts match by chance
        return {
            f for f in found
            if not re.fullmatch(r"(1[89]|20)\d\d", f) and not (f.isdigit() and int(f) <= 31)
        }

    first, second = figures(a), figures(b)
    shared = first & second
    if len(shared) < MIN_FIGURES or len(shared) / min(len(first), len(second)) < FIGURE_OVERLAP:
        return []
    return sorted(shared)


def _in_quotes(text: str, span: tuple[int, int]) -> bool:
    # is this passage inside quotation marks? look only within its own paragraph
    start = text.rfind("\n", 0, span[0]) + 1
    before = text[start:span[0]]
    opened = max(before.rfind(q) for q in OPEN_QUOTES)
    if opened == -1:
        return False
    if before[opened] == '"':
        return before.count('"') % 2 == 1
    return not any(q in before[opened + 1:] for q in CLOSE_QUOTES)


def _links_to(page: Page, other: Page) -> bool:
    target = normalize_url(other.url)
    return any(normalize_url(link) == target for link in page.links)


def _find_original(a: Page, b: Page, passage: Passage | None) -> tuple[int | None, str]:
    # decide which page came first, using only signs we can point to
    if passage:
        a_quotes, b_quotes = _in_quotes(a.text, passage.a_span), _in_quotes(b.text, passage.b_span)
        if a_quotes != b_quotes:
            quoted, quoting = (b, a) if a_quotes else (a, b)
            return quoted.number, f"[{quoting.number}] puts the passage in quotation marks"

    a_links, b_links = _links_to(a, b), _links_to(b, a)
    if a_links != b_links:
        linked, linking = (b, a) if a_links else (a, b)
        return linked.number, f"[{linking.number}] links to [{linked.number}]"

    if a.published and b.published and a.published[:10] != b.published[:10]:
        first = a if a.published[:10] < b.published[:10] else b
        return first.number, f"[{first.number}] is dated earlier ({first.published[:10]})"

    return None, ""


def _snippet(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def compare_pages(a: Page, b: Page) -> PageLink | None:
    # strongest sign that two pages share a source, or None
    canonical = {normalize_url(u) for u in (a.url, a.canonical) if u}
    if canonical & {normalize_url(u) for u in (b.url, b.canonical) if u}:
        original = None
        if a.canonical and normalize_url(a.canonical) == normalize_url(b.url):
            original = b.number
        elif b.canonical and normalize_url(b.canonical) == normalize_url(a.url):
            original = a.number
        why = f"the other page names [{original}] as its original address" if original else ""
        return PageLink(a.number, b.number, "same_page", "Same web address", original, why)

    passages = shared_passages(a.text, b.text)
    longest = passages[0] if passages else None
    evidence = _snippet(a.text[longest.a_span[0]:longest.a_span[1]]) if longest else ""

    if is_copy(a.text, b.text):
        original, why = _find_original(a, b, longest)
        return PageLink(a.number, b.number, "copy", evidence, original, why, passages)

    if longest:
        original, why = _find_original(a, b, longest)
        return PageLink(a.number, b.number, "passage", evidence, original, why, passages)

    if _links_to(a, b) or _links_to(b, a):
        original, why = _find_original(a, b, None)
        return PageLink(a.number, b.number, "hyperlink", "", original, why)

    if figures := shared_figures(a.text, b.text):
        return PageLink(a.number, b.number, "figures", ", ".join(figures[:6]))

    return None


def find_page_links(pages: list[Page]) -> list[PageLink]:
    # compare every pair of pages
    links = []
    for i, a in enumerate(pages):
        for b in pages[i + 1:]:
            if link := compare_pages(a, b):
                links.append(link)
    return links


def group_pages(numbers: list[int], links: list[PageLink]) -> list[list[int]]:
    # merge pages joined by strong links; each group counts as one source
    parent = {n: n for n in numbers}

    def find(n: int) -> int:
        while parent[n] != n:
            n = parent[n]
        return n

    for link in links:
        if link.is_strong and link.a in parent and link.b in parent:
            parent[find(link.b)] = find(link.a)

    groups: dict[int, list[int]] = {}
    for n in numbers:
        groups.setdefault(find(n), []).append(n)
    return list(groups.values())
