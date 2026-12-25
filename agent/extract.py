# source selection / note extraction

import re
from collections import Counter
from itertools import chain, zip_longest
from urllib.parse import urlparse

from .state import Note, PageRating, SearchResult, Source
from .origins import is_copy
from .search import extract_domain, page_text

KIND_LABELS = {
    "official": "official",
    "research": "research",
    "minor_research": "research, little-known journal",
    "news": "news",
    "reference": "reference",
    "company": "company page",
    "personal": "personal or social page",
}
STRENGTH = {"official": 0, "research": 0, "news": 1, "reference": 1, "minor_research": 2, "": 2, "company": 3, "personal": 4}
WEAK_KINDS = ("company", "personal")
MAX_PER_SITE = 2  # more are used only when nothing else is left
UNRATED = PageRating(fit=2, kind="")

def _document_number(part: str) -> bool:
    # w36067 or PMC8142305, but not a year, a counter like 000, or R17.htm
    return any(int(n) and not re.fullmatch(r"(19|20)\d\d", n) for n in re.findall(r"\d{3,}", part))


def _same_document(a: str, b: str) -> bool:
    # a paper's landing page and its PDF: same site, same document number in the address
    if extract_domain(a) != extract_domain(b):
        return False
    paths = [[part.lower() for part in urlparse(url).path.split("/") if part] for url in (a, b)]
    for own, other in (paths, reversed(paths)):
        if not own or not _document_number(own[-1]):
            continue
        # a page under this one is a chapter, unless it's the PDF
        if other[:len(own)] == own and not other[-1].endswith(".pdf"):
            continue
        if own[-1].removesuffix(".pdf") in [part.removesuffix(".pdf") for part in other]:
            return True
    return False


def select_sources(
    search_results: list[SearchResult],
    max_sources: int = 8,
    min_unique_domains: int = 4,
    chosen: list[Source] | None = None,
    ratings: dict[str, PageRating] | None = None,
) -> list[Source]:
    """
    selects / deduplicates sources from search results
    ensures domain diversity / cap total sources
    skips reprints of a page already chosen, so they don't use up a slot
    sources in `chosen` stay first, so their citation numbers don't change

    with `ratings`, pages about something else are left out and every search gives its best
    page first. Company and personal pages are only used until there are `min_unique_domains` sites
    """

    sources: list[Source] = list(chosen or [])
    seen_urls: set[str] = {s["url"] for s in sources}
    seen_domains: dict[str, int] = {}
    for source in sources:
        seen_domains[source["domain"]] = seen_domains.get(source["domain"], 0) + 1

    ratings = ratings or {}

    def rating(result: dict) -> PageRating:
        return ratings.get(result.get("url", ""), UNRATED)

    def group(result: dict) -> int:
        # weak publishers come last, however well their page fits
        return 3 if rating(result)["kind"] in WEAK_KINDS else 3 - rating(result)["fit"]

    # best result for every question first, then the second best, so the first
    # couple of questions can't use up every slot
    usable = [
        sorted(
            (r for r in sr.get("results") or [] if rating(r)["fit"]),
            key=lambda r: (-rating(r)["fit"], STRENGTH[rating(r)["kind"]]),
        )
        for sr in search_results
    ]
    ordered = [
        result
        for wanted in (1, 2, 3)
        for ranked in zip_longest(*([r for r in found if group(r) == wanted] for found in usable))
        for result in ranked if result
    ]

    # pages past a site's limit wait until every other page has had its turn
    waiting: list[dict] = []
    for result, waited in chain(((r, False) for r in ordered), ((r, True) for r in waiting)):
        if len(sources) >= max_sources:
            break
        url = result.get("url", "")
        if not url or url in seen_urls:
            continue

        kind = rating(result)["kind"]
        if kind in WEAK_KINDS and len(seen_domains) >= min_unique_domains:
            continue

        domain = extract_domain(url)
        domain_count = seen_domains.get(domain, 0)
        if domain_count >= MAX_PER_SITE and not waited:
            waiting.append(result)
            continue
        seen_urls.add(url)

        content = page_text(result)
        if any(is_copy(content, s["content"]) or _same_document(url, s["url"]) for s in sources):
            continue
        seen_domains[domain] = domain_count + 1

        title = " ".join((result.get("title") or "").split())
        sources.append(Source(
            url=url,
            title=title if title and not title.startswith("http") else f"Untitled page on {domain}",
            domain=domain,
            snippet=(result.get("content") or "")[:500],
            content=content,
            published=result.get("published_date"),
            kind=kind,
        ))

    return sources

def count_kinds(sources: list[Source]) -> str:
    # "2 official, 1 news", strongest first
    counts = Counter(s.get("kind") or "" for s in sources)
    return ", ".join(f"{counts[k]} {label}" for k, label in KIND_LABELS.items() if counts[k])

def format_pages_for_rating(results: list[dict]) -> str:
    # address, title and opening words are enough to tell who published a page
    return "\n".join(
        f"{i}. {r['url'][:150]} | {(r.get('title') or '')[:100]} | {' '.join((r.get('content') or '').split()[:45])}"
        for i, r in enumerate(results, 1)
    )

def read_rating(value: object) -> PageRating | None:
    # one page's rating from the model's reply, or None if it isn't usable
    match value:
        case [int(fit), str(kind)] if fit in (0, 1, 2) and kind in KIND_LABELS:
            return PageRating(fit=fit, kind=kind)
    return None

def _kind_suffix(source: Source) -> str:
    label = KIND_LABELS.get(source.get("kind") or "")
    return f" ({label})" if label else ""

def format_notes_for_report(notes: list[Note], sources: list[Source]) -> str:
    # format notes for the report writer prompts

    url_to_idx = {s["url"]: i + 1 for i, s in enumerate(sources)}
    kind_of = {s["url"]: _kind_suffix(s) for s in sources}

    formatted_parts = []
    for note in notes:
        idx = url_to_idx.get(note["source_url"], "?")
        bullets = "\n".join(f"  - {b}" for b in note["bullets"])
        quote_line = f'  Quote: "{note["quote"]}"' if note["quote"] else ""
        caveat_lines = "".join(f"\n  Caveat: {c}" for c in note["caveats"])

        formatted_parts.append(
            f"[{idx}] {note['source_url']}{kind_of.get(note['source_url'], '')}\n"
            f"  Relevance: {note['relevance']}\n"
            f"{bullets}\n"
            f"{quote_line}{caveat_lines}"
        )

    return "\n\n".join(formatted_parts)

def formatted_sources_list(sources: list[Source]) -> str:
    # format sources as numbered list
    lines = []
    for i, source in enumerate(sources, 1):
        lines.append(f"[{i}] {source['title']} - {source['url']}{_kind_suffix(source)}")
    return "\n".join(lines)
