# source selection / note extraction

from itertools import zip_longest

from .state import Source, Note, SearchResult
from .origins import is_copy
from .search import extract_domain, page_text

def select_sources(
    search_results: list[SearchResult],
    max_sources: int = 8,
    min_unique_domains: int = 4,
    chosen: list[Source] | None = None,
) -> list[Source]:
    """
    selects / deduplicates sources from search results
    ensures domain diversity / cap total sources
    skips reprints of a page already chosen, so they don't use up a slot
    sources in `chosen` stay first, so their citation numbers don't change
    """

    sources: list[Source] = list(chosen or [])
    seen_urls: set[str] = {s["url"] for s in sources}
    seen_domains: dict[str, int] = {}
    for source in sources:
        seen_domains[source["domain"]] = seen_domains.get(source["domain"], 0) + 1

    # best result for every question first, then the second best, so the first
    # couple of questions can't use up every slot
    ranked = zip_longest(*(sr.get("results") or [] for sr in search_results))
    all_results = [result for rank in ranked for result in rank if result]

    # First pass: ensure domain diversity
    for result in all_results:
        if len(sources) >= max_sources:
            break
        url = result.get("url", "")
        if not url or url in seen_urls:
            continue

        domain = extract_domain(url)
        domain_count = seen_domains.get(domain, 0)

        # skip if we have too many from this domain and haven't hit min unique

        if (domain_count >= 2 and len(seen_domains) < min_unique_domains):
            continue
        seen_urls.add(url)

        content = page_text(result)
        if any(is_copy(content, s["content"]) for s in sources):
            continue
        seen_domains[domain] = domain_count + 1

        sources.append(Source(
            url=url,
            title=result.get("title") or "Untitled",
            domain=domain,
            snippet=(result.get("content") or "")[:500],
            content=content,
            published=result.get("published_date"),
        ))

    return sources

def format_notes_for_report(notes: list[Note], sources: list[Source]) -> str:
    # format notes for the report writer prompts

    url_to_idx = {s["url"]: i + 1 for i, s in enumerate(sources)}

    formatted_parts = []
    for note in notes:
        idx = url_to_idx.get(note["source_url"], "?")
        bullets = "\n".join(f"  - {b}" for b in note["bullets"])
        quote_line = f'  Quote: "{note["quote"]}"' if note["quote"] else ""
        caveat_lines = "".join(f"\n  Caveat: {c}" for c in note["caveats"])

        formatted_parts.append(
            f"[{idx}] {note['source_url']}\n"
            f"  Relevance: {note['relevance']}\n"
            f"{bullets}\n"
            f"{quote_line}{caveat_lines}"
        )

    return "\n\n".join(formatted_parts)

def formatted_sources_list(sources: list[Source]) -> str:
    # format sources as numbered list
    lines = []
    for i, source in enumerate(sources, 1):
        lines.append(f"[{i}] {source['title']} - {source['url']}")
    return "\n".join(lines)