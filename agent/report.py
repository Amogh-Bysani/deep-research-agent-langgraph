"""
Read a markdown report: its cited statements and its source list

Handles the citation styles research agents commonly write:
[1], [1, 2], [1-3], [1][2], [^1], [1](url) and [link text](url)
"""

import re
from dataclasses import dataclass

from .origins import normalize_url

SOURCES_HEADING = re.compile(
    r"^\s*(?:#+\s*)?(?:\d+[.)]\s*)?[*_]*"
    r"(?:sources?(?: list)?|references?|citations|bibliography|works cited)"
    r"[*_]*\s*:?\s*[*_]*\s*$",
    re.IGNORECASE,
)
OTHER_HEADING = re.compile(r"^\s*(?:#+\s+\S|(?:\d+[.)]\s*)?\*\*[^*]+\*\*\s*:?\s*$)")
URL = re.compile(r"https?://[^\s<>\"\]]+")
SOURCE_LINE = re.compile(r"^\s*(?:[-*]\s+)?(?:\[\^?(\d+)\]:?|(\d+)[.)])\s*(.+)$")
INLINE_LINK = re.compile(r"\[([^\]\[]+)\]\((https?://(?:[^\s()]|\([^\s()]*\))+)[^)]*\)")
NUMBERED = re.compile(r"\[\^?(\d+(?:\s*[-–,]\s*\^?\d+)*)\](?!\()")
LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
# sentence end, keeping any citations that follow the full stop with their sentence
SENTENCE_END = re.compile(r"(?<=[.!?])((?:[\"”)*_]*\s*\[[^\]]*\](?:\([^)]*\))?,?)*)\s+(?=[\"“*_(]*[A-Z0-9])")
ABBREVIATION = re.compile(
    r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|vs|etc|No|Inc|Ltd|Co|Corp|Fig|al|approx|Jan|Feb|Mar|Apr|Jun|Jul"
    r"|Aug|Sept?|Oct|Nov|Dec)|\b(?:[A-Za-z]\.)*[A-Za-z])\.$"
)


@dataclass
class Statement:
    # one sentence or bullet and the source numbers it cites
    text: str
    cites: list[int]
    context: str = ""  # the sentence before it, for "This also..." openings


@dataclass
class ReportSource:
    number: int
    title: str
    url: str


def _clean_url(url: str) -> str:
    url = url.rstrip(".,;:'*_")
    while url.endswith(")") and url.count("(") < url.count(")"):
        url = url[:-1]
    return url


def _expand(numbers: str) -> list[int]:
    # "1, 3-5" -> [1, 3, 4, 5]
    found = []
    for part in numbers.replace("^", "").split(","):
        ends = [int(n) for n in re.split(r"[-–]", part) if n.strip()]
        if len(ends) == 2 and 0 <= ends[1] - ends[0] <= 50:
            found.extend(range(ends[0], ends[1] + 1))
        else:
            found.extend(ends)
    return found


def _parse_source_line(line: str) -> ReportSource | None:
    match = SOURCE_LINE.match(line)
    if not match:
        return None
    number, rest = int(match.group(1) or match.group(2)), match.group(3)
    if link := INLINE_LINK.search(rest):
        return ReportSource(number, link.group(1).strip(), _clean_url(link.group(2)))
    if url := URL.search(rest):
        title = rest[:url.start()].strip(" \t-–—:|*_<(")
        return ReportSource(number, title, _clean_url(url.group()))
    return None


def _split_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for match in SENTENCE_END.finditer(text):
        end = match.end(1) if match.group(1) else match.start()
        if not match.group(1) and ABBREVIATION.search(text[start:end]):
            continue
        sentences.append(text[start:end])
        start = match.end()
    sentences.append(text[start:])
    return [s for s in sentences if s.strip()]


def _clean_text(text: str) -> str:
    text = INLINE_LINK.sub(lambda m: "" if m.group(1).strip("^ ").isdigit() else m.group(1), text)
    text = NUMBERED.sub("", text)
    text = re.sub(r"\*\*|__|(?<!\w)[*_]|[*_](?!\w)|`", "", LIST_MARKER.sub("", text))
    text = " ".join(text.replace("|", " ").split())
    return re.sub(r"(?:\s*,)*\s+([.,;:!?])", r"\1", re.sub(r"(?:,\s*)+$", "", text)).strip()


def parse_report(markdown: str) -> tuple[list[Statement], list[ReportSource]]:
    # split a report into cited statements and numbered sources
    body: list[str] = []
    sources: dict[int, ReportSource] = {}

    in_sources = in_code = False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if SOURCES_HEADING.match(line):
            in_sources = True
            continue
        if in_sources and OTHER_HEADING.match(line):
            in_sources = False
        # footnote definitions can sit anywhere: "[^1]: https://..."
        is_definition = re.match(r"^\s*\[\^?\d+\]:", line)
        if in_sources or is_definition:
            if source := _parse_source_line(line):
                sources.setdefault(source.number, source)
        else:
            body.append(line)

    by_url = {normalize_url(s.url): s.number for s in sources.values()}

    def number_for(label: str, url: str) -> int:
        # inline links that aren't in the source list get the next free number
        url = _clean_url(url)
        key = normalize_url(url)
        if key not in by_url:
            wanted = int(label) if label.isdigit() else 0
            number = wanted if wanted and wanted not in sources else max(sources, default=0) + 1
            sources[number] = ReportSource(number, "" if label.isdigit() else label, url)
            by_url[key] = number
        return by_url[key]

    statements = []
    for line in body:
        previous = ""
        for sentence in _split_sentences(line):
            cites = [
                number_for(m.group(1).strip("^ "), m.group(2)) for m in INLINE_LINK.finditer(sentence)
            ]
            for match in NUMBERED.finditer(sentence):
                cites.extend(_expand(match.group(1)))
            text = _clean_text(sentence)
            if cites and len(text.split()) >= 3:
                statements.append(Statement(text, list(dict.fromkeys(cites)), previous))
            previous = text

    return statements, [sources[n] for n in sorted(sources)]


def drop_source_list(markdown: str) -> str:
    # the report without its source list, whatever style the list was written in
    kept, in_sources = [], False
    for line in markdown.splitlines():
        if SOURCES_HEADING.match(line):
            in_sources = True
        elif in_sources and OTHER_HEADING.match(line):
            in_sources = False
        if not in_sources:
            kept.append(line)
    return "\n".join(kept).rstrip()


def similarity(a: str, b: str) -> float:
    # share of the shorter text's words that are also in the other (0 to 1)
    first, second = (set(re.findall(r"\w+", _clean_text(t).lower())) for t in (a, b))
    return len(first & second) / max(min(len(first), len(second)), 1)


def match_statement(claim: str, statements: list[Statement]) -> Statement | None:
    # the cited sentence a claim was taken from, allowing for small wording changes
    best = max(statements, key=lambda s: similarity(claim, s.text), default=None)
    return best if best and similarity(claim, best.text) > 0.6 else None
