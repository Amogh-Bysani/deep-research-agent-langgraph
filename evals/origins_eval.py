"""
Measure how well agent/origins.py finds reused text, on real news stories

Uses the Reuters-21578 (ApteMod) corpus. Thresholds were chosen on its training split;
this reports on the held-out test split. The corpus isn't included; see evals/README.md.

    python evals/origins_eval.py path/to/reuters
"""

import argparse
import random
from collections import defaultdict
from pathlib import Path

from agent.origins import Page, compare_pages, is_copy

PAIRS = 6000
DERIVED = 400
MIN_WORDS = 80


def load_split(corpus: Path, split: str) -> dict[str, list[tuple[str, str]]]:
    # {topic: [(story id, text)]}, leaving out stories too short to compare
    topics = defaultdict(list)
    for line in (corpus / "cats.txt").read_text().splitlines():
        story, *names = line.split()
        if story.startswith(f"{split}/"):
            text = (corpus / story).read_text(encoding="latin-1")
            if len(text.split()) >= MIN_WORDS:
                for name in names:
                    topics[name].append((story, text))
    return {name: stories for name, stories in topics.items() if len(stories) >= 5}


def sentences(text: str) -> list[str]:
    body = " ".join(text.split("\n", 1)[1].split())
    return [s.strip(" .") for s in body.split(". ") if len(s.split()) >= 8]


def quoting_article(source: str, host: str, count: int, rng: random.Random) -> str | None:
    # an unrelated story that quotes `count` full sentences of the source
    options = sentences(source)
    if len(options) < count:
        return None
    start = rng.randrange(len(options) - count + 1)
    return f'{host}\n"{". ".join(options[start:start + count])}," the report said.'


def edited_reprint(source: str, share: float, vocabulary: list[str], rng: random.Random) -> str:
    # the same story with this share of its words swapped at random
    return " ".join(rng.choice(vocabulary) if rng.random() < share else w for w in source.split())


def jaccard_copy(a: str, b: str) -> bool:
    # the usual near-duplicate rule: 5-word shingles, Jaccard similarity of at least 0.6
    first, second = (
        {tuple(w[i:i + 5]) for i in range(len(w) - 4)} for w in (a.lower().split(), b.lower().split())
    )
    return len(first & second) / max(len(first | second), 1) >= 0.6


def linked(a: str, b: str) -> bool:
    link = compare_pages(Page(1, "https://a.example/1", text=a), Page(2, "https://b.example/2", text=b))
    return bool(link and link.is_strong)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--split", choices=["test", "training"], default="test")
    parser.add_argument("--show", type=int, default=0, help="Print this many flagged pairs to read by eye")
    args = parser.parse_args()

    rng = random.Random(7)
    topics = load_split(args.corpus, args.split)
    names = sorted(topics)
    texts = {story: text for stories in topics.values() for story, text in stories}
    vocabulary = sorted({w for t in list(texts.values())[:200] for w in t.split()})

    pairs = set()
    while len(pairs) < PAIRS:
        a, b = rng.sample(topics[rng.choice(names)], 2)
        if a[0] != b[0]:
            pairs.add(tuple(sorted((a[0], b[0]))))
    pairs = sorted(pairs)

    # Reuters reissued some stories, so real copies turn up in these pairs too
    copies = [p for p in pairs if is_copy(texts[p[0]], texts[p[1]])]
    different = [p for p in pairs if p not in set(copies)]
    flagged = [p for p in different if linked(texts[p[0]], texts[p[1]])]
    print(f"{args.split} split: {len(texts)} stories, {len(pairs)} same-topic pairs")
    print(f"  {len(copies)} pairs are mostly the same text (reissued stories)")
    print(f"  {len(flagged)} of the other {len(different)} linked by a shared passage "
          f"({len(flagged) / len(different):.2%}, upper bound on false alarms)")

    print(f"\nReuse found, {DERIVED} constructed cases each    this tool   Jaccard 0.6")
    stories = sorted(texts)

    def report(name: str, make) -> None:
        cases = []
        while len(cases) < DERIVED:
            source, host = (texts[s] for s in rng.sample(stories, 2))
            if derived := make(source, host):
                cases.append((source, derived))
        ours = sum(linked(*c) for c in cases) / DERIVED
        baseline = sum(jaccard_copy(*c) for c in cases) / DERIVED
        print(f"  {name:<44} {ours:>8.1%} {baseline:>12.1%}")

    report("another story quoting 1 sentence", lambda s, h: quoting_article(s, h, 1, rng))
    report("another story quoting 2 sentences", lambda s, h: quoting_article(s, h, 2, rng))
    for share in (0.05, 0.10, 0.20, 0.30):
        report(f"reprint with {share:.0%} of words changed", lambda s, h, share=share: edited_reprint(s, share, vocabulary, rng))

    for a, b in rng.sample(flagged, min(args.show, len(flagged))):
        link = compare_pages(Page(1, "https://a.example/1", text=texts[a]), Page(2, "https://b.example/2", text=texts[b]))
        print(f"\n{a} / {b}\n  {link.evidence}")


if __name__ == "__main__":
    main()
