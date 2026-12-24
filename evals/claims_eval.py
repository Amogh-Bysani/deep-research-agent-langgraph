"""
How often does the claim checker agree with hand-written labels?

    python evals/claims_eval.py --pages pages.json
    python evals/claims_eval.py --pages pages.json --model gpt-4o --show
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import AuditSettings  # noqa: E402
from agent.audit import judge_page  # noqa: E402
from agent.fetch import fetch_page, load_saved_pages, save_pages  # noqa: E402
from agent.origins import Page  # noqa: E402
from agent.report import ReportSource  # noqa: E402


def load_pages(path: str, urls: list[str]) -> dict[str, Page]:
    # saved copies first, then the web; new pages are added to the file
    sources = [ReportSource(i, "", url) for i, url in enumerate(urls, 1)]
    pages = {urls[p["number"] - 1]: Page(**p) for p in load_saved_pages(path, sources)}
    fetched = []
    for source in sources:
        if source.url in pages:
            continue
        try:
            pages[source.url] = fetch_page(source)
            fetched.append(asdict(pages[source.url]))
        except Exception as error:
            print(f"Skipping {source.url}: {error}", file=sys.stderr)
    save_pages(path, fetched)
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the claim checker with hand-written labels")
    parser.add_argument("--pages", required=True, help="JSON file to keep the pages in")
    parser.add_argument("--set", choices=["tuning", "held_out"], default="held_out")
    parser.add_argument("--model", default=AuditSettings.verify_model)
    parser.add_argument("--repeats", type=int, default=3, help="Times to judge each claim (default: 3)")
    parser.add_argument("--show", action="store_true", help="Print each disagreement")
    args = parser.parse_args()

    rows = json.loads((Path(__file__).parent / "claims.json").read_text(encoding="utf-8"))[args.set]
    pages = load_pages(args.pages, list(dict.fromkeys(r["page"] for r in rows)))
    rows = [r for r in rows if r["page"] in pages] * args.repeats
    if not rows:
        sys.exit("None of the pages could be read.")
    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(lambda r: judge_page(r["claim"], "", pages[r["page"]], True, args.model), rows))

    judged = [(r, v) for r, v in zip(rows, verdicts)]
    good = [v.verdict for r, v in judged if r["label"] == "supported"]
    bad = [v.verdict for r, v in judged if r["label"] != "supported"]
    right = sum(v.verdict == r["label"] for r, v in judged)
    print(f"{args.model}, {args.set}, {len(judged)} judgements")
    print(f"  Same as the label: {right / len(judged):.0%}")
    print(f"  Bad claims passed as supported: {bad.count('supported')} of {len(bad)}")
    print(f"  Good claims not marked supported: {len(good) - good.count('supported')} of {len(good)}")
    if args.show:
        for row, verdict in judged:
            if verdict.verdict != row["label"]:
                print(f"\n  {row['claim']}\n    label {row['label']}, got {verdict.verdict}: {verdict.quote or verdict.note}")


if __name__ == "__main__":
    main()
