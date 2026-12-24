# CLI entry point for auditing an existing report

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        prog="research-audit",
        description="Check a markdown report against the pages it cites, and find citations that share a source",
    )
    parser.add_argument("report", help="Markdown report to check (use - for stdin)")
    parser.add_argument(
        "--sources-only",
        action="store_true",
        help="Only look for pages that repeat each other. Needs no model or API key",
    )
    parser.add_argument(
        "--verify-model",
        default="gpt-4o-mini",
        help="Model that reads each page (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--max-claims",
        type=int,
        default=40,
        help="Most statements to check, in report order (default: 40)",
    )
    parser.add_argument(
        "--pages",
        metavar="FILE",
        help="JSON file of saved pages: reused if present, and new pages are added to it",
    )
    parser.add_argument("--output", "-o", help="Write the result here (default: stdout)")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of markdown")
    args = parser.parse_args(argv)
    if args.max_claims < 1:
        parser.error("--max-claims must be at least 1")

    from .audit import check_claims
    from .fetch import load_pages
    from .llm import make_llm
    from .origins import find_page_links
    from .render import render_audit
    from .report import parse_report

    try:
        text = sys.stdin.read() if args.report == "-" else Path(args.report).read_text(encoding="utf-8")
        statements, sources = parse_report(text)
        if not sources:
            print("No sources with web addresses found in this report.", file=sys.stderr)
            return 1

        # fail on a missing API key before spending time on downloads
        try:
            llm = None if args.sources_only else make_llm(args.verify_model)
        except Exception as e:
            print(f"Error: {e}\nTo look for repeated sources without a model, add --sources-only.", file=sys.stderr)
            return 1

        print(f"Reading {len(sources)} sources...", file=sys.stderr)
        pages, failures = load_pages(sources, cache_path=args.pages)
        links = find_page_links(pages)

        checks = []
        if llm:
            chosen = statements[:args.max_claims]
            print(f"Checking {len(chosen)} statements...", file=sys.stderr)
            checks = check_claims([(s, s.cites, []) for s in chosen], pages, llm, failures, links)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.json:
        result = json.dumps({
            "statements": len(statements),
            "sources": [asdict(s) for s in sources],
            "unreadable": failures,
            "page_links": [asdict(link) for link in links],
            "claims": [asdict(c) for c in checks],
        }, indent=2, ensure_ascii=False) + "\n"
    else:
        name = "report" if args.report == "-" else Path(args.report).name
        result = render_audit(name, checks, sources, links, failures, len(statements), judged=bool(llm))

    if args.output:
        Path(args.output).write_text(result, encoding="utf-8")
        print(f"Saved to {args.output}", file=sys.stderr)
    else:
        print(result, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
