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
    parser.add_argument("report", nargs="?", help="Markdown report to check (use - for stdin)")
    parser.add_argument(
        "--sources-only",
        action="store_true",
        help="Only look for pages that repeat each other. Needs no model or API key",
    )
    parser.add_argument(
        "--verify-model",
        default="gpt-5.4-mini",
        help="Model that reads each page (default: gpt-5.4-mini)",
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
    parser.add_argument("--resume", metavar="ID", help="Continue a run that stopped part way")
    parser.add_argument("--output", "-o", help="Write the result here (default: stdout)")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of markdown")
    args = parser.parse_args(argv)
    if args.max_claims < 1:
        parser.error("--max-claims must be at least 1")
    if bool(args.report) == bool(args.resume):
        parser.error("give either a report or --resume ID")

    from .audit import ClaimCheck
    from .audit_graph import build_audit_graph
    from .fetch import load_saved_pages, save_pages
    from .llm import make_llm
    from .origins import PageLink
    from .render import render_audit
    from .report import ReportSource, parse_report
    from .runs import RunStopped, run_saved
    from .settings import AuditSettings

    try:
        start = None
        if args.report:
            text = sys.stdin.read() if args.report == "-" else Path(args.report).read_text(encoding="utf-8")
            statements, sources = parse_report(text)
            if not sources:
                print("No sources with web addresses found in this report.", file=sys.stderr)
                return 1
            chosen = [] if args.sources_only else statements[:args.max_claims]
            start = {
                "report": text,
                "claims": [{"claim": s.text, "cites": s.cites, "context": s.context} for s in chosen],
                "cited_sources": [asdict(s) for s in sources],
                "pages": load_saved_pages(args.pages, sources) if args.pages else [],
            }

        if not args.sources_only and not args.resume:
            # fail on a missing API key before spending time on downloads
            try:
                make_llm(args.verify_model)
            except Exception as e:
                print(f"Error: {e}\nTo look for repeated sources without a model, add --sources-only.", file=sys.stderr)
                return 1

        result = run_saved(
            build_audit_graph, "research-audit", AuditSettings(args.verify_model), start, args.resume,
        )
        if args.pages:
            save_pages(args.pages, result["pages"])
    except RunStopped as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    statements, _ = parse_report(result["report"])
    failures = {f["number"]: f["reason"] for f in result["failures"]}
    if args.json:
        output = json.dumps({
            "statements": len(statements),
            "sources": result["cited_sources"],
            "unreadable": failures,
            "page_links": result["page_links"],
            "claims": result["checks"],
        }, indent=2, ensure_ascii=False) + "\n"
    else:
        output = render_audit(
            Path(args.report).name if args.report and args.report != "-" else "report",
            [ClaimCheck.from_dict(c) for c in result["checks"]],
            [ReportSource(**s) for s in result["cited_sources"]],
            [PageLink.from_dict(link) for link in result["page_links"]],
            failures,
            len(statements),
            judged=bool(result["claims"]),
        )

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Saved to {args.output}", file=sys.stderr)
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
