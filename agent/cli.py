# CLI entry point for the Deep Research Agent.

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv


def review_plan(plan: dict) -> list[str] | None:
    # show the planned questions and let the user change them; None leaves the run paused
    questions = list(plan["questions"])
    while True:
        print("\nPlanned searches:")
        for i, question in enumerate(questions, 1):
            print(f"  {i}. {question}")
        print("\nEnter to start, a number to drop that question, or type a new question to add it.")
        try:
            answer = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if not answer:
            return questions
        if not answer.isdigit():
            questions.append(answer)
        elif 1 <= int(answer) <= len(questions) and len(questions) > 1:
            questions.pop(int(answer) - 1)
        else:
            print("There is no question with that number, or it is the last one left.")


def main():
    # Load environment variables from .env at repo root
    load_dotenv()
    
    parser = argparse.ArgumentParser(
        description="Deep Research Agent - LangGraph-based research with CoVe verification"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Research query (or use --interactive)",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="Model for drafting (default: gpt-4o)",
    )
    parser.add_argument(
        "--verify-model",
        default="gpt-5.4-mini",
        help="Model for verification (default: gpt-5.4-mini)",
    )
    parser.add_argument(
        "--search-provider",
        choices=["tavily", "stub"],
        default="tavily",
        help="Search provider (default: tavily)",
    )
    parser.add_argument(
        "--max-searches",
        type=int,
        default=6,
        help="Max searches in the first round (default: 6). Up to half look for original sources",
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=8,
        help="Max sources to use (default: 8)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=2,
        help="Search rounds. Rounds after the first follow up on gaps (default: 2, use 1 to turn off)",
    )
    parser.add_argument(
        "--review-plan",
        action="store_true",
        help="Show the planned searches and wait for your changes before running them",
    )
    parser.add_argument(
        "--cove",
        action="store_true",
        help="Check key claims against their cited pages (adds ~5 extra searches)",
    )
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=1,
        help="With --cove, times the report may be corrected and checked again (default: 1)",
    )
    parser.add_argument(
        "--resume",
        metavar="ID",
        help="Continue a run that stopped or was paused, with the settings it started with",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file path (default: stdout)",
    )
    parser.add_argument(
        "--style", "--report-style",
        dest="report_style",
        choices=["default", "executive", "academic", "bullet"],
        default="default",
        help="Report style/format (default, executive, academic, or bullet)",
    )
    
    args = parser.parse_args()
    
    if args.max_searches < 1 or args.max_sources < 1 or args.max_rounds < 1 or args.max_revisions < 0:
        parser.error("limits must be at least 1 (--max-revisions can be 0)")

    # Import here to avoid loading heavy deps before env is set
    from agent.graph import build_graph
    from agent.runs import RunStopped, run_saved
    from agent.settings import ResearchSettings
    
    if args.resume:
        query = None
    elif args.interactive:
        print("Deep Research Agent (interactive mode)")
        print("Enter your research query (Ctrl+D to exit):\n")
        try:
            query = input("> ").strip()
        except EOFError:
            print("\nExiting.")
            sys.exit(0)
    elif args.query:
        query = args.query
    else:
        parser.print_help()
        sys.exit(1)
    
    print(f"\nContinuing run {args.resume}\n" if args.resume else f"\nResearching: {query}\n")
    print("=" * 60)
    
    try:
        settings = ResearchSettings(
            draft_model=args.model,
            verify_model=args.verify_model,
            search_provider=args.search_provider,
            max_searches=args.max_searches,
            max_sources=args.max_sources,
            max_rounds=args.max_rounds,
            enable_cove=args.cove,
            max_revisions=args.max_revisions,
            report_style=args.report_style,
            review_plan=args.review_plan,
        )
        result = run_saved(
            build_graph, "research", settings, {"query": query}, args.resume, answer=review_plan,
        )
        
        report = result["report"]
        
        if args.output:
            Path(args.output).write_text(report, encoding="utf-8")
            print(f"\nReport saved to: {args.output}")
        else:
            print(report)
        
        # Print summary stats
        print("\n" + "=" * 60)
        print(f"Sources used: {len(result['sources'])}")
        print(f"Searches run: {len(result['search_results']) + len(result['evidence'])}")
        if result.get("verification_results"):
            supported = sum(1 for c in result["verification_results"] if c["status"] == "supported")
            print(f"Claims supported by their sources: {supported}/{len(result['verification_results'])}")
        
    except (RunStopped, OSError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()