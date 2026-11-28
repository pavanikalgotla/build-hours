"""Ask the assistant one question from the command line.

    python -m scripts.run_query "What is the exit load for HDFC Large Cap Fund Direct Growth?"
    python -m scripts.run_query --json "Should I buy HDFC Mid Cap Fund?"
"""

from __future__ import annotations

import argparse
import sys

from config.settings import get_settings
from generation.client import ConfigurationError
from app.service import Assistant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_query", description=__doc__)
    parser.add_argument("question", nargs="+", help="the user question")
    parser.add_argument("--json", action="store_true", help="print the raw envelope")
    args = parser.parse_args(argv)

    question = " ".join(args.question).strip()
    if not question:
        print("error: question must not be empty", file=sys.stderr)
        return 2

    assistant = Assistant(get_settings())
    try:
        envelope = assistant.answer(question)
    except (ConfigurationError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(envelope.model_dump_json(indent=2))
    else:
        print(envelope.rendered)
        print(f"\nSource: {envelope.citation.label} <{envelope.citation.url}>")
        print(f"route: {envelope.route}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
