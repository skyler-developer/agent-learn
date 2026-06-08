from __future__ import annotations

import argparse
import sys

from .agent import RAGAgentRuntime
from .config import get_settings
from .store import index_documents


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local LangChain RAG agent.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index the knowledge directory into Chroma.")
    index_parser.add_argument("--rebuild", action="store_true", help="Force a full index rebuild.")

    ask_parser = subparsers.add_parser("ask", help="Ask one question to the RAG agent.")
    ask_parser.add_argument("question", help="The user question to answer.")
    ask_parser.add_argument("--thread-id", default="default", help="Conversation thread identifier.")
    ask_parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild the knowledge index before asking.",
    )

    chat_parser = subparsers.add_parser("chat", help="Start an interactive chat session.")
    chat_parser.add_argument("--thread-id", default="default", help="Conversation thread identifier.")
    chat_parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild the knowledge index before chatting.",
    )

    return parser


def _run_index(rebuild: bool) -> int:
    settings = get_settings()
    report = index_documents(settings, rebuild=rebuild)
    print(report.reason)
    print(f"files_indexed={report.files_indexed}")
    print(f"chunks_indexed={report.chunks_indexed}")
    print(f"skipped={report.skipped}")
    return 0


def _run_ask(question: str, thread_id: str, rebuild_index: bool) -> int:
    settings = get_settings()
    """ report = index_documents(settings, rebuild=rebuild_index)
    if report.files_indexed == 0:
        print(report.reason, file=sys.stderr)
        return 1
 """
    with RAGAgentRuntime(settings) as runtime:
        answer = runtime.ask(question=question, thread_id=thread_id)
    print(answer)
    return 0


def _run_chat(thread_id: str, rebuild_index: bool) -> int:
    settings = get_settings()
    report = index_documents(settings, rebuild=rebuild_index)
    if report.files_indexed == 0:
        print(report.reason, file=sys.stderr)
        return 1

    print("RAG Agent is ready. Type 'exit' to quit.")
    with RAGAgentRuntime(settings) as runtime:
        while True:
            try:
                user_input = input("> ").strip()
            except EOFError:
                print()
                break

            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            answer = runtime.ask(question=user_input, thread_id=thread_id)
            print(answer)
            print()

    return 0


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "index":
        raise SystemExit(_run_index(rebuild=args.rebuild))
    if args.command == "ask":
        raise SystemExit(
            _run_ask(
                question=args.question,
                thread_id=args.thread_id,
                rebuild_index=args.rebuild_index,
            )
        )
    if args.command == "chat":
        raise SystemExit(
            _run_chat(
                thread_id=args.thread_id,
                rebuild_index=args.rebuild_index,
            )
        )

    raise SystemExit(1)
