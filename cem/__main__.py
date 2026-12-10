"""Command line: python -m cem <command>."""
from __future__ import annotations

import argparse
import json
import sys

from .api import MemoryTools, open_agent_memory
from .store import Store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cem", description="ChronoEpistemic Memory")
    parser.add_argument("--database", default="memory.db", help="SQLite path or PostgreSQL URL")
    parser.add_argument("--tenant", default="default")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="extract facts from text")
    p.add_argument("text")
    p.add_argument("--source", default="user_direct")
    p = sub.add_parser("recall", help="query memory")
    p.add_argument("query")
    p.add_argument("--history", action="store_true")
    p = sub.add_parser("why", help="explain a memory (slot:subject|relation or der:id)")
    p.add_argument("item_id")
    p = sub.add_parser("forget", help="permanently erase")
    p.add_argument("subject")
    p.add_argument("relation", nargs="?")
    sub.add_parser("refit", help="re-learn change rates from the ledger")
    p = sub.add_parser("mcp", help="serve the tools over stdio")
    p.add_argument("--allow-forget", action="store_true")
    p.add_argument("--allow-confirm", action="store_true")
    p = sub.add_parser("serve", help="serve the HTTP API (see cem/server.py)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    if args.command == "serve":
        from .server import serve  # needs the "service" extra
        serve(args.host, args.port)
        return 0
    store = Store.connect(args.database)
    try:
        return run(args, MemoryTools(open_agent_memory(store, args.tenant)))
    finally:
        store.close()


def run(args: argparse.Namespace, tools: MemoryTools) -> int:
    if args.command == "mcp":
        from .mcp_server import McpServer
        McpServer(tools, args.allow_forget, args.allow_confirm).serve()
        return 0
    if args.command == "recall":
        print(tools.recall(args.query, include_history=args.history or None)["context"] or "(nothing relevant)")
        return 0
    if args.command == "ingest":
        result = tools.ingest(args.text, args.source)
    elif args.command == "why":
        result = tools.why(args.item_id)
    elif args.command == "forget":
        result = tools.forget(args.subject, args.relation)
    else:
        result = {"rates_per_day": tools.memory.refit_rates()}
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
