"""Command-line entry point. Run without arguments for the local study app."""
import argparse
from pathlib import Path
import sqlite3
import sys

import yaml

from src.ask import ask_options
from src.database import DB_PATH, connect, initialize, summary
from src.depth import DEPTHS
from src.embeddings import CHAT_MODELS, ModelError, Models
from src.generate import answer
from src.ingest import embed_pending, sources, sync
from src.research import research
from src.retrieve import search
from src.webquery import planned_web_search
from src.websearch import PROVIDERS


def parser():
    cli = argparse.ArgumentParser(description="pin · Local study assistant for your notes")
    commands = cli.add_subparsers(dest="command")
    server = commands.add_parser("serve", help="Start the browser app (default)")
    server.add_argument("--host", default="127.0.0.1", metavar="IP",
                        help="Listen on one IPv4 address, e.g. your Tailscale IP (default: 127.0.0.1)")
    server.add_argument("--port", type=int, default=8765)
    index = commands.add_parser("index", help="Refresh all subjects and resume missing embeddings")
    index.add_argument("--lexical", action="store_true", help="Only update keyword search")
    commands.add_parser("status", help="Show indexed subjects and local model availability")
    for name in ("ask", "search"):
        cmd = commands.add_parser(name, help="Get a cited answer" if name == "ask" else "Retrieve passages only")
        cmd.add_argument("question", help=("Optional Ask prefixes: @simple, @websearch (sends a locally written query "
                                          "to DuckDuckGo, with Firecrawl as fallback)") if name == "ask" else "Words to search for")
        cmd.add_argument("-s", "--subject", default="")
        cmd.add_argument("-u", "--unit", default="")
        cmd.add_argument("-c", "--collection", default="")
        cmd.add_argument("--lexical", action="store_true", help="Skip semantic search")
        if name == "search":
            cmd.add_argument("-k", "--limit", type=int, default=4)
        else:
            cmd.add_argument("--depth", choices=DEPTHS, default="detailed", help="Answer depth")
            cmd.add_argument("--quotes", action="store_true", help="Return exact excerpts instead of an explanation")
            cmd.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                             help="Plan follow-up searches with Qwen3 4B Instruct when available (on by default)")
            cmd.add_argument("--model", choices=CHAT_MODELS, default="",
                             help=f"Use a specific model (default is the first installed of {', '.join(CHAT_MODELS)})")
    return cli


def show_index():
    with connect() as db:
        for item in summary(db):
            print(f"{item['subject']} · {item['files']} notes · {item['embedded']}/{item['chunks']} "
                  f"passages embedded · units {', '.join(item['units']) or '—'}")


def main():
    args = parser().parse_args()
    initialize()
    models = Models()
    if args.command in (None, "serve"):
        from src.server import serve
        serve(DB_PATH, models, getattr(args, "port", 8765), getattr(args, "host", "127.0.0.1"))
    elif args.command == "status":
        show_index()
        tags = models.tags()
        print("Chat model", models.chat_tag(tags))
        print("Thinking for follow-up searches", models.thinking_tag(tags) or "unavailable")
        print("Embeddings", models.embedding_id(tags))
    elif args.command == "index":
        updated, removed = sync(DB_PATH, sources())
        print(f"Updated {updated} notes · removed {removed}")
        if not args.lexical:
            embed_pending(DB_PATH, models, lambda done, total: print(
                f"\rEmbedded {done}/{total} new passages", end="", flush=True))
            print()
        show_index()
    else:
        web = False
        if args.command == "ask":
            question, style, web = ask_options(args.question, "quotes" if args.quotes else "explain")
            models = models.for_request()
        if not web:
            with connect() as db:
                empty = not db.execute("SELECT 1 FROM documents LIMIT 1").fetchone()
            if empty:
                sync(DB_PATH, sources())
        scope = dict(subject=args.subject, unit=args.unit, collection=args.collection)
        if web:
            found = planned_web_search(DB_PATH, models, question, args.model, **scope)
            print("Search query ·", found["search_query"], file=sys.stderr)
        elif args.command == "ask":
            for found in research(DB_PATH, models, question, thinking=args.thinking, depth=args.depth,
                                  use_vectors=not args.lexical, **scope):
                if found.get("planning"):
                    print(f"Planning follow-up searches with {found['planning']}…", file=sys.stderr)
        else:
            found = search(DB_PATH, models, args.question, limit=args.limit, use_vectors=not args.lexical, **scope)
        label = PROVIDERS[found["provider"]] + " web search" if web else found["mode"] + " search"
        print(f"{label} · {found['ms']} ms", file=sys.stderr)
        if found["warning"]:
            print(found["warning"], file=sys.stderr)
        for number, hit in enumerate(found["hits"], 1):
            if web:
                print(f"[{number}] {hit['location']}\n    {hit['url']}")
                continue
            location = " · ".join(x for x in (hit["subject"], hit["original"], hit["location"]) if x)
            print(f"[{number}] {location}\n    {Path(hit['path']).as_uri()}")
            if args.command == "search":
                print(hit["text"], "\n")
        if args.command == "ask":
            for token in answer(models, question, found["hits"], model=args.model, depth=args.depth,
                                style=style, web=web):
                print(token, end="", flush=True)
            print()
            if getattr(models, "selection_warning", ""):
                print(models.selection_warning, file=sys.stderr)
        elif not found["hits"]:
            print("No matching passages.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    except (ModelError, ValueError, OSError, sqlite3.Error, yaml.YAMLError) as exc:
        sys.exit(str(exc))
