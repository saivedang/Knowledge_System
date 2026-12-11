"""Command-line access to the library (use while the server is stopped).

python -m app.cli ingest ~/papers            # add files or whole folders
python -m app.cli list
python -m app.cli ask "What optimizer did they use?" [--doc <id-prefix>] [--web]
python -m app.cli summary <id-prefix>        # print a document's summary
python -m app.cli summarize [--all]          # write missing summaries (or redo all)
python -m app.cli delete <id-prefix>
"""

import argparse
import sys
import textwrap
from pathlib import Path

from app.config import SUPPORTED_EXTENSIONS, get_settings
from app.main import configure_logging
from app.services import Services, StorageLocked, build_services


def _resolve(services: Services, prefix: str) -> str:
    matches = [d.id for d in services.library.list_documents() if d.id.startswith(prefix)]
    if len(matches) != 1:
        sys.exit(f"'{prefix}' matches {len(matches)} documents; give a longer id prefix.")
    return matches[0]


def cmd_ingest(services: Services, args) -> None:
    files: list[Path] = []
    for p in map(Path, args.paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS)
        elif p.is_file():
            files.append(p)
        else:
            print(f"skip: {p} does not exist")
    print(f"Indexing {len(files)} file(s)...")
    for path, doc, message in services.ingestor.ingest_paths(files):
        if doc is None:
            print(f"  ✗ {path.name}: {message}")
        elif doc.status == "ready":
            note = "" if message == "queued" else f" ({message})"
            print(f"  ✓ {path.name}: {doc.num_chunks} chunks{note}")
        else:
            print(f"  ✗ {path.name}: {doc.error or doc.status}")
    if services.settings.auto_summarize and not args.no_summary:
        print("Writing summaries (Ctrl+C to skip; they'll be finished when the server starts)...")
        services.summarizer.wait()
        _print_summary_status(services)


def _print_summary_status(services: Services) -> None:
    for d in services.library.list_documents():
        if d.status == "ready":
            mark = {"ready": "✓", "failed": "✗"}.get(d.summary_status, "…")
            print(f"  {mark} summary of {d.title}: {d.summary_error or d.summary_status}")


def cmd_summarize(services: Services, args) -> None:
    for d in services.library.list_documents():
        if d.status == "ready" and (args.all or d.summary_status != "ready"):
            services.summarizer.enqueue(d.id)
    services.summarizer.wait()
    _print_summary_status(services)


def cmd_summary(services: Services, args) -> None:
    doc = services.library.get_document(_resolve(services, args.id))
    if doc.summary_status != "ready":
        sys.exit(f"No summary yet ({doc.summary_status}{': ' + doc.summary_error if doc.summary_error else ''}).")
    print(f"# {doc.title}\n\n{doc.summary}")


def cmd_list(services: Services, args) -> None:
    for d in services.library.list_documents():
        pages = f"{d.num_pages}p" if d.num_pages else "-"
        added = d.created_at[:16].replace("T", " ")
        print(
            f"{d.id[:10]}  {d.status:<10} {pages:>5} {d.num_chunks:>5}ch  "
            f"summary:{d.summary_status:<8} {added}  {d.title}"
        )


def cmd_delete(services: Services, args) -> None:
    doc_id = _resolve(services, args.id)
    services.ingestor.delete(doc_id)
    print(f"Deleted {doc_id[:10]}")


def cmd_ask(services: Services, args) -> None:
    doc_ids = [_resolve(services, args.doc)] if args.doc else None
    sources = []
    for event in services.answers.answer(args.question, doc_ids=doc_ids, use_web=args.web):
        if event["type"] == "sources":
            sources = event["sources"]
        elif event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "error":
            sys.exit(f"\nError: {event['message']}")
        elif event["type"] == "done":
            if not sources:
                print(event["answer"], end="")
            print(f"\n\n[grounding: {event['grounding']}, evidence: {event['evidence']}]")
            for w in event["warnings"]:
                print(f"! {w}")
            for sentence in event["flagged_sentences"]:
                print(f"  ? {sentence}")
            for s in sources:
                if s["n"] in event["cited_sources"]:
                    where = (
                        s["url"] if s["kind"] == "web" else f"{s['title']}" + (f", p. {s['page']}" if s["page"] else "")
                    )
                    print(f"[{s['n']}] {where}")
                    print(textwrap.indent(textwrap.shorten(s["text"], 300), "    "))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="Personal Knowledge System CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="add files or folders to the library")
    p.add_argument("paths", nargs="+")
    p.add_argument("--no-summary", action="store_true", help="don't wait for summaries")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("summarize", help="write missing summaries")
    p.add_argument("--all", action="store_true", help="regenerate every summary")
    p.set_defaults(func=cmd_summarize)
    p = sub.add_parser("summary", help="print a document's summary")
    p.add_argument("id", help="document id (or unique prefix)")
    p.set_defaults(func=cmd_summary)
    sub.add_parser("list", help="list documents").set_defaults(func=cmd_list)
    p = sub.add_parser("delete", help="delete a document")
    p.add_argument("id", help="document id (or unique prefix)")
    p.set_defaults(func=cmd_delete)
    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--doc", help="restrict to one document (id prefix)")
    p.add_argument("--web", action="store_true", help="also search the internet")
    p.set_defaults(func=cmd_ask)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    try:
        services = build_services(settings)
    except StorageLocked as e:
        sys.exit(str(e))
    try:
        args.func(services, args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        services.close()


if __name__ == "__main__":
    main()
