"""CLI for running, querying, and installing antigravity-transcript-search."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .indexer import TranscriptIndex, resolve_surfaces
from .mcp_server import MCPServer, SERVER_NAME

DEFAULT_MCP_CONFIG = Path.home() / ".gemini" / "config" / "mcp_config.json"
DEFAULT_RULES_DIR = Path.home() / ".gemini" / "config" / "rules"
RULE_FILENAME = "transcript-memory.md"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _launcher_path() -> Path:
    return _repo_root() / "agy-transcript-search"


def cmd_serve(args: argparse.Namespace) -> int:
    index = TranscriptIndex(
        db_path=args.db,
        surfaces=resolve_surfaces(args.root) if args.root else None,
    )
    MCPServer(index).serve_stdio()
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    index = TranscriptIndex(
        db_path=args.db,
        surfaces=resolve_surfaces(args.root) if args.root else None,
    )
    stats = index.sync()
    print(json.dumps(stats.__dict__, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    index = TranscriptIndex(
        db_path=args.db,
        surfaces=resolve_surfaces(args.root) if args.root else None,
    )
    print(json.dumps(index.stats(), indent=2))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    index = TranscriptIndex(
        db_path=args.db,
        surfaces=resolve_surfaces(args.root) if args.root else None,
    )
    res = index.search(
        query=args.query,
        workspace=args.workspace,
        roles=args.role,
        since=args.since,
        until=args.until,
        include_subagents=args.include_subagents,
        max_per_session=args.max_per_session,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if not res["results"]:
        print(f"No matches for: {args.query}")
        return 0

    for hit in res["results"]:
        ts = hit["created_at"][:19].replace("T", " ")
        ws = hit["workspaces"] or "-"
        print(
            f"[{ts}] {hit['title']} ({hit['conversation_id'][:8]} step {hit['step_index']}, {hit['role']})"
        )
        print(f"  workspace: {ws}")
        print(f"  {hit['snippet'].replace(chr(10), ' ')}")
        print()
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    index = TranscriptIndex(
        db_path=args.db,
        surfaces=resolve_surfaces(args.root) if args.root else None,
    )
    res = index.list_sessions(
        workspace=args.workspace,
        since=args.since,
        until=args.until,
        include_subagents=args.include_subagents,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    for s in res["sessions"]:
        ts = s["updated_at"][:19].replace("T", " ")
        ws = s["workspaces"] or "-"
        print(f"[{ts}] {s['title']} ({s['conversation_id'][:8]}, {s['step_count']} steps)")
        print(f"  workspace: {ws}")
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    index = TranscriptIndex(
        db_path=args.db,
        surfaces=resolve_surfaces(args.root) if args.root else None,
    )
    res = index.read_transcript(
        conversation_id=args.conversation_id,
        around_step=args.around_step,
        before=args.before,
        after=args.after,
        include_tool_outputs=args.include_tool_outputs,
        include_thinking=args.include_thinking,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    config_path = Path(args.mcp_config).expanduser().resolve()
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if config_path.is_file():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise SystemExit(f"Expected JSON object in {config_path}")
    else:
        data = {}

    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise SystemExit(f"Expected 'mcpServers' object in {config_path}")

    launcher = _launcher_path()
    entry: dict[str, object] = {
        "command": str(launcher),
        "args": ["serve"],
    }
    if args.db:
        entry["env"] = {"ANTIGRAVITY_INDEX_DB": str(Path(args.db).expanduser().resolve())}

    servers[SERVER_NAME] = entry
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Registered MCP server '{SERVER_NAME}' in {config_path}")

    if args.with_rule:
        src_rule = _repo_root() / "rules" / RULE_FILENAME
        rules_dir = Path(args.rules_dir).expanduser().resolve()
        rules_dir.mkdir(parents=True, exist_ok=True)
        dst_rule = rules_dir / RULE_FILENAME
        shutil.copyfile(src_rule, dst_rule)
        print(f"Installed pull-only memory rule to {dst_rule}")

    print("Restart Antigravity (agy) to pick up the new MCP server.")
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    config_path = Path(args.mcp_config).expanduser().resolve()
    if config_path.is_file():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        servers = data.get("mcpServers")
        if isinstance(servers, dict) and SERVER_NAME in servers:
            del servers[SERVER_NAME]
            config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"Removed '{SERVER_NAME}' from {config_path}")
        else:
            print(f"'{SERVER_NAME}' was not registered in {config_path}")

    dst_rule = Path(args.rules_dir).expanduser().resolve() / RULE_FILENAME
    if dst_rule.is_file():
        dst_rule.unlink()
        print(f"Removed rule {dst_rule}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agy-transcript-search",
        description="Local SQLite FTS5 transcript search and MCP server for Google Antigravity.",
    )
    parser.add_argument("--db", help="Override SQLite index database path.")
    parser.add_argument(
        "--root",
        action="append",
        help="Override Antigravity root directory (repeatable).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the MCP stdio server.")
    p_serve.set_defaults(func=cmd_serve)

    p_sync = sub.add_parser("sync", help="Incrementally sync the transcript index.")
    p_sync.set_defaults(func=cmd_sync)

    p_stats = sub.add_parser("stats", help="Show index statistics.")
    p_stats.set_defaults(func=cmd_stats)

    p_search = sub.add_parser("search", help="Search past transcripts from the terminal.")
    p_search.add_argument("query", help="Search query (FTS5 or plain text).")
    p_search.add_argument("-w", "--workspace", help="Filter by workspace path substring.")
    p_search.add_argument("-r", "--role", action="append", help="Filter by role (repeatable).")
    p_search.add_argument("--since", help="Lower time bound (e.g. 7d, 2026-12-01).")
    p_search.add_argument("--until", help="Upper time bound.")
    p_search.add_argument("--include-subagents", action="store_true")
    p_search.add_argument("--max-per-session", type=int, default=2)
    p_search.add_argument("-n", "--limit", type=int, default=10)
    p_search.add_argument("--json", action="store_true", help="Output raw JSON.")
    p_search.set_defaults(func=cmd_search)

    p_list = sub.add_parser("list", help="List recent indexed sessions.")
    p_list.add_argument("-w", "--workspace", help="Filter by workspace path substring.")
    p_list.add_argument("--since", help="Lower time bound (e.g. 7d, 2026-12-01).")
    p_list.add_argument("--until", help="Upper time bound.")
    p_list.add_argument("--include-subagents", action="store_true")
    p_list.add_argument("-n", "--limit", type=int, default=20)
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_read = sub.add_parser("read", help="Read verbatim steps from a transcript.")
    p_read.add_argument("conversation_id", help="Conversation ID.")
    p_read.add_argument("--around-step", type=int, default=None)
    p_read.add_argument("--before", type=int, default=4)
    p_read.add_argument("--after", type=int, default=8)
    p_read.add_argument("--include-tool-outputs", action="store_true")
    p_read.add_argument("--include-thinking", action="store_true")
    p_read.set_defaults(func=cmd_read)

    p_install = sub.add_parser("install", help="Register the MCP server in ~/.gemini/config/mcp_config.json.")
    p_install.add_argument("--mcp-config", default=str(DEFAULT_MCP_CONFIG))
    p_install.add_argument("--rules-dir", default=str(DEFAULT_RULES_DIR))
    p_install.add_argument(
        "--with-rule",
        action="store_true",
        help="Also install the pull-only memory rule into ~/.gemini/config/rules/.",
    )
    p_install.set_defaults(func=cmd_install)

    p_uninstall = sub.add_parser("uninstall", help="Unregister the MCP server and remove the rule.")
    p_uninstall.add_argument("--mcp-config", default=str(DEFAULT_MCP_CONFIG))
    p_uninstall.add_argument("--rules-dir", default=str(DEFAULT_RULES_DIR))
    p_uninstall.set_defaults(func=cmd_uninstall)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
