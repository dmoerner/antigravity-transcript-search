"""Zero-dependency MCP stdio server exposing Antigravity transcript search tools."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from . import __version__
from .indexer import TranscriptIndex

SERVER_NAME = "antigravity-transcript-search"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_transcripts",
        "description": (
            "Full-text search (SQLite FTS5 + BM25) over past local Antigravity conversation "
            "transcripts. Automatically syncs newly appended transcript lines before querying. "
            "User prompts and assistant replies are weighted higher than raw tool outputs, while "
            "still indexing tool calls and outputs losslessly. Use read_transcript on a returned "
            "conversation_id + step_index to inspect the verbatim surrounding turns."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Search query. Supports FTS5 syntax (phrases in double quotes, AND/OR/NOT, "
                        "prefix*), and automatically falls back to safe literal matching for "
                        "paths, identifiers, or punctuation."
                    ),
                },
                "workspace": {
                    "type": "string",
                    "description": "Optional substring filter on workspace path (e.g. 'clerk_go').",
                },
                "roles": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["user", "assistant", "tool_result", "other"],
                    },
                    "description": "Optional list of roles to search. Omit to search all roles.",
                },
                "since": {
                    "type": "string",
                    "description": "Optional lower time bound: ISO date/timestamp ('2026-12-01') or relative ('7d', '24h').",
                },
                "until": {
                    "type": "string",
                    "description": "Optional upper time bound: ISO date/timestamp or relative duration.",
                },
                "include_subagents": {
                    "type": "boolean",
                    "description": "Include child subagent conversations (default: false).",
                    "default": False,
                },
                "exclude_conversation_id": {
                    "type": "string",
                    "description": "Optional conversation ID to exclude (e.g. the current conversation).",
                },
                "max_per_session": {
                    "type": "integer",
                    "description": "Maximum hits returned per conversation to preserve diversity (default: 2; 0 for unlimited).",
                    "default": 2,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum total results to return (1-50, default: 10).",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_transcript",
        "description": (
            "Read verbatim steps directly from a past Antigravity conversation's raw JSONL "
            "transcript on disk. Use after search_transcripts or list_sessions to get full "
            "uncompressed context around a matching step_index."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "conversation_id": {
                    "type": "string",
                    "description": "Conversation ID to read.",
                },
                "around_step": {
                    "type": "integer",
                    "description": "Optional step_index to center the window around. Omit to start at step 0.",
                },
                "before": {
                    "type": "integer",
                    "description": "Number of steps before around_step to include (0-50, default: 4).",
                    "default": 4,
                },
                "after": {
                    "type": "integer",
                    "description": "Number of steps after around_step to include (0-100, default: 8).",
                    "default": 8,
                },
                "include_tool_outputs": {
                    "type": "boolean",
                    "description": "Include full tool result text instead of a 240-char preview (default: false).",
                    "default": False,
                },
                "include_thinking": {
                    "type": "boolean",
                    "description": "Include assistant thinking blocks if present (default: false).",
                    "default": False,
                },
                "max_chars_per_step": {
                    "type": "integer",
                    "description": "Maximum characters returned per step (200-30000, default: 6000).",
                    "default": 6000,
                },
            },
            "required": ["conversation_id"],
        },
    },
    {
        "name": "list_sessions",
        "description": (
            "List recent Antigravity conversation sessions with their titles, workspaces, "
            "timestamps, step counts, and first user prompt. Useful for browsing recent work "
            "by project or timeframe."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {
                    "type": "string",
                    "description": "Optional substring filter on workspace path.",
                },
                "since": {
                    "type": "string",
                    "description": "Optional lower time bound: ISO date/timestamp or relative ('7d', '24h').",
                },
                "until": {
                    "type": "string",
                    "description": "Optional upper time bound.",
                },
                "include_subagents": {
                    "type": "boolean",
                    "description": "Include child subagent conversations (default: false).",
                    "default": False,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum sessions to return (1-100, default: 20).",
                    "default": 20,
                },
            },
        },
    },
    {
        "name": "query_transcripts_sql",
        "description": (
            "Run a strictly read-only SQLite query against the transcript index for custom "
            "filtering, timelines, or aggregations. Tables: "
            "sessions(conversation_id, surface, title, first_user_prompt, workspaces, "
            "parent_conversation_id, nesting_depth, started_at, updated_at, step_count, transcript_path), "
            "steps(id, conversation_id, step_index, line_no, role, step_type, created_at, model, "
            "tool_names, user_text, assistant_text, tool_text), and "
            "steps_fts(user_text, assistant_text, tool_names, tool_text) joined on steps.id = steps_fts.rowid."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "Single read-only SELECT/WITH SQLite statement.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum rows to return (1-200, default: 50).",
                    "default": 50,
                },
            },
            "required": ["sql"],
        },
    },
]


class MCPServer:
    """Minimal JSON-RPC 2.0 MCP server over stdio."""

    def __init__(self, index: TranscriptIndex) -> None:
        self.index = index

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and must not receive a response.
        if req_id is None:
            return None

        if method == "initialize":
            client_version = params.get("protocolVersion") or "2024-11-05"
            return _ok(
                req_id,
                {
                    "protocolVersion": client_version,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return _ok(req_id, {})

        if method == "tools/list":
            return _ok(req_id, {"tools": TOOLS})

        if method == "resources/list":
            return _ok(req_id, {"resources": []})

        if method == "prompts/list":
            return _ok(req_id, {"prompts": []})

        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        return _err(req_id, -32601, f"Method not found: {method}")

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _ok(
                req_id,
                _tool_result({"error": "Tool arguments must be a JSON object."}, is_error=True),
            )

        try:
            if name == "search_transcripts":
                if "query" not in args or not isinstance(args["query"], str):
                    return _ok(
                        req_id,
                        _tool_result({"error": "Missing required string parameter: query"}, is_error=True),
                    )
                result = self.index.search(
                    query=args["query"],
                    workspace=args.get("workspace"),
                    roles=args.get("roles"),
                    since=args.get("since"),
                    until=args.get("until"),
                    include_subagents=bool(args.get("include_subagents", False)),
                    exclude_conversation_id=args.get("exclude_conversation_id"),
                    max_per_session=int(args.get("max_per_session", 2)),
                    limit=int(args.get("limit", 10)),
                )
            elif name == "read_transcript":
                if "conversation_id" not in args or not isinstance(args["conversation_id"], str):
                    return _ok(
                        req_id,
                        _tool_result(
                            {"error": "Missing required string parameter: conversation_id"},
                            is_error=True,
                        ),
                    )
                result = self.index.read_transcript(
                    conversation_id=args["conversation_id"],
                    around_step=args.get("around_step"),
                    before=int(args.get("before", 4)),
                    after=int(args.get("after", 8)),
                    include_tool_outputs=bool(args.get("include_tool_outputs", False)),
                    include_thinking=bool(args.get("include_thinking", False)),
                    max_chars_per_step=int(args.get("max_chars_per_step", 6000)),
                )
            elif name == "list_sessions":
                result = self.index.list_sessions(
                    workspace=args.get("workspace"),
                    since=args.get("since"),
                    until=args.get("until"),
                    include_subagents=bool(args.get("include_subagents", False)),
                    limit=int(args.get("limit", 20)),
                )
            elif name == "query_transcripts_sql":
                if "sql" not in args or not isinstance(args["sql"], str):
                    return _ok(
                        req_id,
                        _tool_result({"error": "Missing required string parameter: sql"}, is_error=True),
                    )
                result = self.index.query_sql(
                    sql=args["sql"],
                    limit=int(args.get("limit", 50)),
                )
            else:
                return _err(req_id, -32602, f"Unknown tool: {name}")
        except Exception as exc:  # pragma: no cover - defensive boundary
            return _ok(req_id, _tool_result({"error": str(exc)}, is_error=True))

        is_error = isinstance(result, dict) and "error" in result
        return _ok(req_id, _tool_result(result, is_error=is_error))

    def serve_stdio(
        self,
        stdin: TextIO = sys.stdin,
        stdout: TextIO = sys.stdout,
    ) -> None:
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = _err(None, -32700, f"Parse error: {exc}")
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
                continue

            if not isinstance(msg, dict):
                resp = _err(None, -32600, "Invalid Request: expected JSON object")
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()


def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(payload: Any, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, indent=2, ensure_ascii=False),
            }
        ],
        "isError": is_error,
    }
