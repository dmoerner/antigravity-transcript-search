"""Unit and end-to-end tests for antigravity-transcript-search."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from antigravity_transcript_search.cli import main as cli_main
from antigravity_transcript_search.indexer import (
    TranscriptIndex,
    clean_user_content,
    decode_workspace_uris,
    normalize_timestamp,
    sanitize_fts_query,
)
from antigravity_transcript_search.mcp_server import MCPServer


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def _create_summaries_db(surface_dir: Path, rows: list[tuple]) -> None:
    db = surface_dir / "conversation_summaries.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            """
            CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                workspace_uris TEXT NOT NULL DEFAULT '',
                parent_conversation_id TEXT NOT NULL DEFAULT '',
                nesting_depth INTEGER NOT NULL DEFAULT 0,
                last_modified_time TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.executemany(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )


class HelpersTest(unittest.TestCase):
    def test_clean_user_content_unwraps_request_and_drops_metadata(self) -> None:
        raw = (
            "<USER_REQUEST>\nFix the OAuth flake\n</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-07\n</ADDITIONAL_METADATA>\n"
            "<USER_SETTINGS_CHANGE>\nModel Selection\n</USER_SETTINGS_CHANGE>"
        )
        self.assertEqual(clean_user_content(raw), "Fix the OAuth flake")

    def test_decode_workspace_uris(self) -> None:
        raw = '["file:///Users/daniel/clerk/clerk_go", "file:///Users/daniel/my%20repo"]'
        self.assertEqual(
            decode_workspace_uris(raw),
            "/Users/daniel/clerk/clerk_go, /Users/daniel/my repo",
        )

    def test_normalize_timestamp(self) -> None:
        self.assertEqual(
            normalize_timestamp("2026-12-07 20:50:56.22687+00:00"),
            "2026-12-07T20:50:56Z",
        )
        self.assertEqual(
            normalize_timestamp("2026-12-07T20:39:35Z"),
            "2026-12-07T20:39:35Z",
        )

    def test_sanitize_fts_query_handles_punctuation(self) -> None:
        self.assertEqual(
            sanitize_fts_query("clerk-production api/fapi/v1"),
            '"clerk-production" "api/fapi/v1"',
        )
        self.assertEqual(
            sanitize_fts_query('"exact phrase" AND auth*'),
            '"exact phrase" AND auth*',
        )


class IndexerAndMCPTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.surface_dir = self.tmp_dir / "antigravity-cli"
        self.db_path = self.tmp_dir / "index.db"

        # Session 1: User asks directly about oauth_token_exchange in clerk_go
        self.s1_path = (
            self.surface_dir
            / "brain"
            / "conv-1111"
            / ".system_generated"
            / "logs"
            / "transcript_full.jsonl"
        )
        _write_jsonl(
            self.s1_path,
            [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "created_at": "2026-12-05T10:00:00Z",
                    "content": "<USER_REQUEST>\nDebug clerk-production oauth_token_exchange timeout\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nignore me\n</ADDITIONAL_METADATA>",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-05T10:00:05Z",
                    "model": "gemini-test",
                    "thinking": "Internal reasoning trace about connection pooling.",
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {"CommandLine": "rg oauth_token_exchange api/fapi/v1"},
                        }
                    ],
                },
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "created_at": "2026-12-05T10:00:06Z",
                    "content": "Created At: 2026-12-05\nCompleted At: 2026-12-05\napi/fapi/v1/oauth.go:42: redisPoolTimeout = 5s",
                },
                {
                    "step_index": 3,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-05T10:00:10Z",
                    "model": "gemini-test",
                    "content": "Found it: redisPoolTimeout was 5s in api/fapi/v1/oauth.go.",
                },
            ],
        )

        # Session 2: Mentions oauth_token_exchange only in a noisy tool output (lower BM25 weight)
        self.s2_path = (
            self.surface_dir
            / "brain"
            / "conv-2222"
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        _write_jsonl(
            self.s2_path,
            [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "created_at": "2026-12-06T12:00:00Z",
                    "content": "<USER_REQUEST>\nFix CSS button spacing\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "created_at": "2026-12-06T12:00:02Z",
                    "content": "Created At: x\nCompleted At: y\nnoise " * 50 + "oauth_token_exchange",
                },
            ],
        )

        # Session 3: Child subagent conversation
        self.s3_path = (
            self.surface_dir
            / "brain"
            / "conv-sub-3333"
            / ".system_generated"
            / "logs"
            / "transcript_full.jsonl"
        )
        _write_jsonl(
            self.s3_path,
            [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "created_at": "2026-12-06T15:00:00Z",
                    "content": "Subagent investigating oauth_token_exchange",
                }
            ],
        )

        _create_summaries_db(
            self.surface_dir,
            [
                (
                    "conv-1111",
                    "OAuth Token Exchange Timeout",
                    '["file:///Users/daniel/clerk/clerk_go"]',
                    "",
                    0,
                    "2026-12-05 10:00:10+00:00",
                ),
                (
                    "conv-2222",
                    "CSS Button Fix",
                    '["file:///Users/daniel/src/webapp"]',
                    "",
                    0,
                    "2026-12-06 12:00:02+00:00",
                ),
                (
                    "conv-sub-3333",
                    "OAuth Subagent",
                    '["file:///Users/daniel/clerk/clerk_go"]',
                    "conv-1111",
                    1,
                    "2026-12-06 15:00:00+00:00",
                ),
            ],
        )

        self.index = TranscriptIndex(
            db_path=self.db_path,
            surfaces=[("antigravity-cli", self.surface_dir)],
            sync_debounce_seconds=0.0,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sync_incremental_append_partial_line_and_delete(self) -> None:
        st1 = self.index.sync()
        self.assertEqual(st1.scanned_files, 3)
        self.assertEqual(st1.updated_files, 3)
        self.assertEqual(st1.new_steps, 7)

        # Second sync with no file changes does zero work.
        st2 = self.index.sync()
        self.assertEqual(st2.updated_files, 0)
        self.assertEqual(st2.new_steps, 0)

        # Append a complete line + an incomplete trailing JSON line.
        with self.s1_path.open("ab") as f:
            f.write(
                (
                    json.dumps(
                        {
                            "step_index": 4,
                            "source": "USER_EXPLICIT",
                            "type": "USER_INPUT",
                            "created_at": "2026-12-05T10:05:00Z",
                            "content": "<USER_REQUEST>\nCheck zebra_sentinel_token\n</USER_REQUEST>",
                        }
                    )
                    + "\n"
                ).encode("utf-8")
            )
            f.write(b'{"step_index": 5, "type": "USER_INPUT", "content": "incomplete')

        st3 = self.index.sync()
        self.assertEqual(st3.updated_files, 1)
        self.assertEqual(st3.new_steps, 1)
        res = self.index.search("zebra_sentinel_token")
        self.assertEqual(res["total_returned"], 1)

        # Complete the partial line and verify it gets ingested on the next sync.
        with self.s1_path.open("ab") as f:
            f.write(b' giraffe_completed_token"}\n')
        st4 = self.index.sync()
        self.assertEqual(st4.updated_files, 1)
        self.assertEqual(st4.new_steps, 1)
        self.assertEqual(self.index.search("giraffe_completed_token")["total_returned"], 1)

        # Delete session 2 and verify it is pruned.
        self.s2_path.unlink()
        st5 = self.index.sync()
        self.assertEqual(st5.removed_files, 1)
        self.assertEqual(self.index.search("CSS button")["total_returned"], 0)

    def test_bm25_weights_user_higher_than_tool_output_and_filters_subagents(self) -> None:
        self.index.sync()
        res = self.index.search("oauth_token_exchange")
        # conv-1111 matches in step 0 (user) and step 1 (tool_call args), plus conv-2222 step 1.
        self.assertEqual(res["total_returned"], 3)
        # User prompt in conv-1111 must outrank tool_result in conv-2222.
        self.assertEqual(res["results"][0]["conversation_id"], "conv-1111")
        self.assertEqual(res["results"][0]["role"], "user")
        self.assertEqual(res["results"][0]["title"], "OAuth Token Exchange Timeout")
        self.assertEqual(res["results"][-1]["conversation_id"], "conv-2222")

        # max_per_session=1 collapses to one best hit per conversation.
        res_dedup = self.index.search("oauth_token_exchange", max_per_session=1)
        self.assertEqual(
            [r["conversation_id"] for r in res_dedup["results"]],
            ["conv-1111", "conv-2222"],
        )

        # Subagent excluded by default, included when requested.
        res_with_sub = self.index.search("oauth_token_exchange", include_subagents=True)
        cids = {r["conversation_id"] for r in res_with_sub["results"]}
        self.assertIn("conv-sub-3333", cids)

        # Workspace filter works.
        res_ws = self.index.search("oauth_token_exchange", workspace="clerk_go")
        self.assertEqual({r["conversation_id"] for r in res_ws["results"]}, {"conv-1111"})

        # Punctuation / hyphen / path queries work accurately (not treated as FTS5 NOT).
        res_hyphen = self.index.search("clerk-production")
        self.assertEqual(res_hyphen["total_returned"], 1)
        self.assertEqual(res_hyphen["results"][0]["step_index"], 0)

        res_path = self.index.search("api/fapi/v1")
        self.assertGreaterEqual(res_path["total_returned"], 1)

        res_or = self.index.search("clerk-production OR api/fapi/v1")
        self.assertGreaterEqual(res_or["total_returned"], 2)

    def test_read_transcript_verbatim_window_and_flags(self) -> None:
        self.index.sync()
        out = self.index.read_transcript(
            "conv-1111",
            around_step=2,
            before=1,
            after=1,
            include_tool_outputs=False,
            include_thinking=False,
        )
        self.assertEqual(out["total_steps"], 4)
        self.assertEqual([s["step_index"] for s in out["steps"]], [1, 2, 3])
        self.assertNotIn("thinking", out["steps"][0])
        self.assertIn("content_preview", out["steps"][1])

        out_full = self.index.read_transcript(
            "conv-1111",
            around_step=2,
            before=1,
            after=1,
            include_tool_outputs=True,
            include_thinking=True,
        )
        self.assertIn("connection pooling", out_full["steps"][0]["thinking"])
        self.assertIn("redisPoolTimeout = 5s", out_full["steps"][1]["content"])

    def test_query_sql_allows_select_and_blocks_writes(self) -> None:
        self.index.sync()
        ok = self.index.query_sql(
            "SELECT conversation_id, step_count FROM sessions ORDER BY conversation_id"
        )
        self.assertEqual(ok["row_count"], 3)

        for forbidden in (
            "DELETE FROM sessions",
            "DROP TABLE sessions",
            "INSERT INTO meta VALUES ('x', 'y')",
            "PRAGMA journal_mode = DELETE",
            "SELECT 1; DROP TABLE sessions",
        ):
            bad = self.index.query_sql(forbidden)
            self.assertIn("error", bad, f"Expected error for: {forbidden}")

    def test_mcp_stdio_end_to_end_subprocess(self) -> None:
        launcher = Path(__file__).resolve().parent.parent / "agy-transcript-search"
        proc = subprocess.Popen(
            [
                sys.executable,
                str(launcher),
                "--db",
                str(self.db_path),
                "--root",
                str(self.surface_dir),
                "serve",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def rpc(payload: dict) -> dict | None:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            if "id" not in payload:
                return None
            line = proc.stdout.readline()
            return json.loads(line)

        try:
            init_resp = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26"},
                }
            )
            assert init_resp is not None
            self.assertEqual(init_resp["result"]["protocolVersion"], "2025-03-26")

            rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})

            tools_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            assert tools_resp is not None
            tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
            self.assertEqual(
                tool_names,
                [
                    "search_transcripts",
                    "read_transcript",
                    "list_sessions",
                    "query_transcripts_sql",
                ],
            )

            search_resp = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "search_transcripts",
                        "arguments": {"query": "redisPoolTimeout", "workspace": "clerk_go"},
                    },
                }
            )
            assert search_resp is not None
            self.assertFalse(search_resp["result"]["isError"])
            payload = json.loads(search_resp["result"]["content"][0]["text"])
            self.assertEqual(payload["results"][0]["conversation_id"], "conv-1111")
        finally:
            proc.stdin.close()
            stderr = proc.stderr.read() if proc.stderr else ""
            proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0, f"Unexpected stderr: {stderr}")

    def test_install_and_uninstall_preserve_existing_mcp_servers(self) -> None:
        cfg = self.tmp_dir / "mcp_config.json"
        rules_dir = self.tmp_dir / "rules"
        cfg.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "executor": {"disabled": False, "serverUrl": "https://example.com/mcp"}
                    }
                }
            ),
            encoding="utf-8",
        )

        rc = cli_main(
            [
                "install",
                "--mcp-config",
                str(cfg),
                "--rules-dir",
                str(rules_dir),
                "--with-rule",
            ]
        )
        self.assertEqual(rc, 0)
        installed = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertIn("executor", installed["mcpServers"])
        self.assertIn("antigravity-transcript-search", installed["mcpServers"])
        self.assertTrue((rules_dir / "transcript-memory.md").is_file())

        rc = cli_main(
            ["uninstall", "--mcp-config", str(cfg), "--rules-dir", str(rules_dir)]
        )
        self.assertEqual(rc, 0)
        after = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertIn("executor", after["mcpServers"])
        self.assertNotIn("antigravity-transcript-search", after["mcpServers"])
        self.assertFalse((rules_dir / "transcript-memory.md").exists())


if __name__ == "__main__":
    unittest.main()
