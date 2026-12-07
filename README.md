# antigravity-transcript-search

Local, zero-dependency **SQLite FTS5** transcript search and **MCP server** for Google Antigravity (`agy` CLI, Antigravity App, and Antigravity IDE).

Inspired by [The Bitter Lesson for Agent Memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory): instead of eagerly summarizing conversations into lossy memory files and injecting them into every new prompt (like Claude Code), keep your raw transcripts as an immutable log and let the agent search them on demand.

- **Fresh context by default:** Nothing is preloaded at session start.
- **Automatic & lossless:** Incrementally indexes Antigravity's native `transcript_full.jsonl` files on query (tracking byte offsets per file) with zero LLM calls and zero background daemons.
- **Zero dependencies:** Pure Python 3.10+ standard library (`sqlite3` with FTS5 + JSON-RPC 2.0 over stdio). No `pip install`, no external APIs, strictly local and read-only on your transcripts.

## Quick Install

```bash
git clone https://github.com/<you>/antigravity-transcript-search.git
cd antigravity-transcript-search

# Register the MCP server in ~/.gemini/config/mcp_config.json
# and install the pull-only global rule in ~/.gemini/config/rules/transcript-memory.md
./agy-transcript-search install --with-rule
```

Restart Antigravity (`agy`) to pick up the new MCP server.

To register only the MCP server without the global rule:

```bash
./agy-transcript-search install
```

To uninstall:

```bash
./agy-transcript-search uninstall
```

## MCP Tools Exposed

| Tool | Purpose |
| :--- | :--- |
| `search_transcripts` | BM25 full-text search over past sessions (user prompts weighted highest, then assistant replies, tool calls, and tool outputs). Supports `workspace`, `roles`, `since`/`until` (`7d`, `24h`, ISO dates), and per-session diversity caps. |
| `read_transcript` | Reads verbatim raw steps directly from `transcript_full.jsonl` around a `step_index`, with optional full tool outputs and thinking traces. |
| `list_sessions` | Browses recent conversations with titles, decoded workspace paths, timestamps, step counts, and initial prompts. |
| `query_transcripts_sql` | Runs strictly read-only SQLite queries (`mode=ro`, `PRAGMA query_only`, and an SQLite authorizer) against `sessions`, `steps`, and `steps_fts`. |

## Terminal Usage

You can also search your transcripts directly from your shell:

```bash
./agy-transcript-search sync
./agy-transcript-search stats
./agy-transcript-search list -w clerk_go
./agy-transcript-search search "oauth_token_exchange" -w clerk_go --since 14d
./agy-transcript-search read <conversation-id> --around-step 12
```

## Configuration

By default, the indexer scans any of these directories that exist:
- `~/.gemini/antigravity-cli`
- `~/.gemini/antigravity`
- `~/.gemini/antigravity-ide`

And stores its derived FTS5 index at:
- `~/.cache/antigravity-transcript-search/index.db`

Override with flags (`--db`, `--root`) or environment variables (`ANTIGRAVITY_INDEX_DB`, `ANTIGRAVITY_ROOTS`).

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## AI Disclosure

This was drafted by Gemini 4 Neon and reviewed lightly by me.

## License

MIT
