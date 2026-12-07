# Past Transcript Memory (Pull-Only)

You have access to the `antigravity-transcript-search` MCP tools (`search_transcripts`, `read_transcript`, `list_sessions`, `query_transcripts_sql`) to search past local Antigravity sessions on demand.

- **Default to a fresh context:** Do not proactively search past transcripts on every task or at session start.
- **Search when prior context actually helps:** Call `search_transcripts` (filtered by `workspace` when relevant) when the user references earlier work, asks why a past decision was made, or when you hit a recurring project/tooling/debugging issue that was likely solved before.
- **Read raw context, not just snippets:** When a search hit looks relevant, call `read_transcript` around its `step_index` to inspect the exact prior exchange before relying on it.
