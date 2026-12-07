"""Incremental SQLite FTS5 indexer and reader for Antigravity transcripts."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

DEFAULT_SURFACES = (
    ("antigravity-cli", Path.home() / ".gemini" / "antigravity-cli"),
    ("antigravity", Path.home() / ".gemini" / "antigravity"),
    ("antigravity-ide", Path.home() / ".gemini" / "antigravity-ide"),
)

DEFAULT_DB_PATH = (
    Path.home() / ".cache" / "antigravity-transcript-search" / "index.db"
)

SCHEMA_VERSION = 1

# Cap per-step tool output indexed in FTS5 so massive file dumps do not bloat
# the SQLite file. Full raw content remains available on disk via read_transcript.
MAX_TOOL_INDEX_CHARS = 16_384
MAX_TOOL_ARGS_INDEX_CHARS = 2_048
MAX_OTHER_INDEX_CHARS = 8_192

_USER_REQUEST_RE = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL
)
_STRIP_BLOCKS_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>.*?</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>",
    re.DOTALL,
)
_TOOL_HEADER_RE = re.compile(
    r"^(?:Created At: [^\n]*\n)?(?:Completed At: [^\n]*\n)?",
)
_RELATIVE_TIME_RE = re.compile(r"^(\d+)\s*([smhdw])$", re.IGNORECASE)


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexed_files (
    file_path TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    surface TEXT NOT NULL,
    mtime_ns INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    byte_offset INTEGER NOT NULL,
    line_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    conversation_id TEXT PRIMARY KEY,
    surface TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    first_user_prompt TEXT NOT NULL DEFAULT '',
    workspaces TEXT NOT NULL DEFAULT '',
    parent_conversation_id TEXT NOT NULL DEFAULT '',
    nesting_depth INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    step_count INTEGER NOT NULL DEFAULT 0,
    transcript_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    line_no INTEGER NOT NULL,
    role TEXT NOT NULL,
    step_type TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    tool_names TEXT NOT NULL DEFAULT '',
    user_text TEXT NOT NULL DEFAULT '',
    assistant_text TEXT NOT NULL DEFAULT '',
    tool_text TEXT NOT NULL DEFAULT '',
    UNIQUE(conversation_id, line_no)
);

CREATE INDEX IF NOT EXISTS idx_steps_conv_step
    ON steps(conversation_id, step_index);
CREATE INDEX IF NOT EXISTS idx_steps_created_at
    ON steps(created_at);
CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
    ON sessions(updated_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS steps_fts USING fts5(
    user_text,
    assistant_text,
    tool_names,
    tool_text,
    content='steps',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS steps_ai AFTER INSERT ON steps BEGIN
    INSERT INTO steps_fts(rowid, user_text, assistant_text, tool_names, tool_text)
    VALUES (new.id, new.user_text, new.assistant_text, new.tool_names, new.tool_text);
END;

CREATE TRIGGER IF NOT EXISTS steps_ad AFTER DELETE ON steps BEGIN
    INSERT INTO steps_fts(steps_fts, rowid, user_text, assistant_text, tool_names, tool_text)
    VALUES ('delete', old.id, old.user_text, old.assistant_text, old.tool_names, old.tool_text);
END;

CREATE TRIGGER IF NOT EXISTS steps_au AFTER UPDATE ON steps BEGIN
    INSERT INTO steps_fts(steps_fts, rowid, user_text, assistant_text, tool_names, tool_text)
    VALUES ('delete', old.id, old.user_text, old.assistant_text, old.tool_names, old.tool_text);
    INSERT INTO steps_fts(rowid, user_text, assistant_text, tool_names, tool_text)
    VALUES (new.id, new.user_text, new.assistant_text, new.tool_names, new.tool_text);
END;
"""


@dataclass
class SyncStats:
    scanned_files: int = 0
    updated_files: int = 0
    new_steps: int = 0
    removed_files: int = 0
    elapsed_ms: float = 0.0


def normalize_timestamp(raw: str | None) -> str:
    """Normalize ISO/SQLite timestamp strings into sortable UTC ISO-8601."""
    if not raw:
        return ""
    s = raw.strip()
    if not s:
        return ""
    # Handle SQLite 'YYYY-MM-DD HH:MM:SS.fff+00:00' and ISO 'Z' formats.
    iso_candidate = s.replace(" ", "T", 1)
    if iso_candidate.endswith("Z"):
        iso_candidate = iso_candidate[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return s


def parse_time_filter(value: str | None) -> str | None:
    """Parse an ISO date/timestamp or relative duration like '7d', '24h' into UTC ISO-8601."""
    if not value:
        return None
    s = value.strip()
    if not s:
        return None
    m = _RELATIVE_TIME_RE.match(s)
    if m:
        amount = int(m.group(1))
        unit = m.group(2).lower()
        delta_map = {
            "s": timedelta(seconds=amount),
            "m": timedelta(minutes=amount),
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
            "w": timedelta(weeks=amount),
        }
        dt = datetime.now(timezone.utc) - delta_map[unit]
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    # Bare date 'YYYY-MM-DD'
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return f"{s}T00:00:00Z"
    return normalize_timestamp(s)


def clean_user_content(raw: str) -> str:
    """Extract the user's actual request text, stripping wrapper/metadata tags."""
    if not raw:
        return ""
    matches = _USER_REQUEST_RE.findall(raw)
    if matches:
        return "\n\n".join(m.strip() for m in matches if m.strip())
    cleaned = _STRIP_BLOCKS_RE.sub("", raw)
    return cleaned.strip()


def clean_tool_output(raw: str) -> str:
    """Strip repetitive Created At / Completed At timestamps from tool outputs."""
    if not raw:
        return ""
    return _TOOL_HEADER_RE.sub("", raw, count=1).strip()


def decode_workspace_uris(raw: str | None) -> str:
    """Decode Antigravity's workspace_uris JSON array into clean filesystem paths."""
    if not raw:
        return ""
    paths: list[str] = []
    try:
        items = json.loads(raw)
        if isinstance(items, str):
            items = [items]
    except (ValueError, TypeError):
        items = [raw]
    if not isinstance(items, list):
        return ""
    for item in items:
        if not isinstance(item, str) or not item.strip():
            continue
        parsed = urlparse(item.strip())
        if parsed.scheme == "file":
            paths.append(unquote(parsed.path))
        else:
            paths.append(item.strip())
    return ", ".join(dict.fromkeys(paths))


def format_tool_calls_summary(tool_calls: Any, max_chars: int = MAX_TOOL_ARGS_INDEX_CHARS) -> tuple[str, str]:
    """Return (comma_separated_names, concise_args_text) for a step's tool_calls."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return "", ""
    names: list[str] = []
    parts: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        name = str(tc.get("name") or "").strip()
        if name:
            names.append(name)
        args = tc.get("args")
        if isinstance(args, dict) and args:
            arg_pieces: list[str] = []
            for k, v in args.items():
                v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                if len(v_str) > 300:
                    v_str = v_str[:300] + "..."
                arg_pieces.append(f"{k}={v_str}")
            parts.append(f"{name}({', '.join(arg_pieces)})")
        elif name:
            parts.append(f"{name}()")
    names_str = ", ".join(dict.fromkeys(names))
    args_str = "\n".join(parts)
    if len(args_str) > max_chars:
        args_str = args_str[:max_chars]
    return names_str, args_str


def parse_transcript_record(record: dict[str, Any], line_no: int) -> dict[str, Any]:
    """Normalize one JSONL transcript object into a database row dict."""
    step_index_raw = record.get("step_index")
    step_index = int(step_index_raw) if isinstance(step_index_raw, int) else line_no - 1
    source = str(record.get("source") or "")
    step_type = str(record.get("type") or "")
    created_at = normalize_timestamp(record.get("created_at"))
    model = str(record.get("model") or "")
    content = record.get("content")
    content_str = content if isinstance(content, str) else (
        json.dumps(content, ensure_ascii=False) if content is not None else ""
    )

    user_text = ""
    assistant_text = ""
    tool_names = ""
    tool_text = ""

    if step_type == "USER_INPUT" or source == "USER_EXPLICIT":
        role = "user"
        user_text = clean_user_content(content_str)
    elif step_type == "PLANNER_RESPONSE":
        role = "assistant"
        assistant_text = content_str.strip()
        tool_names, tool_args_text = format_tool_calls_summary(record.get("tool_calls"))
        tool_text = tool_args_text
    elif step_type == "GENERIC":
        role = "tool_result"
        tool_text = clean_tool_output(content_str)[:MAX_TOOL_INDEX_CHARS]
    else:
        role = "other"
        tool_text = content_str.strip()[:MAX_OTHER_INDEX_CHARS]

    return {
        "step_index": step_index,
        "line_no": line_no,
        "role": role,
        "step_type": step_type,
        "created_at": created_at,
        "model": model,
        "tool_names": tool_names,
        "user_text": user_text,
        "assistant_text": assistant_text,
        "tool_text": tool_text,
    }


_FTS_COLUMNS = frozenset({"user_text", "assistant_text", "tool_names", "tool_text"})


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 query while preserving FTS5 operators."""
    tokens = re.findall(r'"[^"]+"|\(|\)|\S+', query)
    safe_parts: list[str] = []
    for tok in tokens:
        if tok in ("(", ")"):
            safe_parts.append(tok)
            continue
        upper = tok.upper()
        if upper in ("AND", "OR", "NOT"):
            safe_parts.append(upper)
            continue
        if tok.startswith('"') and tok.endswith('"') and len(tok) >= 2:
            inner = tok[1:-1].replace('"', '""')
            safe_parts.append(f'"{inner}"')
            continue
        # Preserve explicit FTS5 column filters like user_text:oauth or assistant_text:"foo bar".
        if ":" in tok:
            col, rest = tok.split(":", 1)
            if col in _FTS_COLUMNS and rest:
                if re.fullmatch(r"[A-Za-z0-9_]+\*?", rest):
                    safe_parts.append(tok)
                else:
                    escaped_rest = rest.replace('"', '""')
                    safe_parts.append(f'{col}:"{escaped_rest}"')
                continue
        # Preserve plain words and trailing prefix wildcards.
        if re.fullmatch(r"[A-Za-z0-9_]+\*?", tok):
            safe_parts.append(tok)
            continue
        escaped = tok.replace('"', '""')
        safe_parts.append(f'"{escaped}"')
    # Strip leading/trailing boolean operators that would still be invalid.
    while safe_parts and safe_parts[0] in ("AND", "OR", "NOT"):
        safe_parts.pop(0)
    while safe_parts and safe_parts[-1] in ("AND", "OR", "NOT"):
        safe_parts.pop()
    return " ".join(safe_parts)


def resolve_surfaces(roots: list[str] | None = None) -> list[tuple[str, Path]]:
    """Resolve configured Antigravity root directories."""
    if roots:
        resolved: list[tuple[str, Path]] = []
        for r in roots:
            p = Path(r).expanduser().resolve()
            resolved.append((p.name, p))
        return resolved

    env_roots = os.environ.get("ANTIGRAVITY_ROOTS", "").strip()
    if env_roots:
        resolved = []
        for entry in env_roots.split(os.pathsep):
            entry = entry.strip()
            if entry:
                p = Path(entry).expanduser().resolve()
                resolved.append((p.name, p))
        return resolved

    return [(name, path) for name, path in DEFAULT_SURFACES]


def _load_surface_summaries(surface_dir: Path) -> dict[str, dict[str, Any]]:
    """Best-effort read-only metadata load from Antigravity's conversation_summaries.db."""
    summary_db = surface_dir / "conversation_summaries.db"
    if not summary_db.is_file():
        return {}
    result: dict[str, dict[str, Any]] = {}
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(
            f"file:{summary_db}?mode=ro",
            uri=True,
            timeout=1.0,
        )
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT conversation_id, title, workspace_uris,
                   parent_conversation_id, nesting_depth, last_modified_time
            FROM conversation_summaries
            """
        )
        for row in cur:
            cid = str(row["conversation_id"])
            result[cid] = {
                "title": str(row["title"] or "").strip(),
                "workspaces": decode_workspace_uris(row["workspace_uris"]),
                "parent_conversation_id": str(row["parent_conversation_id"] or "").strip(),
                "nesting_depth": int(row["nesting_depth"] or 0),
                "last_modified_time": normalize_timestamp(row["last_modified_time"]),
            }
    except sqlite3.Error:
        # Never fail indexing if Antigravity's internal DB is absent, locked, or changed.
        return {}
    finally:
        if conn is not None:
            conn.close()
    return result


class TranscriptIndex:
    """SQLite FTS5 index over local Antigravity conversation transcripts."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        surfaces: list[tuple[str, Path]] | None = None,
        sync_debounce_seconds: float = 2.0,
    ) -> None:
        env_db = os.environ.get("ANTIGRAVITY_INDEX_DB", "").strip()
        if db_path is not None:
            self.db_path = Path(db_path).expanduser().resolve()
        elif env_db:
            self.db_path = Path(env_db).expanduser().resolve()
        else:
            self.db_path = DEFAULT_DB_PATH

        self.surfaces = surfaces if surfaces is not None else resolve_surfaces()
        self.sync_debounce_seconds = sync_debounce_seconds
        self._last_sync_monotonic: float = 0.0

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _connect_readonly(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")

        def authorizer(action: int, arg1: Any, arg2: Any, db_name: Any, trigger: Any) -> int:
            if action in (
                sqlite3.SQLITE_SELECT,
                sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION,
                sqlite3.SQLITE_RECURSIVE,
            ):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_authorizer(authorizer)
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is None or row["value"] != str(SCHEMA_VERSION):
                # Rebuild cleanly if schema version changed.
                if row is not None:
                    conn.executescript(
                        """
                        DELETE FROM indexed_files;
                        DELETE FROM sessions;
                        DELETE FROM steps;
                        INSERT INTO steps_fts(steps_fts) VALUES('rebuild');
                        """
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )

    def _discover_transcripts(self) -> list[tuple[str, str, Path]]:
        """Discover (surface_name, conversation_id, transcript_path) tuples."""
        found: list[tuple[str, str, Path]] = []
        for surface_name, surface_dir in self.surfaces:
            brain_dir = surface_dir / "brain"
            if not brain_dir.is_dir():
                continue
            try:
                entries = sorted(brain_dir.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for conv_dir in entries:
                if not conv_dir.is_dir():
                    continue
                logs_dir = conv_dir / ".system_generated" / "logs"
                full_path = logs_dir / "transcript_full.jsonl"
                compact_path = logs_dir / "transcript.jsonl"
                if full_path.is_file():
                    found.append((surface_name, conv_dir.name, full_path))
                elif compact_path.is_file():
                    found.append((surface_name, conv_dir.name, compact_path))
        return found

    def maybe_sync(self, force: bool = False) -> SyncStats | None:
        now = time.monotonic()
        if not force and (now - self._last_sync_monotonic) < self.sync_debounce_seconds:
            return None
        return self.sync()

    def sync(self) -> SyncStats:
        """Incrementally index new or modified Antigravity transcript files."""
        t0 = time.monotonic()
        stats = SyncStats()

        discovered = self._discover_transcripts()
        stats.scanned_files = len(discovered)

        # Load best-effort session metadata per surface once per sync.
        summaries_by_surface: dict[str, dict[str, Any]] = {}
        for surface_name, surface_dir in self.surfaces:
            if surface_dir.is_dir():
                summaries_by_surface[surface_name] = _load_surface_summaries(surface_dir)

        current_paths: set[str] = set()

        with self._connect() as conn:
            existing_rows = {
                row["file_path"]: dict(row)
                for row in conn.execute("SELECT * FROM indexed_files")
            }

            for surface_name, conv_id, path in discovered:
                path_str = str(path)
                current_paths.add(path_str)
                try:
                    st = path.stat()
                except OSError:
                    continue

                prev = existing_rows.get(path_str)
                summary = summaries_by_surface.get(surface_name, {}).get(conv_id, {})

                file_unchanged = (
                    prev is not None
                    and prev["mtime_ns"] == st.st_mtime_ns
                    and prev["size_bytes"] == st.st_size
                )
                if file_unchanged:
                    # Still refresh title/workspace if Antigravity generated a title after indexing.
                    if summary:
                        conn.execute(
                            """
                            UPDATE sessions
                            SET title = CASE WHEN ? != '' THEN ? ELSE title END,
                                workspaces = CASE WHEN ? != '' THEN ? ELSE workspaces END,
                                parent_conversation_id = CASE WHEN ? != '' THEN ? ELSE parent_conversation_id END,
                                nesting_depth = CASE WHEN ? > 0 THEN ? ELSE nesting_depth END
                            WHERE conversation_id = ?
                              AND (title != ? OR workspaces != ? OR parent_conversation_id != ?)
                            """,
                            (
                                summary["title"],
                                summary["title"],
                                summary["workspaces"],
                                summary["workspaces"],
                                summary["parent_conversation_id"],
                                summary["parent_conversation_id"],
                                summary["nesting_depth"],
                                summary["nesting_depth"],
                                conv_id,
                                summary["title"],
                                summary["workspaces"],
                                summary["parent_conversation_id"],
                            ),
                        )
                    continue

                # Determine whether to append incrementally or reindex from byte 0.
                if prev is not None and st.st_size >= prev["byte_offset"]:
                    start_offset = int(prev["byte_offset"])
                    start_line = int(prev["line_count"])
                else:
                    start_offset = 0
                    start_line = 0
                    conn.execute("DELETE FROM steps WHERE conversation_id = ?", (conv_id,))

                new_offset, new_line_count, inserted = self._ingest_file_chunk(
                    conn=conn,
                    conv_id=conv_id,
                    path=path,
                    start_offset=start_offset,
                    start_line=start_line,
                )

                conn.execute(
                    """
                    INSERT OR REPLACE INTO indexed_files(
                        file_path, conversation_id, surface,
                        mtime_ns, size_bytes, byte_offset, line_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        path_str,
                        conv_id,
                        surface_name,
                        st.st_mtime_ns,
                        st.st_size,
                        new_offset,
                        new_line_count,
                    ),
                )

                self._refresh_session_row(
                    conn=conn,
                    conv_id=conv_id,
                    surface_name=surface_name,
                    transcript_path=path_str,
                    summary=summary,
                    fallback_mtime=datetime.fromtimestamp(
                        st.st_mtime, tz=timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                )
                stats.updated_files += 1
                stats.new_steps += inserted

            # Prune deleted transcript files.
            for old_path, old_info in existing_rows.items():
                if old_path not in current_paths:
                    old_conv = old_info["conversation_id"]
                    conn.execute("DELETE FROM indexed_files WHERE file_path = ?", (old_path,))
                    still_exists = conn.execute(
                        "SELECT 1 FROM indexed_files WHERE conversation_id = ? LIMIT 1",
                        (old_conv,),
                    ).fetchone()
                    if still_exists is None:
                        conn.execute("DELETE FROM steps WHERE conversation_id = ?", (old_conv,))
                        conn.execute("DELETE FROM sessions WHERE conversation_id = ?", (old_conv,))
                    stats.removed_files += 1

        self._last_sync_monotonic = time.monotonic()
        stats.elapsed_ms = round((self._last_sync_monotonic - t0) * 1000.0, 2)
        return stats

    def _ingest_file_chunk(
        self,
        conn: sqlite3.Connection,
        conv_id: str,
        path: Path,
        start_offset: int,
        start_line: int,
    ) -> tuple[int, int, int]:
        """Read newly appended JSONL lines starting at byte offset and insert into steps."""
        rows_to_insert: list[tuple[Any, ...]] = []
        line_no = start_line
        last_complete_offset = start_offset

        try:
            with path.open("rb") as f:
                f.seek(start_offset)
                while True:
                    raw_line = f.readline()
                    if not raw_line:
                        break
                    # If the file is currently being written and lacks a trailing newline,
                    # wait until the next sync to avoid indexing a partial JSON line.
                    if not raw_line.endswith(b"\n"):
                        try:
                            json.loads(raw_line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            break
                    last_complete_offset = f.tell()
                    line_no += 1

                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        record = json.loads(stripped.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict):
                        continue

                    parsed = parse_transcript_record(record, line_no)
                    rows_to_insert.append(
                        (
                            conv_id,
                            parsed["step_index"],
                            parsed["line_no"],
                            parsed["role"],
                            parsed["step_type"],
                            parsed["created_at"],
                            parsed["model"],
                            parsed["tool_names"],
                            parsed["user_text"],
                            parsed["assistant_text"],
                            parsed["tool_text"],
                        )
                    )
        except OSError:
            return start_offset, start_line, 0

        if rows_to_insert:
            conn.executemany(
                """
                INSERT OR REPLACE INTO steps(
                    conversation_id, step_index, line_no, role, step_type,
                    created_at, model, tool_names, user_text, assistant_text, tool_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

        return last_complete_offset, line_no, len(rows_to_insert)

    def _refresh_session_row(
        self,
        conn: sqlite3.Connection,
        conv_id: str,
        surface_name: str,
        transcript_path: str,
        summary: dict[str, Any],
        fallback_mtime: str,
    ) -> None:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS cnt,
                MIN(CASE WHEN created_at != '' THEN created_at END) AS first_ts,
                MAX(CASE WHEN created_at != '' THEN created_at END) AS last_ts
            FROM steps
            WHERE conversation_id = ?
            """,
            (conv_id,),
        ).fetchone()

        first_prompt_row = conn.execute(
            """
            SELECT user_text FROM steps
            WHERE conversation_id = ? AND role = 'user' AND user_text != ''
            ORDER BY step_index ASC, line_no ASC
            LIMIT 1
            """,
            (conv_id,),
        ).fetchone()

        first_prompt = (
            first_prompt_row["user_text"].replace("\n", " ").strip()[:300]
            if first_prompt_row is not None
            else ""
        )
        title = summary.get("title") or (first_prompt[:80] if first_prompt else conv_id)
        workspaces = summary.get("workspaces", "")
        parent_id = summary.get("parent_conversation_id", "")
        nesting_depth = int(summary.get("nesting_depth", 0))
        started_at = (agg["first_ts"] if agg and agg["first_ts"] else "") or fallback_mtime
        updated_at = (
            (agg["last_ts"] if agg and agg["last_ts"] else "")
            or summary.get("last_modified_time")
            or fallback_mtime
        )
        step_count = int(agg["cnt"]) if agg else 0

        conn.execute(
            """
            INSERT OR REPLACE INTO sessions(
                conversation_id, surface, title, first_user_prompt,
                workspaces, parent_conversation_id, nesting_depth,
                started_at, updated_at, step_count, transcript_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conv_id,
                surface_name,
                title,
                first_prompt,
                workspaces,
                parent_id,
                nesting_depth,
                started_at,
                updated_at,
                step_count,
                transcript_path,
            ),
        )

    def search(
        self,
        query: str,
        workspace: str | None = None,
        roles: list[str] | None = None,
        since: str | None = None,
        until: str | None = None,
        include_subagents: bool = False,
        exclude_conversation_id: str | None = None,
        max_per_session: int = 2,
        limit: int = 10,
    ) -> dict[str, Any]:
        """BM25 full-text search across indexed transcripts."""
        self.maybe_sync()
        cleaned_query = query.strip()
        if not cleaned_query:
            return {"query": query, "results": [], "total_returned": 0}

        limit = max(1, min(int(limit), 50))
        max_per_session = max(0, int(max_per_session))
        candidate_limit = limit * 6 if max_per_session > 0 else limit

        since_ts = parse_time_filter(since)
        until_ts = parse_time_filter(until)

        where_clauses = ["steps_fts MATCH ?"]
        params: list[Any] = []

        if workspace:
            where_clauses.append("LOWER(sess.workspaces) LIKE ?")
            params.append(f"%{workspace.strip().lower()}%")
        if roles:
            valid_roles = [r.strip().lower() for r in roles if r.strip()]
            if valid_roles:
                placeholders = ",".join("?" for _ in valid_roles)
                where_clauses.append(f"s.role IN ({placeholders})")
                params.extend(valid_roles)
        if since_ts:
            where_clauses.append("(s.created_at >= ? OR (s.created_at = '' AND sess.updated_at >= ?))")
            params.extend([since_ts, since_ts])
        if until_ts:
            where_clauses.append("(s.created_at <= ? OR (s.created_at = '' AND sess.updated_at <= ?))")
            params.extend([until_ts, until_ts])
        if not include_subagents:
            where_clauses.append("sess.parent_conversation_id = ''")
        if exclude_conversation_id:
            where_clauses.append("s.conversation_id != ?")
            params.append(exclude_conversation_id.strip())

        sql = f"""
            SELECT
                s.conversation_id,
                sess.surface,
                sess.title,
                sess.workspaces,
                sess.updated_at AS session_updated_at,
                s.step_index,
                s.line_no,
                s.role,
                s.step_type,
                s.created_at,
                s.tool_names,
                bm25(steps_fts, 10.0, 6.0, 4.0, 1.0) AS score,
                snippet(steps_fts, 0, '>>>', '<<<', '...', 28) AS user_snippet,
                snippet(steps_fts, 1, '>>>', '<<<', '...', 28) AS assistant_snippet,
                snippet(steps_fts, 2, '>>>', '<<<', '...', 16) AS tool_names_snippet,
                snippet(steps_fts, 3, '>>>', '<<<', '...', 28) AS tool_snippet
            FROM steps_fts
            JOIN steps s ON s.id = steps_fts.rowid
            JOIN sessions sess ON sess.conversation_id = s.conversation_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY score ASC, s.created_at DESC
            LIMIT ?
        """

        used_query = sanitize_fts_query(cleaned_query)
        if not used_query:
            return {"query": query, "results": [], "total_returned": 0}
        with self._connect() as conn:
            try:
                rows = conn.execute(sql, [used_query, *params, candidate_limit]).fetchall()
            except sqlite3.OperationalError:
                # Final fallback: quote the entire raw string as a literal phrase.
                escaped_all = cleaned_query.replace('"', '""')
                used_query = f'"{escaped_all}"'
                rows = conn.execute(sql, [used_query, *params, candidate_limit]).fetchall()

        results: list[dict[str, Any]] = []
        per_session_counts: dict[str, int] = {}

        for row in rows:
            cid = row["conversation_id"]
            if max_per_session > 0:
                cnt = per_session_counts.get(cid, 0)
                if cnt >= max_per_session:
                    continue
                per_session_counts[cid] = cnt + 1

            # Choose the highest-priority column that actually has a highlight marker.
            snippets = [
                row["user_snippet"] or "",
                row["assistant_snippet"] or "",
                row["tool_names_snippet"] or "",
                row["tool_snippet"] or "",
            ]
            chosen = next((s for s in snippets if ">>>" in s), "")
            if not chosen:
                chosen = next((s for s in snippets if s.strip()), "")

            results.append(
                {
                    "conversation_id": cid,
                    "surface": row["surface"],
                    "title": row["title"],
                    "workspaces": row["workspaces"],
                    "step_index": row["step_index"],
                    "line_no": row["line_no"],
                    "role": row["role"],
                    "created_at": row["created_at"] or row["session_updated_at"],
                    "tool_names": row["tool_names"],
                    "score": round(float(row["score"]), 4),
                    "snippet": chosen,
                }
            )
            if len(results) >= limit:
                break

        return {
            "query": used_query,
            "total_returned": len(results),
            "results": results,
        }

    def list_sessions(
        self,
        workspace: str | None = None,
        since: str | None = None,
        until: str | None = None,
        include_subagents: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List recent indexed Antigravity sessions."""
        self.maybe_sync()
        limit = max(1, min(int(limit), 100))
        since_ts = parse_time_filter(since)
        until_ts = parse_time_filter(until)

        where_clauses = ["1=1"]
        params: list[Any] = []
        if workspace:
            where_clauses.append("LOWER(workspaces) LIKE ?")
            params.append(f"%{workspace.strip().lower()}%")
        if since_ts:
            where_clauses.append("updated_at >= ?")
            params.append(since_ts)
        if until_ts:
            where_clauses.append("updated_at <= ?")
            params.append(until_ts)
        if not include_subagents:
            where_clauses.append("parent_conversation_id = ''")

        sql = f"""
            SELECT conversation_id, surface, title, first_user_prompt,
                   workspaces, parent_conversation_id, started_at, updated_at, step_count
            FROM sessions
            WHERE {' AND '.join(where_clauses)}
            ORDER BY updated_at DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, [*params, limit]).fetchall()

        sessions = [dict(row) for row in rows]
        return {
            "total_returned": len(sessions),
            "sessions": sessions,
        }

    def read_transcript(
        self,
        conversation_id: str,
        around_step: int | None = None,
        before: int = 4,
        after: int = 8,
        include_tool_outputs: bool = False,
        include_thinking: bool = False,
        max_chars_per_step: int = 6_000,
    ) -> dict[str, Any]:
        """Read verbatim steps from the raw JSONL transcript file on disk."""
        self.maybe_sync()
        cid = conversation_id.strip()
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT * FROM sessions WHERE conversation_id = ?",
                (cid,),
            ).fetchone()

        if sess is None:
            return {"error": f"Conversation not found: {cid}"}

        transcript_path = Path(sess["transcript_path"])
        if not transcript_path.is_file():
            return {"error": f"Transcript file missing on disk: {transcript_path}"}

        before = max(0, min(int(before), 50))
        after = max(0, min(int(after), 100))
        max_chars_per_step = max(200, min(int(max_chars_per_step), 30_000))

        records: list[tuple[int, dict[str, Any]]] = []
        with transcript_path.open("r", encoding="utf-8", errors="replace") as f:
            for line_no, raw_line in enumerate(f, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    records.append((line_no, rec))

        total_records = len(records)
        if total_records == 0:
            return {
                "conversation_id": cid,
                "title": sess["title"],
                "workspaces": sess["workspaces"],
                "total_steps": 0,
                "steps": [],
            }

        if around_step is None:
            start_idx = 0
            end_idx = min(total_records, after + 1)
        else:
            # Find position matching step_index == around_step, else clamp.
            center_pos = None
            for idx, (line_no, rec) in enumerate(records):
                si = rec.get("step_index", line_no - 1)
                if si == around_step:
                    center_pos = idx
                    break
            if center_pos is None:
                center_pos = max(0, min(int(around_step), total_records - 1))
            start_idx = max(0, center_pos - before)
            end_idx = min(total_records, center_pos + after + 1)

        formatted_steps: list[dict[str, Any]] = []
        for line_no, rec in records[start_idx:end_idx]:
            step_index = rec.get("step_index", line_no - 1)
            source = str(rec.get("source") or "")
            step_type = str(rec.get("type") or "")
            created_at = normalize_timestamp(rec.get("created_at"))
            content = rec.get("content")
            content_str = content if isinstance(content, str) else (
                json.dumps(content, ensure_ascii=False) if content is not None else ""
            )

            entry: dict[str, Any] = {
                "step_index": step_index,
                "line_no": line_no,
                "created_at": created_at,
                "step_type": step_type,
            }

            if step_type == "USER_INPUT" or source == "USER_EXPLICIT":
                entry["role"] = "user"
                text = clean_user_content(content_str)
                entry["content"] = _truncate(text, max_chars_per_step)
            elif step_type == "PLANNER_RESPONSE":
                entry["role"] = "assistant"
                if rec.get("model"):
                    entry["model"] = rec["model"]
                if content_str.strip():
                    entry["content"] = _truncate(content_str.strip(), max_chars_per_step)
                if include_thinking and rec.get("thinking"):
                    entry["thinking"] = _truncate(str(rec["thinking"]).strip(), max_chars_per_step)
                tool_calls = rec.get("tool_calls")
                if isinstance(tool_calls, list) and tool_calls:
                    entry["tool_calls"] = [
                        {
                            "name": tc.get("name"),
                            "args": _compact_args(tc.get("args")),
                        }
                        for tc in tool_calls
                        if isinstance(tc, dict)
                    ]
            elif step_type == "GENERIC":
                entry["role"] = "tool_result"
                cleaned = clean_tool_output(content_str)
                if include_tool_outputs:
                    entry["content"] = _truncate(cleaned, max_chars_per_step)
                else:
                    preview_len = 240
                    if len(cleaned) > preview_len:
                        entry["content_preview"] = (
                            cleaned[:preview_len]
                            + f"... [{len(cleaned)} chars total; pass include_tool_outputs=true to read full]"
                        )
                    else:
                        entry["content_preview"] = cleaned
            else:
                entry["role"] = "other"
                entry["content"] = _truncate(content_str.strip(), max_chars_per_step)

            formatted_steps.append(entry)

        return {
            "conversation_id": cid,
            "surface": sess["surface"],
            "title": sess["title"],
            "workspaces": sess["workspaces"],
            "transcript_path": str(transcript_path),
            "total_steps": total_records,
            "shown_slice": f"{start_idx}..{end_idx - 1}",
            "has_earlier": start_idx > 0,
            "has_later": end_idx < total_records,
            "steps": formatted_steps,
        }

    def query_sql(self, sql: str, limit: int = 50) -> dict[str, Any]:
        """Run a strictly read-only SQLite query against the transcript index."""
        self.maybe_sync()
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            return {"error": "SQL query must not be empty."}
        if ";" in cleaned:
            return {"error": "Only a single SQL statement is permitted."}

        limit = max(1, min(int(limit), 200))
        conn = self._connect_readonly()
        try:
            cur = conn.execute(cleaned)
            columns = [desc[0] for desc in (cur.description or [])]
            raw_rows = cur.fetchmany(limit + 1)
            truncated = len(raw_rows) > limit
            rows: list[dict[str, Any]] = []
            for row in raw_rows[:limit]:
                item: dict[str, Any] = {}
                for col in columns:
                    val = row[col]
                    if isinstance(val, str) and len(val) > 4000:
                        val = val[:4000] + "... [truncated]"
                    item[col] = val
                rows.append(item)
            return {
                "columns": columns,
                "row_count": len(rows),
                "truncated": truncated,
                "rows": rows,
            }
        except sqlite3.Error as exc:
            return {"error": f"SQL error: {exc}"}
        finally:
            conn.close()

    def stats(self) -> dict[str, Any]:
        """Return index statistics."""
        self.maybe_sync()
        with self._connect() as conn:
            sess_row = conn.execute(
                """
                SELECT COUNT(*) AS sessions,
                       SUM(CASE WHEN parent_conversation_id = '' THEN 1 ELSE 0 END) AS top_level_sessions,
                       MIN(started_at) AS earliest,
                       MAX(updated_at) AS latest
                FROM sessions
                """
            ).fetchone()
            step_row = conn.execute("SELECT COUNT(*) AS steps FROM steps").fetchone()
            by_surface = [
                dict(r)
                for r in conn.execute(
                    "SELECT surface, COUNT(*) AS sessions FROM sessions GROUP BY surface ORDER BY sessions DESC"
                )
            ]
        db_size = self.db_path.stat().st_size if self.db_path.is_file() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_bytes": db_size,
            "sessions": int(sess_row["sessions"] or 0),
            "top_level_sessions": int(sess_row["top_level_sessions"] or 0),
            "steps": int(step_row["steps"] or 0),
            "earliest_at": sess_row["earliest"] or "",
            "latest_at": sess_row["latest"] or "",
            "by_surface": by_surface,
        }


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated {len(text) - limit} chars]"


def _compact_args(args: Any) -> Any:
    if not isinstance(args, dict):
        return args
    out: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 500:
            out[k] = v[:500] + f"... [{len(v)} chars]"
        else:
            out[k] = v
    return out
