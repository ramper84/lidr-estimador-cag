"""
In-process session store for conversational estimation sessions.

Volatility accepted deliberately: sessions live only as long as the process.
A restart clears all state. This is the right trade-off for Session 5:
  - No DB ops or infra dependency while the conversational contract is still evolving
  - No serialization means no schema migrations as Session/ProjectMetadata change
  - Typical estimation conversations fit within a single API process lifetime

When the project moves to multi-instance deployment or long-lived sessions
(e.g. async back-and-forth over days), replace _sessions with a Redis-backed
store using the same Session / ConversationHistory / ProjectMetadata interfaces.
"""

import uuid
from datetime import datetime, timezone

from app.schemas import ProjectMetadata

MAX_TURNS = 6  # default sliding-window size; override via CONVERSATION_WINDOW_SIZE env var


class ConversationHistory:
    """Hybrid-with-anchors conversation history.

    Three storage buckets:
    - _turns:   sliding window of recent pairs (plain list; CompressionPolicy trims it)
    - anchors:  turns flagged as durable commitments — never evicted
    - summary:  cumulative free-text summary of older non-anchor turns already folded away

    to_messages_list() composes them in order:
        [system] + [summary_envelope?] + anchors + recent_window

    append() is a pure data op — it never trims. CompressionPolicy is the sole
    trimmer, called explicitly from the router after every turn.
    """

    def __init__(self, window_size: int = MAX_TURNS) -> None:
        self._window_size = window_size
        self._turns: list[tuple[dict, dict]] = []
        self.anchors: list[tuple[dict, dict]] = []
        self.summary: str = ""

    def append(self, user_content: str, assistant_content: str) -> None:
        """Pure data append — does NOT trim. CompressionPolicy owns eviction."""
        self._turns.append((
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ))

    def to_messages_list(self, system_content: str) -> list[dict]:
        """Return the full messages array ready for the LLM API.

        Shape: [system] + [summary_envelope?] + anchors + recent_window

        The summary envelope is a synthetic user message that the model sees as
        prior context; it carries no assistant pair so it does not count as a turn.
        """
        messages: list[dict] = [{"role": "system", "content": system_content}]
        if self.summary:
            messages.append({
                "role": "user",
                "content": (
                    "[Earlier conversation summary — "
                    "the recent turns below are the live thread]\n"
                    + self.summary
                ),
            })
        for user_msg, assistant_msg in self.anchors:
            messages.append(user_msg)
            messages.append(assistant_msg)
        for user_msg, assistant_msg in self._turns:
            messages.append(user_msg)
            messages.append(assistant_msg)
        return messages

    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def turn_count(self) -> int:
        return len(self._turns) + len(self.anchors)



class Session:
    """A single estimation session: sliding-window history + project facts.

    Created via create_session(), retrieved via get_session().
    """

    def __init__(self, session_id: str, window_size: int) -> None:
        self.session_id = session_id
        self.history = ConversationHistory(window_size=window_size)
        self.metadata = ProjectMetadata()
        self.created_at: datetime = datetime.now(timezone.utc)
        self.updated_at: datetime = self.created_at
        # Monotonic turn counter. history.turn_count is a live buffer size
        # (bounded by window_size once compression starts evicting), so it
        # plateaus after the window fills — this counter never does.
        self.total_turns_seen: int = 0

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)


# ── in-process store ──────────────────────────────────────────────────────────

_sessions: dict[str, Session] = {}


def create_session(window_size: int = MAX_TURNS) -> Session:
    """Create a new session and register it in the in-process store."""
    session_id = str(uuid.uuid4())
    session = Session(session_id=session_id, window_size=window_size)
    _sessions[session_id] = session
    return session


def get_session(session_id: str) -> Session | None:
    """Return the session or None if it does not exist or the process restarted."""
    return _sessions.get(session_id)


