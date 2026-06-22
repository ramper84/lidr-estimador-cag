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
from collections import deque
from datetime import datetime, timezone

from app.schemas import ProjectMetadata

MAX_TURNS = 6  # default sliding-window size; override via CONVERSATION_WINDOW_SIZE env var


class ConversationHistory:
    """Sliding window over user/assistant message pairs.

    Stores only user and assistant messages — the system prompt is excluded
    because it is re-rendered on every turn from the current ProjectMetadata,
    so it always reflects the latest known facts without being stale.

    A "turn" is one (user message, assistant message) pair.  When the deque
    reaches capacity, the oldest turn is evicted automatically (FIFO), while
    the system prompt — injected fresh by to_messages_list() — is always first.

    Window size is configurable at construction time; defaults to MAX_TURNS.
    """

    def __init__(self, window_size: int = MAX_TURNS) -> None:
        self._window_size = window_size
        self._turns: deque[tuple[dict, dict]] = deque(maxlen=window_size)

    def add_turn(self, user_content: str, assistant_content: str) -> None:
        """Append a completed turn; oldest turn evicted automatically when full."""
        self._turns.append((
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ))

    def to_messages_list(self, system_content: str) -> list[dict]:
        """Return the full messages array ready for the LLM API.

        Shape: [system, user, assistant, user, assistant, …]

        The system message is the caller's responsibility: it should be rendered
        fresh from the current ProjectMetadata so that facts accumulated across
        turns are always reflected in the context, regardless of which turn's
        message they were first extracted from.
        """
        messages: list[dict] = [{"role": "system", "content": system_content}]
        for user_msg, assistant_msg in self._turns:
            messages.append(user_msg)
            messages.append(assistant_msg)
        return messages

    @property
    def turn_count(self) -> int:
        return len(self._turns)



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


