import time
import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Session:
    session_id: str
    messages: list = field(default_factory=list)
    last_active: float = field(default_factory=time.time)
    locked: bool = False


_sessions: dict[str, Session] = {}


def get_or_create(session_id: Optional[str]) -> tuple[Session, bool]:
    """Return (session, is_new). Creates a new session if id is None or unknown."""
    if session_id and session_id in _sessions:
        return _sessions[session_id], False
    new_id = session_id or str(uuid.uuid4())
    session = Session(session_id=new_id)
    _sessions[new_id] = session
    return session, True


def get(session_id: str) -> Optional[Session]:
    return _sessions.get(session_id)


def touch(session_id: str) -> None:
    if session_id in _sessions:
        _sessions[session_id].last_active = time.time()


def lock(session_id: str) -> bool:
    """Acquire lock. Returns True if acquired, False if already locked.

    Safe in single-worker asyncio: no await between read and write,
    so no concurrent coroutine can interleave. For multi-worker deployments,
    replace with asyncio.Lock per session.
    """
    session = _sessions.get(session_id)
    if not session or session.locked:
        return False
    session.locked = True
    return True


def unlock(session_id: str) -> None:
    session = _sessions.get(session_id)
    if session:
        session.locked = False


def expired_ids(ttl_seconds: int) -> list[str]:
    cutoff = time.time() - ttl_seconds
    return [sid for sid, s in _sessions.items() if s.last_active < cutoff]


def remove(session_id: str) -> Optional[Session]:
    return _sessions.pop(session_id, None)


def all_sessions() -> dict[str, Session]:
    return _sessions
