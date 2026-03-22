import time
import pytest
import importlib


@pytest.fixture(autouse=True)
def reset_sessions():
    """Clear in-memory store between tests."""
    import backend.session as s
    s._sessions.clear()
    yield
    s._sessions.clear()


def test_get_or_create_new_session():
    import backend.session as s
    session, is_new = s.get_or_create(None)
    assert is_new is True
    assert session.session_id is not None
    assert session.messages == []
    assert session.locked is False


def test_get_or_create_existing_session():
    import backend.session as s
    session1, _ = s.get_or_create(None)
    session2, is_new = s.get_or_create(session1.session_id)
    assert is_new is False
    assert session2.session_id == session1.session_id


def test_get_or_create_unknown_id_creates_new():
    import backend.session as s
    session, is_new = s.get_or_create("nonexistent-id")
    assert is_new is True
    assert session.session_id == "nonexistent-id"


def test_lock_and_unlock():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    assert s.lock(sid) is True
    assert s.lock(sid) is False  # already locked
    s.unlock(sid)
    assert s.lock(sid) is True  # can lock again after unlock


def test_touch_updates_last_active():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    original = session.last_active
    time.sleep(0.01)
    s.touch(sid)
    assert s.get(sid).last_active > original


def test_expired_ids():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    # Force last_active to be old
    s._sessions[sid].last_active = time.time() - 3600
    expired = s.expired_ids(ttl_seconds=1800)
    assert sid in expired


def test_remove():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    removed = s.remove(sid)
    assert removed.session_id == sid
    assert s.get(sid) is None
