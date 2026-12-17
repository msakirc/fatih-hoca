"""registry_store event-loop contract (2026-12-14 m92 wedge).

Writes block on the SQLite write lock and must never run on an event-loop
thread; reads stay loop-safe and never write. See registry_store docstring.
"""
import asyncio
import sqlite3
import threading
import time

import pytest

from fatih_hoca import registry_store as rs


def _db_path() -> str:
    return rs._resolve_db_path()


def _set_expires(name: str, expires_at: str) -> None:
    c = sqlite3.connect(_db_path(), isolation_level=None)
    c.execute("UPDATE models SET expires_at=? WHERE litellm_name=?", (expires_at, name))
    c.close()


_WRITES = [
    ("register_model", lambda: rs.register_model("p/m", "p", "yaml")),
    ("register_models", lambda: rs.register_models([("p/m", "p", "yaml")])),
    ("mark_dead", lambda: rs.mark_dead("p/m", cause="404_transient")),
    ("revive", lambda: rs.revive("p/m", actor="user")),
    ("sweep_expired", lambda: rs.sweep_expired()),
    ("register_provider", lambda: rs.register_provider("p")),
    ("mark_provider_dead", lambda: rs.mark_provider_dead("p", cause="auth")),
    ("revive_provider", lambda: rs.revive_provider("p", actor="user")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("name,write", _WRITES, ids=[n for n, _ in _WRITES])
async def test_write_on_event_loop_thread_raises(name, write):
    # Deterministic, even when the write would be a no-op (e.g. reviving an
    # unknown id) — a loop-thread caller is a bug regardless of the data.
    with pytest.raises(rs.RegistryWriteOnLoopError):
        write()


@pytest.mark.asyncio
async def test_write_via_to_thread_works_from_async_code():
    await asyncio.to_thread(rs.mark_dead, "p/m", "404_transient")
    assert rs.is_dead("p/m")  # read on the loop is fine
    await asyncio.to_thread(rs.revive, "p/m", "user")
    assert not rs.is_dead("p/m")


def test_is_dead_is_a_pure_read_on_expired_row():
    rs.mark_dead("p/m", cause="404_transient")
    _set_expires("p/m", "2000-01-01 00:00:00")

    assert rs.is_dead("p/m") is False
    assert rs.get_model_cause("p/m") is None
    row = rs._get_conn().execute(
        "SELECT status FROM models WHERE litellm_name='p/m'").fetchone()
    assert row["status"] == "dead", "is_dead must not write the expiry flip"
    revives = rs._get_conn().execute(
        "SELECT COUNT(*) FROM registry_events WHERE target='p/m' AND event='revive'"
    ).fetchone()[0]
    assert revives == 0


def test_sweep_expired_persists_flip_and_audit_event():
    rs.mark_dead("p/old", cause="404_transient")
    rs.mark_dead("p/fresh", cause="404_permanent")
    _set_expires("p/old", "2000-01-01 00:00:00")

    assert rs.sweep_expired() == ["p/old"]
    st = {r["litellm_name"]: r["status"] for r in rs._get_conn().execute(
        "SELECT litellm_name, status FROM models")}
    assert st == {"p/old": "active", "p/fresh": "dead"}
    ev = [e for e in rs.recent_events(target="p/old") if e["event"] == "revive"]
    assert len(ev) == 1 and ev[0]["cause"] == "auto_expiry"
    assert "2000-01-01" in ev[0]["payload_json"]
    assert rs.sweep_expired() == []  # idempotent


def test_mark_dead_is_atomic_with_its_audit_event():
    rs.mark_dead("p/m", cause="404_permanent")
    n = rs._get_conn().execute(
        "SELECT COUNT(*) FROM registry_events WHERE target='p/m' AND event='mark_dead'"
    ).fetchone()[0]
    assert n == 1


def test_reads_not_blocked_by_writer_waiting_on_lock(monkeypatch):
    """A writer stuck in busy-wait must not hold the read path hostage
    (SQLite serialises one connection behind a mutex, busy-wait included)."""
    rs.register_model("p/m", "p", "yaml")
    rs.close()
    monkeypatch.setattr(rs, "_BUSY_TIMEOUT_S", 5.0)

    blocker = sqlite3.connect(_db_path(), isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    writer_done = threading.Event()

    def _writer():
        rs.mark_dead("p/m", cause="404_transient")
        writer_done.set()

    t = threading.Thread(target=_writer)
    t.start()
    time.sleep(0.3)  # writer is now in busy-wait on the write lock
    assert not writer_done.is_set()

    t0 = time.perf_counter()
    assert rs.is_dead("p/m") is False
    assert time.perf_counter() - t0 < 0.5

    blocker.execute("COMMIT")
    blocker.close()
    t.join(timeout=5)
    assert writer_done.is_set()
    assert rs.is_dead("p/m") is True


@pytest.mark.asyncio
async def test_model_registry_async_writes_cover_sibling_ids():
    from fatih_hoca.registry import ModelInfo, ModelRegistry

    reg = ModelRegistry()
    reg.register(ModelInfo(
        name="alias", location="cloud", provider="p", litellm_name="p/real",
        capabilities={}, context_length=8192, max_tokens=1024,
    ))
    await reg.mark_dead_async("alias", cause="404_transient")
    assert reg.is_dead("alias") and reg.is_dead("p/real")
    await reg.revive_async("p/real", actor="user")
    assert not reg.is_dead("alias") and not reg.is_dead("p/real")
    await reg.mark_provider_dead_async("p", cause="auth")
    assert reg.is_provider_dead("p")
    await reg.revive_provider_async("p", actor="user")
    assert not reg.is_provider_dead("p")
