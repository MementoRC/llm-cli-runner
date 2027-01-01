"""The llm_complete heartbeat task must never outlive the request."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mcp_server_llm_cli_runner.lean_mcp_interface import LeanMCPInterface


def _interface(route):
    config_manager = MagicMock()
    config_manager.get_enabled_providers.return_value = ["claude"]
    with patch("mcp_server_llm_cli_runner.lean_mcp_interface.ProviderManager"):
        interface = LeanMCPInterface(config_manager)
    interface.manager.route_request = route
    interface._send_notification = AsyncMock()
    return interface


def _ok():
    return SimpleNamespace(
        provider="claude",
        model="m",
        content="hi",
        success=True,
        tokens_used=1,
        cost=0.0,
        response_time_ms=1,
        metadata={},
    )


@pytest.fixture
def heartbeats(monkeypatch):
    """Record every task created by llm_complete (the heartbeat)."""
    tasks: list[asyncio.Task] = []
    real = asyncio.create_task

    def spy(coro, **kw):
        task = real(coro, **kw)
        tasks.append(task)
        return task

    monkeypatch.setattr(asyncio, "create_task", spy)
    return tasks


async def test_cancellation_during_reap_stops_heartbeat(heartbeats):
    started = asyncio.Event()

    async def route(_request):
        started.set()
        await asyncio.sleep(60)  # stands in for the reap; cancelled from outside

    interface = _interface(route)
    run = asyncio.ensure_future(interface._llm_complete("hi", provider="claude"))
    await started.wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert heartbeats
    assert all(t.done() for t in heartbeats)


async def test_success_leaves_no_heartbeat(heartbeats):
    interface = _interface(AsyncMock(return_value=_ok()))
    result = await interface._llm_complete("hi", provider="claude")

    assert result["completion"] == "hi"
    assert heartbeats
    assert all(t.done() for t in heartbeats)


async def test_timeout_error_leaves_no_heartbeat(heartbeats):
    interface = _interface(AsyncMock(side_effect=TimeoutError("timed out")))
    result = await interface._llm_complete("hi", provider="claude")

    assert "timed out" in result["error"]
    assert heartbeats
    assert all(t.done() for t in heartbeats)
