"""Shared pytest fixtures for performance-bench."""

from __future__ import annotations

import pytest_asyncio

from tests.mock_server import MockOpenAIServer


@pytest_asyncio.fixture
async def mock_server():
    """Spin up a fresh MockOpenAIServer per test."""
    srv = MockOpenAIServer()
    await srv.start()
    try:
        yield srv
    finally:
        await srv.stop()
