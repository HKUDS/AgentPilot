from __future__ import annotations

import asyncio
from unittest.mock import Mock

import pytest

from openspace.entrypoints.cli import main as cli_main
from openspace.entrypoints.cli import text_loop


@pytest.mark.asyncio
async def test_interactive_mode_exits_on_stdin_eof(monkeypatch):
    """Without a TTY every input() raises EOFError; the loop must exit
    instead of spinning and flooding the logs on every prompt (#87)."""
    monkeypatch.setattr("builtins.input", Mock(side_effect=EOFError))

    # A hang here means the loop kept swallowing EOFError; bound the wait so
    # the regression fails as a timeout instead of blocking the suite.
    await asyncio.wait_for(
        text_loop.interactive_mode(Mock(), text_loop.UIManager(None, None)),
        timeout=5,
    )


@pytest.mark.asyncio
async def test_interactive_mode_exits_after_stdin_eof_mid_session(monkeypatch):
    """A session that loses stdin after a few prompts also exits cleanly."""
    monkeypatch.setattr(
        "builtins.input",
        Mock(side_effect=["first query", "", EOFError]),
    )
    executed: list[str] = []

    async def fake_execute(openspace, query, ui_manager):
        executed.append(query)

    monkeypatch.setattr(text_loop, "_execute_task", fake_execute)

    await asyncio.wait_for(
        text_loop.interactive_mode(Mock(), text_loop.UIManager(None, None)),
        timeout=5,
    )

    assert executed == ["first query"]


def test_interactive_stdin_available_requires_tty(monkeypatch):
    class FakeStdin:
        def __init__(self, tty: bool):
            self._tty = tty

        def isatty(self) -> bool:
            return self._tty

    monkeypatch.setattr(cli_main.sys, "stdin", FakeStdin(tty=True))
    assert cli_main._interactive_stdin_available() is True

    monkeypatch.setattr(cli_main.sys, "stdin", FakeStdin(tty=False))
    assert cli_main._interactive_stdin_available() is False

    monkeypatch.setattr(cli_main.sys, "stdin", object())  # no isatty at all
    assert cli_main._interactive_stdin_available() is False
