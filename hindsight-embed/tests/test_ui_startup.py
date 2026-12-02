"""`ui start` waits while the UI process lives, fails fast when it dies (#6531).

A small Python script stands in for `npx @vectorize-io/hindsight-control-plane`,
so these run without Node and on every platform the embed tests run on.
"""

import io
import socket
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from hindsight_embed import daemon_embed_manager
from hindsight_embed.daemon_embed_manager import DaemonEmbedManager

# Takes the same `--port ... --hostname ... --api-url ...` arguments as the real UI.
_FAKE_UI = dedent(
    """
    import sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    mode, delay = sys.argv[1], float(sys.argv[2])
    port = int(sys.argv[sys.argv.index("--port") + 1])
    print("fake ui starting", flush=True)
    time.sleep(delay)
    if mode == "fail":
        print("Error: something broke", flush=True)
        sys.exit(1)
    if mode == "hang":
        time.sleep(600)

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    HTTPServer(("127.0.0.1", port), Health).serve_forever()
    """
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def run_ui(tmp_path: Path, monkeypatch):
    """Start the UI with the fake script in `mode`; returns (ok, output, process)."""
    script = tmp_path / "fake_ui.py"
    script.write_text(_FAKE_UI)
    out = io.StringIO()
    monkeypatch.setattr(daemon_embed_manager, "console", Console(file=out, width=200))

    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def spy_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(daemon_embed_manager.subprocess, "Popen", spy_popen)

    def run(mode: str, delay: float) -> SimpleNamespace:
        manager = DaemonEmbedManager()
        manager._profile_manager = MagicMock()
        manager._profile_manager.resolve_profile_paths.return_value = SimpleNamespace(
            ui_port=_free_port(), ui_log=tmp_path / "test.ui.log"
        )
        manager.get_url = MagicMock(return_value="http://127.0.0.1:1")
        manager._component_version = MagicMock(return_value="0.0.0")
        manager._find_ui_command = MagicMock(return_value=[sys.executable, str(script), mode, str(delay)])
        try:
            ok = manager.start_ui("test")
        finally:
            for process in started:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        return SimpleNamespace(ok=ok, output=out.getvalue(), process=started[0])

    return run


def test_ui_that_answers_after_a_slow_start_succeeds(run_ui, monkeypatch):
    monkeypatch.setattr(daemon_embed_manager, "UI_STARTUP_TIMEOUT", 60)
    result = run_ui("serve", 1.5)
    assert result.ok, result.output
    assert "UI Started" in result.output


def test_ui_that_exits_fails_fast_with_the_log_tail(run_ui, monkeypatch):
    monkeypatch.setattr(daemon_embed_manager, "UI_STARTUP_TIMEOUT", 60)
    result = run_ui("fail", 0)
    assert not result.ok
    assert "exited with code 1" in result.output
    assert "Error: something broke" in result.output


def test_ui_that_never_answers_hits_the_cap_and_is_terminated(run_ui, monkeypatch):
    monkeypatch.setattr(daemon_embed_manager, "UI_STARTUP_TIMEOUT", 2)
    monkeypatch.setattr(daemon_embed_manager, "UI_DOWNLOAD_HINT_AFTER", 0)
    # The fake never answers, so skip the real probe: on Windows a refused loopback
    # connect takes ~2s per address, which alone outran the 2s cap before the loop
    # ever drew the hint.
    monkeypatch.setattr(DaemonEmbedManager, "_reachable_ui_host", lambda *_args: None)
    result = run_ui("hang", 0)
    assert not result.ok
    assert "no answer after 2s" in result.output
    assert "fake ui starting" in result.output
    assert "downloads the UI package" in result.output
    # Terminated by start_ui itself, not by the fixture's cleanup.
    assert result.process.returncode is not None
