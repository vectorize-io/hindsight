"""The CLI installer is fetched from its current address, falling back to the previous one."""

import shutil
import subprocess
import sys

import pytest

from hindsight_embed.daemon_client import CLI_INSTALLER_URL, CLI_INSTALLER_URLS, cli_installer_command


def test_current_address_first_then_previous():
    assert CLI_INSTALLER_URLS == ("https://hindsight.ai/get-cli", "https://hindsight.vectorize.io/get-cli")
    assert CLI_INSTALLER_URL == CLI_INSTALLER_URLS[0]


# The installer is a bash script fetched with curl; these run the real command.
needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None or shutil.which("curl") is None,
    reason="runs the installer command with bash and curl (POSIX)",
)


def _run(urls):
    return subprocess.run(["bash", "-c", cli_installer_command(urls)], capture_output=True, text=True)


@needs_bash
def test_falls_back_when_the_first_address_fails(tmp_path):
    installer = tmp_path / "get-cli"
    installer.write_text("echo installed-from-fallback\n")
    result = _run((f"file://{tmp_path}/missing", f"file://{installer}"))
    assert result.returncode == 0
    assert result.stdout.strip() == "installed-from-fallback"


@needs_bash
def test_uses_the_first_address_when_it_answers(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_text("echo first\n")
    second.write_text("echo second\n")
    result = _run((f"file://{first}", f"file://{second}"))
    assert result.stdout.strip() == "first"


@needs_bash
def test_fails_when_no_address_answers(tmp_path):
    result = _run((f"file://{tmp_path}/missing-1", f"file://{tmp_path}/missing-2"))
    assert result.stdout == ""


@needs_bash
def test_retries_a_transient_server_error():
    import http.server
    import threading

    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            body = b"echo recovered\n"
            self.send_response(503 if len(hits) == 1 else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = _run((f"http://127.0.0.1:{server.server_port}/get-cli",))
    finally:
        server.shutdown()
    assert result.stdout.strip() == "recovered"
    assert len(hits) == 2
