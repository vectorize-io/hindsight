"""
CLI utilities for daemon and CLI management.

This module provides CLI-specific functions for managing the daemon
and the hindsight Rust CLI binary.
"""

import logging
import os
from pathlib import Path

from .daemon_embed_manager import DaemonEmbedManager
from .profile_manager import resolve_active_profile

logger = logging.getLogger(__name__)

# Singleton manager instance
_manager = DaemonEmbedManager()

# CLI paths - check multiple locations
CLI_INSTALL_DIRS = [
    Path.home() / ".local" / "bin",  # Standard location from get-cli installer
    Path.home() / ".hindsight" / "bin",  # Alternative location
]
# The installer, tried in order: its current address, then the previous one, which
# still serves it (or redirects to it), so an install works while either is up.
CLI_INSTALLER_URLS = ("https://hindsight.ai/get-cli", "https://hindsight.vectorize.io/get-cli")
CLI_INSTALLER_URL = CLI_INSTALLER_URLS[0]


def cli_installer_command(urls: tuple[str, ...] = CLI_INSTALLER_URLS) -> str:
    """Shell command that downloads the installer from the first URL that answers and runs it."""
    # --retry rides out a brief outage: curl retries timeouts and 408/429/5xx answers with backoff.
    download = " || ".join(f"curl -fsSL --retry 3 {url}" for url in urls)
    return f"({download}) | bash"


# Windows has no get-cli installer: the release ships a native binary we download directly.
CLI_RELEASE_BASE_URL = "https://github.com/hindsightai/hindsight/releases/download"
CLI_WINDOWS_ASSET = "hindsight-windows-amd64.exe"


def get_daemon_url(profile: str | None = None) -> str:
    """Get daemon URL for a profile.

    Args:
        profile: Profile name (None = resolve from priority).

    Returns:
        URL for daemon.
    """
    if profile is None:
        profile = resolve_active_profile()
    return _manager.get_url(profile)


def ensure_daemon_running(config: dict, profile: str | None = None, extra_args: list[str] | None = None) -> bool:
    """
    Ensure daemon is running, starting it if needed.

    Args:
        config: Overrides for the daemon, keyed by environment variable name
                ("HINDSIGHT_API_LLM_API_KEY", ...). Every HINDSIGHT_* key is
                forwarded to the daemon process; the profile's own .env is
                merged underneath it.
        profile: Profile name (None = resolve from priority).
        extra_args: Extra CLI arguments to pass to hindsight-api (e.g. ["--offline"]).

    Returns:
        True if daemon is running.
    """
    if profile is None:
        profile = resolve_active_profile()

    return _manager.ensure_running(config, profile, extra_args=extra_args)


def stop_daemon(profile: str | None = None) -> bool:
    """Stop the running daemon and wait for it to fully stop.

    Args:
        profile: Profile name (None = resolve from priority).

    Returns:
        True if daemon stopped successfully.
    """
    if profile is None:
        profile = resolve_active_profile()

    return _manager.stop(profile)


def is_daemon_running(profile: str | None = None) -> bool:
    """Check if daemon is running for a profile.

    Args:
        profile: Profile name (None = resolve from priority).

    Returns:
        True if daemon is running and responsive.
    """
    if profile is None:
        profile = resolve_active_profile()

    return _manager.is_running(profile)


def start_ui(profile: str | None = None, ui_port: int | None = None, hostname: str = "0.0.0.0") -> bool:
    """Start the control plane UI.

    Args:
        profile: Profile name (None = resolve from priority).
        ui_port: Port for the UI. Defaults to daemon_port + 10000.
        hostname: Hostname to bind to. Defaults to 0.0.0.0.

    Returns:
        True if UI started successfully.
    """
    if profile is None:
        profile = resolve_active_profile()
    return _manager.start_ui(profile, ui_port, hostname)


def stop_ui(profile: str | None = None, ui_port: int | None = None) -> bool:
    """Stop the control plane UI.

    Args:
        profile: Profile name (None = resolve from priority).
        ui_port: Port the UI is running on. Defaults to daemon_port + 10000.

    Returns:
        True if UI stopped successfully.
    """
    if profile is None:
        profile = resolve_active_profile()
    return _manager.stop_ui(profile, ui_port)


def is_ui_running(profile: str | None = None, ui_port: int | None = None) -> bool:
    """Check if the UI is running.

    Args:
        profile: Profile name (None = resolve from priority).
        ui_port: Port to check. Defaults to daemon_port + 10000.

    Returns:
        True if UI is running and responsive.
    """
    if profile is None:
        profile = resolve_active_profile()
    return _manager.is_ui_running(profile, ui_port)


def get_ui_url(profile: str | None = None, ui_port: int | None = None) -> str:
    """Get UI URL for a profile.

    Args:
        profile: Profile name (None = resolve from priority).
        ui_port: Port for the UI. Defaults to daemon_port + 10000.

    Returns:
        URL for the UI.
    """
    if profile is None:
        profile = resolve_active_profile()
    return _manager.get_ui_url(profile, ui_port)


def find_cli_binary() -> Path | None:
    """Find the hindsight CLI binary in known locations or PATH."""
    import shutil
    import sys

    binary_names = ("hindsight.exe", "hindsight") if sys.platform == "win32" else ("hindsight",)

    # Check standard install locations. On Windows we look for both the
    # `.exe` (produced by `cargo build`) and the bare `hindsight` in case a
    # user dropped a WSL/Git-Bash build there.
    for install_dir in CLI_INSTALL_DIRS:
        for name in binary_names:
            binary = install_dir / name
            if binary.exists() and (sys.platform == "win32" or os.access(binary, os.X_OK)):
                return binary

    # Check PATH. shutil.which handles PATHEXT on Windows, so passing
    # "hindsight" finds hindsight.exe automatically.
    path_binary = shutil.which("hindsight")
    if path_binary:
        return Path(path_binary)

    return None


def is_cli_installed() -> bool:
    """Check if the hindsight CLI is installed."""
    return find_cli_binary() is not None


def cli_windows_download_url(cli_version: str) -> str:
    """Release URL of the native Windows CLI binary for a version (with or without the 'v')."""
    tag = cli_version if cli_version.startswith("v") else f"v{cli_version}"
    return f"{CLI_RELEASE_BASE_URL}/{tag}/{CLI_WINDOWS_ASSET}"


def _install_cli_windows(cli_version: str) -> bool:
    """Download the release .exe into the first CLI install dir. No bash, no installer script."""
    import sys

    from ._http_probe import download

    url = cli_windows_download_url(cli_version)
    install_dir = CLI_INSTALL_DIRS[0]
    target = install_dir / "hindsight.exe"
    partial = target.with_name(target.name + ".part")
    print(f"  Downloading {url}")
    try:
        install_dir.mkdir(parents=True, exist_ok=True)
        download(url, partial, read_timeout=120)
        os.replace(partial, target)
    except Exception as e:
        partial.unlink(missing_ok=True)
        print(f"CLI download failed: {e}", file=sys.stderr)
        print(f"  Download it by hand from {url} and save it as {target}", file=sys.stderr)
        return False
    return True


def _install_cli_posix(cli_version: str) -> bool:
    """Run the get-cli installer script."""
    import subprocess
    import sys

    print(f"  Installer URLs: {', '.join(CLI_INSTALLER_URLS)}")
    env = os.environ.copy()
    env["HINDSIGHT_CLI_VERSION"] = cli_version
    try:
        # Bytes, not text: a locale that can't decode the installer's output
        # must not hide the real error behind a UnicodeDecodeError.
        result = subprocess.run(
            ["bash", "-c", cli_installer_command()],
            capture_output=True,
            env=env,
        )
    except Exception as e:
        print(f"CLI installation failed: {e}", file=sys.stderr)
        return False
    if result.returncode != 0:
        print(f"CLI installation failed (exit code {result.returncode}):", file=sys.stderr)
        for name, data in (("stdout", result.stdout), ("stderr", result.stderr)):
            if data:
                print(f"  {name}: {data.decode('utf-8', errors='replace')}", file=sys.stderr)
        return False
    return True


def install_cli() -> bool:
    """
    Install the hindsight CLI: the release .exe on Windows, the get-cli installer elsewhere.

    Returns True if installation succeeded.
    """
    import sys

    from . import __version__

    # Determine CLI version (use env var or match embed version)
    cli_version = os.getenv("HINDSIGHT_EMBED_CLI_VERSION", __version__)
    print(f"Installing hindsight CLI (version {cli_version})...")

    installed = _install_cli_windows(cli_version) if sys.platform == "win32" else _install_cli_posix(cli_version)
    if not installed:
        return False

    cli_binary = find_cli_binary()
    if cli_binary:
        print(f"CLI installed to {cli_binary}")
        return True
    print("CLI installation completed but binary not found in:", file=sys.stderr)
    for install_dir in CLI_INSTALL_DIRS:
        print(f"  {install_dir}", file=sys.stderr)
    return False


def ensure_cli_installed() -> bool:
    """Ensure CLI is installed, installing if needed."""
    if is_cli_installed():
        return True
    return install_cli()


def run_cli(args: list[str], config: dict, profile: str | None = None) -> int:
    """
    Run the hindsight CLI with the given arguments.

    Ensures daemon is running (unless HINDSIGHT_API_URL is already set) and passes the API URL.

    Args:
        args: CLI arguments (e.g., ["memory", "retain", "bank", "content"])
        config: Configuration dict with llm settings
        profile: Profile name (None = resolve from priority)

    Returns:
        Exit code from CLI
    """
    import subprocess
    import sys

    if profile is None:
        profile = resolve_active_profile()

    # Ensure CLI is installed
    if not ensure_cli_installed():
        return 1

    cli_binary = find_cli_binary()
    if not cli_binary:
        print("Error: hindsight CLI not found", file=sys.stderr)
        return 1

    # Build environment
    env = os.environ.copy()

    # Check if user wants to use external API
    api_url = env.get("HINDSIGHT_EMBED_API_URL")

    if not api_url:
        # No external API specified - ensure our daemon is running
        if not ensure_daemon_running(config, profile):
            print("Error: Failed to start daemon", file=sys.stderr)
            return 1
        api_url = get_daemon_url(profile)
    else:
        # Using external API - skip daemon startup
        logger.debug(f"Using external API at {api_url}")

    # Set the API URL for the CLI (using the standard HINDSIGHT_API_URL var that the CLI expects)
    env["HINDSIGHT_API_URL"] = api_url

    # Pass through API token if set (using the standard HINDSIGHT_API_KEY var that the CLI expects)
    api_token = env.get("HINDSIGHT_EMBED_API_TOKEN")
    if api_token:
        env["HINDSIGHT_API_KEY"] = api_token

    # Run CLI
    try:
        result = subprocess.run(
            [str(cli_binary)] + args,
            env=env,
        )
        return result.returncode
    except Exception as e:
        print(f"Error running CLI: {e}", file=sys.stderr)
        return 1
