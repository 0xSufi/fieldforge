# SPDX-License-Identifier: Apache-2.0
"""Headless KiCad session management for extraction and CI.

Launches pcbnew under Xvfb with the IPC API enabled and yields a connected
``kipy.KiCad`` client. Connection retry pattern adapted from OrthoRoute's
``rich_kicad_interface.py`` (MIT, (c) 2025 bbenchoff).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

__all__ = ["KiCadHeadless", "connect", "headless_board", "ensure_headless_config"]

_CONNECT_TIMEOUT_S = 60.0
_POLL_S = 0.5


def _kicad_config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
    return Path(base) / "kicad" / "9.0"


def ensure_headless_config() -> None:
    """Make a fresh KiCad launch headless-safe.

    Two things block a first-ever pcbnew launch under Xvfb, both fatal because
    nobody can click the dialog:
      1. the IPC API server is off by default -> enable it in kicad_common.json
      2. the "configure global footprint library table" first-run dialog blocks
         the event loop *before* the API socket is created -> pre-seed the
         default fp-lib-table into the config dir
    """
    import json

    cfg_dir = _kicad_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)

    common = cfg_dir / "kicad_common.json"
    data = json.loads(common.read_text()) if common.exists() else {}
    if not data.get("api", {}).get("enable_server"):
        data.setdefault("api", {})["enable_server"] = True
        common.write_text(json.dumps(data, indent=2))

    fp_table = cfg_dir / "fp-lib-table"
    if not fp_table.exists():
        default = Path("/usr/share/kicad/template/fp-lib-table")
        if default.exists():
            shutil.copy(default, fp_table)
        else:  # minimal empty table is enough to suppress the dialog
            fp_table.write_text("(fp_lib_table\n  (version 7)\n)\n")


def _socket_path(runtime_dir: Path) -> Path:
    return runtime_dir / "kicad" / "api.sock"


def connect(socket_path: Optional[str] = None, timeout_ms: int = 120_000):
    """Connect to a running KiCad via the IPC API.

    Honors KICAD_API_SOCKET / KICAD_API_TOKEN when set (i.e. when running as a
    plugin inside KiCad), matching OrthoRoute's connection logic.
    """
    from kipy import KiCad

    api_socket = socket_path or os.environ.get("KICAD_API_SOCKET")
    api_token = os.environ.get("KICAD_API_TOKEN")
    if api_socket or api_token:
        return KiCad(socket_path=api_socket, kicad_token=api_token, timeout_ms=timeout_ms)
    return KiCad(timeout_ms=timeout_ms)


@dataclass
class KiCadHeadless:
    """Launch pcbnew under Xvfb and expose a connected IPC client.

    The KiCad instance gets a private TMPDIR so its API socket cannot collide
    with an interactively running KiCad on the same machine.
    """

    board_path: Path
    display: Optional[str] = None  # e.g. ":99"; None = let xvfb-run pick
    _proc: Optional[subprocess.Popen] = field(default=None, init=False, repr=False)
    _tmpdir: Optional[tempfile.TemporaryDirectory] = field(default=None, init=False, repr=False)

    def start(self) -> "KiCadHeadless":
        if shutil.which("pcbnew") is None:
            raise RuntimeError("pcbnew not found on PATH (install KiCad 9.x)")
        if shutil.which("xvfb-run") is None:
            raise RuntimeError("xvfb-run not found (apt install xvfb)")

        ensure_headless_config()

        # Private TMPDIR = private api.sock (KiCad honors TMPDIR, verified on
        # 9.0.9), so parallel sessions don't collide with each other or with an
        # interactive KiCad.
        self._tmpdir = tempfile.TemporaryDirectory(prefix="ffkicad-")
        env = dict(os.environ)
        env["TMPDIR"] = self._tmpdir.name

        cmd = ["xvfb-run", "-a", "pcbnew", str(self.board_path)]
        self._proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return self

    @property
    def socket_uri(self) -> str:
        assert self._tmpdir is not None
        return f"ipc://{_socket_path(Path(self._tmpdir.name))}"

    def wait_and_connect(self, timeout_s: float = _CONNECT_TIMEOUT_S):
        """Poll for the API socket, then connect and confirm with a ping."""
        assert self._tmpdir is not None and self._proc is not None
        sock = _socket_path(Path(self._tmpdir.name))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"pcbnew exited early (rc={self._proc.returncode}) before the API socket appeared"
                )
            if sock.exists():
                try:
                    kicad = connect(socket_path=f"ipc://{sock}")
                    kicad.ping()
                    return kicad
                except Exception:
                    time.sleep(_POLL_S)  # socket exists but server not ready yet
                    continue
            time.sleep(_POLL_S)
        raise TimeoutError(f"KiCad API socket did not become ready within {timeout_s}s at {sock}")

    def stop(self) -> None:
        # start_new_session=True put xvfb-run, Xvfb and pcbnew in one process
        # group; signal the whole group or pcbnew outlives its xvfb-run wrapper.
        if self._proc is not None:
            import signal

            pgid = self._proc.pid
            for sig, wait_s in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
                if self._proc.poll() is not None:
                    break
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pgid, sig)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._proc.wait(timeout=wait_s)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)  # sweep stragglers in the group
        self._proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


@contextlib.contextmanager
def headless_board(board_path: os.PathLike) -> Iterator[tuple]:
    """Context manager: yields (kicad_client, board) for a .kicad_pcb file."""
    session = KiCadHeadless(Path(board_path)).start()
    try:
        kicad = session.wait_and_connect()
        board = kicad.get_board()
        yield kicad, board
    finally:
        session.stop()
