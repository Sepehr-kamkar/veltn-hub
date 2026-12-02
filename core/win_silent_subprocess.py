"""Veltn Core v1.1.3 — Zero-Flash Silent Subprocess Patch for Windows (/core/win_silent_subprocess.py).

When Veltn runs via `pythonw.exe` (Desktop shortcut) on Windows, any child `subprocess.run` / `Popen`
call without `CREATE_NO_WINDOW` flashes a black CMD window on screen. Calling `enable_silent_windows_subprocesses()`
once at startup injects `CREATE_NO_WINDOW` (0x08000000) into all child processes unless `CREATE_NEW_CONSOLE`
is explicitly requested.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any

_PATCHED = False
CREATE_NO_WINDOW_FLAG = 0x08000000
CREATE_NEW_CONSOLE_FLAG = 0x00000010


def enable_silent_windows_subprocesses(*, force: bool = False) -> bool:
    """Monkey-patch `subprocess.Popen.__init__` on Windows to default `creationflags` to `CREATE_NO_WINDOW`."""
    global _PATCHED
    if _PATCHED:
        return True
    if not force and os.name != "nt":
        return False

    orig_init = subprocess.Popen.__init__

    def _silent_popen_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if os.name == "nt":
            flags = int(kwargs.get("creationflags", 0) or 0)
            if not (flags & CREATE_NEW_CONSOLE_FLAG):
                kwargs["creationflags"] = flags | getattr(subprocess, "CREATE_NO_WINDOW", CREATE_NO_WINDOW_FLAG)
        orig_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = _silent_popen_init  # type: ignore[method-assign]
    _PATCHED = True
    return True
