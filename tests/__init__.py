"""Test package initialization with Windows TemporaryDirectory cleanup resilience."""
from __future__ import annotations

import gc
import os
import tempfile

if os.name == "nt":
    _orig_td_init = tempfile.TemporaryDirectory.__init__
    _orig_td_cleanup = tempfile.TemporaryDirectory.cleanup

    def _win_td_init(self, suffix=None, prefix=None, dir=None, ignore_cleanup_errors=True):
        return _orig_td_init(self, suffix=suffix, prefix=prefix, dir=dir, ignore_cleanup_errors=ignore_cleanup_errors)

    def _win_td_cleanup(self):
        gc.collect()
        return _orig_td_cleanup(self)

    tempfile.TemporaryDirectory.__init__ = _win_td_init  # type: ignore[method-assign]
    tempfile.TemporaryDirectory.cleanup = _win_td_cleanup  # type: ignore[method-assign]
