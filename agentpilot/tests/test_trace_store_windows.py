"""Windows compatibility for the TraceStore owner-only check (#131).

``TraceStore`` used to call ``os.geteuid()`` on every construction; that
attribute does not exist on Windows, so no store could be created there.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentpilot.search import trace_store as trace_store_module
from agentpilot.search.trace_store import TraceStore, TraceStoreSecurityError


class _OsProxy:
    """Stand-in for the ``os`` module inside one module's namespace.

    Flips ``os.name`` / ``os.geteuid`` for the module under test without
    touching the real ``os`` module, which pathlib consults at runtime.
    """

    def __init__(self, name, geteuid):
        self._name = name
        self._geteuid = geteuid

    @property
    def name(self):
        return self._name

    def __getattr__(self, item):
        if item == "geteuid":
            if self._geteuid is None:
                raise AttributeError("module 'os' has no attribute 'geteuid'")
            return lambda: self._geteuid
        return getattr(os, item)


class _FakeDirStat:
    """Minimal lstat() result with POSIX owner/mode fields."""

    def __init__(self, uid, mode):
        self.st_uid = uid
        self.st_mode = mode


class TraceStorePlatformTests(unittest.TestCase):
    def test_constructs_without_posix_owner_semantics(self):
        """Windows has no usable st_uid/geteuid: the owner/mode guard is
        skipped there instead of raising AttributeError (#131)."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            proxy = _OsProxy(name="nt", geteuid=None)
            with mock.patch.object(trace_store_module, "os", proxy):
                store = TraceStore(target)
        self.assertEqual(store.run_root, target.absolute())

    def test_owner_only_check_still_enforced_on_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            target.mkdir()
            owner_uid = target.stat().st_uid
            proxy = _OsProxy(name="posix", geteuid=owner_uid + 1)
            with mock.patch.object(trace_store_module, "os", proxy):
                with self.assertRaises(TraceStoreSecurityError):
                    TraceStore(target)

    def test_constructs_on_posix_for_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            target.mkdir()
            # lstat is stubbed so this test pins POSIX semantics even on
            # hosts (Windows) whose real st_mode carries no 0o700 bits.
            import stat as stat_module

            listing = _FakeDirStat(uid=1234, mode=stat_module.S_IFDIR | 0o700)
            proxy = _OsProxy(name="posix", geteuid=1234)
            with mock.patch.object(trace_store_module, "os", proxy), mock.patch.object(
                Path, "lstat", return_value=listing
            ):
                store = TraceStore(target)
        self.assertEqual(store.run_root, target.absolute())


if __name__ == "__main__":
    unittest.main()
