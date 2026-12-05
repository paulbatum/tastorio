import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import common


class WorkspaceTest(unittest.TestCase):
    """Runs each test against a temporary workspace with its own lock, cache, and resources."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        paths = {
            "ROOT": self.root,
            "LOCK": self.root / "resources.lock.json",
            "CACHE": self.root / ".cache/downloads",
            "RESOURCES": self.root / "resources",
        }
        for name, path in paths.items():
            patcher = patch.object(common, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.lock = {
            "schema": 1,
            "factorio_version": "2.1.25",
            "sources": {kind: {"url": f"https://example.invalid/{kind}", "sha256": "a" * 64} for kind in ("api", "headless")},
        }
        self.write_lock()

    def write_lock(self):
        common.LOCK.write_text(json.dumps(self.lock))
