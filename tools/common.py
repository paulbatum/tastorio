"""Lock file, download cache, and file helpers shared by the resource tools."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "resources.lock.json"
CACHE = ROOT / ".cache" / "downloads"
RESOURCES = ROOT / "resources"

VERSION_RE = re.compile(r"\d+\.\d+\.\d+")
DIGEST_RE = re.compile(r"[0-9a-f]{64}")


class ToolError(Exception):
    """An expected failure, reported to the user without a traceback."""


def fail(message: str):
    raise ToolError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_line(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"


def write_atomic(path: Path, data: bytes | str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(temporary, path)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "tastorio-resource-tool/1"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.read()
    except OSError as error:
        fail(f"download failed ({url}): {error}")


def locked_bytes(digest: str, label: str, produce: Callable[[], bytes] | None = None) -> bytes:
    """Return the content pinned by `digest` from the cache, or from `produce` on a miss.

    Without `produce` the lookup is offline. Content that does not match is never cached.
    """
    path = CACHE / digest
    if path.is_file():
        data = path.read_bytes()
        if sha256(data) != digest:
            fail(f"cached {label} is corrupt; delete {path} and sync again")
        return data
    if produce is None:
        fail(f"{label} is not cached; run sync")
    data = produce()
    if sha256(data) != digest:
        fail(f"{label} does not match the locked sha256 (expected {digest}, got {sha256(data)})")
    write_atomic(path, data)
    return data


def load_lock() -> dict:
    try:
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        valid = (
            lock["schema"] == 1
            and VERSION_RE.fullmatch(lock["factorio_version"])
            and all(
                lock["sources"][kind]["url"].startswith("https://")
                and DIGEST_RE.fullmatch(lock["sources"][kind]["sha256"])
                for kind in ("api", "headless")
            )
        )
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:
        fail(f"cannot read {LOCK.name}: {error!r}")
    if not valid:
        fail(f"malformed {LOCK.name}")
    return lock


def write_lock(lock: dict):
    write_atomic(LOCK, json.dumps(lock, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


def run(command: Callable[[], None]) -> int:
    try:
        command()
    except (ToolError, OSError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
