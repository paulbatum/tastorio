"""Acquire, verify, and index the version-locked Factorio resources."""
from __future__ import annotations

import argparse
import io
import json
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Callable

from tools import common
from tools.common import fail

API_DOCUMENTS = {"runtime-api.json": "runtime", "prototype-api.json": "prototype"}
BUNDLED_MODS = ("base", "quality", "elevated-rails", "space-age")
PROFILES = {"base": ["base"], "space-age": list(BUNDLED_MODS)}
CHECKSUMS_URL = "https://www.factorio.com/download/sha256sums/"
STAMP = ".archive-sha256"


def version_dir(lock: dict) -> Path:
    return common.RESOURCES / lock["factorio_version"]


def executable(lock: dict) -> Path:
    return version_dir(lock) / "headless/factorio/bin/x64/factorio"


def check_api(read: Callable[[str], bytes], version: str):
    for filename, stage in API_DOCUMENTS.items():
        try:
            document = json.loads(read(filename))
        except (OSError, KeyError, ValueError) as error:
            fail(f"cannot read {filename}: {error}")
        if not isinstance(document, dict) or document.get("application_version") != version or document.get("stage") != stage:
            fail(f"{filename} does not describe the {stage} API of Factorio {version}")


def check_executable(path: Path, version: str):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        fail("the headless build requires Linux x86-64; use `sync --only api` elsewhere")
    result = subprocess.run([str(path), "--version"], capture_output=True, text=True)
    if result.returncode or not re.search(rf"^Version: {re.escape(version)} ", result.stdout, re.M):
        fail(f"{path} is not Factorio {version}")


def install(lock: dict, kind: str):
    source = lock["sources"][kind]
    version = lock["factorio_version"]
    data = common.locked_bytes(source["sha256"], f"{kind} archive", lambda: common.fetch(source["url"]))
    target = version_dir(lock) / kind
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{kind}-", dir=target.parent))
    try:
        if kind == "api":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                archive.extractall(stage)
            check_api(lambda name: (stage / "files" / name).read_bytes(), version)
        else:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as archive:
                archive.extractall(stage, filter="data")
            check_executable(stage / "factorio/bin/x64/factorio", version)
        (stage / STAMP).write_text(source["sha256"] + "\n")
        stage.chmod(0o755)
        shutil.rmtree(target, ignore_errors=True)
        stage.rename(target)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def sync(only: str | None = None):
    lock = common.load_lock()
    for kind in [only] if only else ["api", "headless"]:
        install(lock, kind)


def verify():
    lock = common.load_lock()
    version = lock["factorio_version"]
    for kind in ("api", "headless"):
        stamp = version_dir(lock) / kind / STAMP
        if not stamp.is_file() or stamp.read_text().strip() != lock["sources"][kind]["sha256"]:
            fail(f"{kind} is not installed from the locked archive; run sync")
    check_api(lambda name: (version_dir(lock) / "api/files" / name).read_bytes(), version)
    check_executable(executable(lock), version)
    for profile in PROFILES:
        if dump_dir(lock, profile).exists():
            check_dump(lock, profile)


def lock_version(version: str):
    if not common.VERSION_RE.fullmatch(version):
        fail("VERSION must be an exact major.minor.patch release")
    lock = common.load_lock() if common.LOCK.is_file() else {"schema": 1}
    checksums = common.fetch(CHECKSUMS_URL).decode("utf-8", "replace")
    found = re.search(rf"^([0-9a-f]{{64}})\s+\*?factorio-headless_linux_{re.escape(version)}\.tar\.xz\s*$", checksums, re.M)
    if not found:
        fail(f"Wube publishes no headless checksum for {version}")
    api_url = f"https://lua-api.factorio.com/{version}/static/archive.zip"
    api = common.fetch(api_url)
    with zipfile.ZipFile(io.BytesIO(api)) as archive:
        check_api(lambda name: archive.read(f"files/{name}"), version)
    api_digest = common.sha256(api)
    common.locked_bytes(api_digest, "api archive", lambda: api)
    lock["factorio_version"] = version
    lock["sources"] = {
        "api": {"url": api_url, "sha256": api_digest},
        "headless": {"url": f"https://www.factorio.com/get-download/{version}/headless/linux64", "sha256": found.group(1)},
    }
    common.write_lock(lock)


def dump_dir(lock: dict, profile: str) -> Path:
    return version_dir(lock) / "derived" / profile


def provenance(lock: dict, profile: str) -> dict:
    return {
        "factorio_version": lock["factorio_version"],
        "headless_sha256": lock["sources"]["headless"]["sha256"],
        "mods": PROFILES[profile],
    }


def mod_list(profile: str) -> dict:
    return {"mods": [{"name": name, "enabled": name in PROFILES[profile]} for name in BUNDLED_MODS]}


def check_dump(lock: dict, profile: str) -> Path:
    directory = dump_dir(lock, profile)
    data_raw = directory / "write-data/script-output/data-raw-dump.json"
    try:
        recorded = json.loads((directory / "provenance.json").read_text())
    except (OSError, ValueError):
        recorded = None
    if recorded != provenance(lock, profile) or not data_raw.is_file():
        fail(f"the {profile} dump is missing or was not generated from the current lock; run dump --profile {profile}")
    return data_raw


def dump(profile: str):
    lock = common.load_lock()
    check_executable(executable(lock), lock["factorio_version"])
    directory = dump_dir(lock, profile)
    write_data = directory / "write-data"
    shutil.rmtree(directory, ignore_errors=True)
    common.write_atomic(write_data / "mods/mod-list.json", json.dumps(mod_list(profile)))
    config = write_data / "config/config.ini"
    read_data = (version_dir(lock) / "headless/factorio/data").resolve()
    common.write_atomic(config, f"[path]\nread-data={read_data}\nwrite-data={write_data.resolve()}\n")
    for flag in ("--dump-data", "--dump-prototype-locale"):
        command = [str(executable(lock)), "--config", str(config), "--mod-directory", str(write_data / "mods"), flag]
        if subprocess.run(command, cwd=directory, stdout=subprocess.DEVNULL).returncode:
            fail(f"factorio {flag} failed; see {write_data / 'factorio-current.log'}")
    common.write_atomic(directory / "provenance.json", common.json_line(provenance(lock, profile)))
    check_dump(lock, profile)


def api_symbols(read: Callable[[str], bytes]) -> list[dict]:
    """Locate every documented API symbol: its stage, kind, qualified name, and doc page."""
    rows = []

    def add(stage, kind, name, doc, **extra):
        rows.append({"stage": stage, "kind": kind, "name": name, "doc": doc, **extra})

    def members(stage, owner, page, kinds):
        for key, kind in kinds.items():
            for member in owner.get(key) or []:
                add(stage, kind, f"{owner['name']}.{member['name']}", f"{page}#{member['name']}")

    def defines(group, prefix):
        name = f"{prefix}.{group['name']}"
        add("runtime", "define", name, f"defines.html#{name}")
        for value in group.get("values") or []:
            add("runtime", "define", f"{name}.{value['name']}", f"defines.html#{name}.{value['name']}")
        for subgroup in group.get("subkeys") or []:
            defines(subgroup, name)

    runtime = json.loads(read("runtime-api.json"))
    for item in runtime["classes"]:
        page = f"classes/{item['name']}.html"
        add("runtime", "class", item["name"], page)
        members("runtime", item, page, {"methods": "method", "attributes": "attribute"})
    for item in runtime["events"]:
        add("runtime", "event", item["name"], f"events.html#{item['name']}")
    for item in runtime["concepts"]:
        add("runtime", "concept", item["name"], f"concepts/{item['name']}.html")
    for item in runtime["global_objects"]:
        add("runtime", "global_object", item["name"], f"classes/{item['type']}.html")
    for item in runtime["global_functions"]:
        add("runtime", "global_function", item["name"], "auxiliary/libraries.html")
    for item in runtime["defines"]:
        defines(item, "defines")

    prototype = json.loads(read("prototype-api.json"))
    for item in prototype["prototypes"]:
        page = f"prototypes/{item['name']}.html"
        extra = {"typename": item["typename"]} if item.get("typename") else {}
        add("prototype", "prototype", item["name"], page, **extra)
        members("prototype", item, page, {"properties": "property"})
    for item in prototype["types"]:
        if item.get("inline"):
            continue
        page = f"types/{item['name']}.html"
        add("prototype", "type", item["name"], page)
        members("prototype", item, page, {"properties": "property"})
    return sorted(rows, key=lambda row: (row["name"], row["stage"], row["kind"]))


def index():
    lock = common.load_lock()
    api = version_dir(lock) / "api/files"
    check_api(lambda name: (api / name).read_bytes(), lock["factorio_version"])
    out = version_dir(lock) / "indexes"
    rows = api_symbols(lambda name: (api / name).read_bytes())
    common.write_atomic(out / "api-symbols.jsonl", "".join(map(common.json_line, rows)))
    for profile in PROFILES:
        if not dump_dir(lock, profile).exists():
            continue
        data_raw = json.loads(check_dump(lock, profile).read_text(encoding="utf-8"))
        rows = sorted((kind, name) for kind, prototypes in data_raw.items() for name in prototypes)
        lines = (common.json_line({"type": kind, "name": name}) for kind, name in rows)
        common.write_atomic(out / f"prototypes-{profile}.jsonl", "".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync", help="download and extract the locked resources").add_argument("--only", choices=("api", "headless"))
    commands.add_parser("verify", help="check installed resources against the lock, offline")
    commands.add_parser("dump", help="generate data.raw and prototype locale").add_argument("--profile", choices=tuple(PROFILES), required=True)
    commands.add_parser("index", help="write locator indexes for the API and any dumps")
    commands.add_parser("lock", help="re-lock to another exact game version").add_argument("version")
    args = parser.parse_args()
    actions = {
        "sync": lambda: sync(args.only),
        "verify": verify,
        "dump": lambda: dump(args.profile),
        "index": index,
        "lock": lambda: lock_version(args.version),
    }
    return common.run(actions[args.command])


if __name__ == "__main__":
    raise SystemExit(main())
