#!/usr/bin/env python3
"""Pull a plan from a Fly.io Sprite, install its mod into Windows Factorio,
and copy the map exchange string to the Windows clipboard."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_REPO = "/home/sprite/tastorio"
REMOTE_BIN = f"{REMOTE_REPO}/target/release/tastorio"


def run(cmd: list[str], *, input_text: str | None = None, capture: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=capture,
        check=False,
    )
    if proc.returncode != 0:
        if capture:
            if proc.stdout:
                sys.stderr.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
        sys.exit(proc.returncode)
    return proc


def fly_target_args(org: str | None, sprite: str | None) -> list[str]:
    args: list[str] = []
    if org:
        args += ["-o", org]
    if sprite:
        args += ["-s", sprite]
    return args


def find_windows_mods_dir() -> Path:
    users_dir = Path("/mnt/c/Users")
    candidates = sorted(users_dir.glob("*/AppData/Roaming/Factorio/mods"))
    if not candidates:
        sys.exit("error: could not find Windows Factorio mods directory under /mnt/c/Users/*/AppData/Roaming/Factorio/mods")
    return candidates[0]


def install_remote_zip(target: list[str], remote_plan: str, seed: int, mods_dir: Path, tmp_dir: Path) -> Path:
    remote_out = f"/tmp/sprite-mod-{seed}"
    run(["fly", "sprites", "exec", *target, "--", REMOTE_BIN, "export", remote_plan, "--out", remote_out, "--zip"])
    find_zip = run(["fly", "sprites", "exec", *target, "--", "bash", "-c", f"ls -1 {remote_out}/*.zip | head -n 1"])
    remote_zip = find_zip.stdout.strip()
    if not remote_zip:
        sys.exit(f"error: no exported zip found in {remote_out} on sprite")

    local_zip = tmp_dir / Path(remote_zip).name
    run(["fly", "sprites", "file", "pull", *target, remote_zip, str(local_zip)])

    dest = mods_dir / "tastorio-run"
    if dest.exists():
        shutil.rmtree(dest)
    with zipfile.ZipFile(local_zip) as zf:
        zf.extractall(mods_dir)
    # Zip extracts into tastorio-run_<ver>/; normalize to tastorio-run/ to match `tastorio export --install`.
    extracted = [p for p in mods_dir.glob("tastorio-run_*") if p.is_dir()]
    if extracted and not dest.exists():
        extracted[0].rename(dest)

    mod_list_path = mods_dir / "mod-list.json"
    if mod_list_path.exists():
        data = json.loads(mod_list_path.read_text())
        mods = data.setdefault("mods", [])
        for entry in mods:
            if entry.get("name") == "tastorio-run":
                entry["enabled"] = True
                break
        else:
            mods.append({"name": "tastorio-run", "enabled": True})
        mod_list_path.write_text(json.dumps(data, indent=2) + "\n")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote_plan", help="Path to plan JSON on the Sprite (e.g. /tmp/plan.json)")
    parser.add_argument("--org", default=None, help="Fly.io org slug (defaults to .sprite in repo)")
    parser.add_argument("--sprite", default=None, help="Sprite name (defaults to .sprite in repo)")
    parser.add_argument("--seed", type=int, default=None, help="Override seed from plan JSON")
    parser.add_argument(
        "--map-gen-settings",
        default=f"{REMOTE_REPO}/plans/any-percent-map-gen.json",
        help="Remote map-gen-settings path for exchange string (default: plans/any-percent-map-gen.json)",
    )
    parser.add_argument(
        "--remote-export",
        action="store_true",
        help="Export mod on the Sprite and pull the zip (use when exporter.rs or mods/ changed on Sprite)",
    )
    parser.add_argument("--mods-dir", type=Path, default=None, help="Override Windows Factorio mods directory")
    parser.add_argument("--print", dest="print_exchange", action="store_true", help="Also print the exchange string")
    args = parser.parse_args()

    target = fly_target_args(args.org, args.sprite)

    with tempfile.TemporaryDirectory(prefix="sprite-install-") as tmp:
        tmp_dir = Path(tmp)
        local_plan = tmp_dir / Path(args.remote_plan).name
        run(["fly", "sprites", "file", "pull", *target, args.remote_plan, str(local_plan)])

        plan = json.loads(local_plan.read_text())
        seed = args.seed if args.seed is not None else plan.get("seed")
        if seed is None:
            sys.exit("error: plan JSON has no 'seed' field; pass --seed")

        if args.remote_export:
            mods_dir = args.mods_dir or find_windows_mods_dir()
            installed = install_remote_zip(target, args.remote_plan, seed, mods_dir, tmp_dir)
            install_line = f"installed {installed} (via remote export)"
        else:
            local_bin = REPO_ROOT / "target" / "release" / "tastorio"
            out_dir = tmp_dir / "mod"
            cmd = [str(local_bin), "export", str(local_plan), "--out", str(out_dir), "--install"]
            if args.mods_dir:
                cmd.append(str(args.mods_dir))
            proc = run(cmd)
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            install_line = lines[-1] if lines else "installed"

        # Fetch map exchange string directly from the Sprite (avoids local Factorio inspection).
        ex_proc = run(
            [
                "fly",
                "sprites",
                "exec",
                *target,
                "--",
                REMOTE_BIN,
                "exchange",
                "--seed",
                str(seed),
                "--map-gen-settings",
                args.map_gen_settings,
            ]
        )
        exchange = next((line.strip() for line in ex_proc.stdout.splitlines() if line.strip().startswith(">>>")), "")
        if not exchange:
            sys.exit(f"error: could not parse exchange string from sprite output:\n{ex_proc.stdout}")

        run(["powershell.exe", "-NoProfile", "-Command", "$input | Set-Clipboard"], input_text=exchange)

        print(f"seed: {seed} ({plan.get('goal', 'unknown goal')}, {len(plan.get('steps', []))} steps)")
        print(install_line)
        print("copied map exchange string to Windows clipboard")
        if args.print_exchange:
            print(exchange)


if __name__ == "__main__":
    main()
