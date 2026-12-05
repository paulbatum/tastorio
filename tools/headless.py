"""Run the locked headless Factorio in isolated work directories, and inspect seeds.

Each work directory holds its own config.ini and write-data (saves, mods, script-output), so runs never
touch the user's Factorio install and may run concurrently. Only `base` plus the requested mod
directories are enabled. See docs/headless.md for what a headless run can and cannot do.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from tools import common, resources
from tools.common import fail

SEED_INSPECTOR = common.ROOT / "mods" / "seed-inspector"
# Crude oil wells are scattered a few tiles apart, so they need a wider gap to form one field.
PATCH_GAPS = {"crude-oil": 12}
DEFAULT_PATCH_GAP = 2


@dataclass
class BenchmarkResult:
    returncode: int
    stdout: str
    stderr: str
    script_output_dir: Path


def _executable() -> Path:
    lock = common.load_lock()
    path = resources.executable(lock)
    if not path.is_file():
        fail(f"{path} is missing; run `uv run python -m tools.resources sync`")
    return path


def _mod_name(mod_dir: Path) -> str:
    try:
        return json.loads((mod_dir / "info.json").read_text(encoding="utf-8"))["name"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        fail(f"{mod_dir} is not a mod directory: {error!r}")


def _prepare(work_dir: Path, mods: list[Path] | None) -> list[str]:
    """Write config.ini and a fresh mods directory into `work_dir`; return the factorio argument prefix."""
    work_dir = Path(work_dir).resolve()
    write_data = work_dir / "write-data"
    lock = common.load_lock()
    read_data = (resources.version_dir(lock) / "headless/factorio/data").resolve()
    config = write_data / "config/config.ini"
    common.write_atomic(config, f"[path]\nread-data={read_data}\nwrite-data={write_data}\n")
    mod_dir = write_data / "mods"
    shutil.rmtree(mod_dir, ignore_errors=True)
    mod_dir.mkdir(parents=True)
    extra = []
    for source in mods or []:
        source = Path(source)
        name = _mod_name(source)
        shutil.copytree(source, mod_dir / name)
        extra.append(name)
    listing = [{"name": name, "enabled": name == "base"} for name in resources.BUNDLED_MODS]
    listing += [{"name": name, "enabled": True} for name in extra]
    common.write_atomic(mod_dir / "mod-list.json", json.dumps({"mods": listing}))
    return [str(_executable()), "--config", str(config), "--mod-directory", str(mod_dir)]


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def create_save(work_dir, save_name: str, seed: int | None = None, map_gen_settings: dict | None = None, mods=None) -> Path:
    """Create a new map save in `work_dir/write-data/saves/` and return its path."""
    work_dir = Path(work_dir).resolve()
    command = _prepare(work_dir, mods)
    save = work_dir / "write-data/saves" / (save_name if save_name.endswith(".zip") else f"{save_name}.zip")
    save.parent.mkdir(parents=True, exist_ok=True)
    save.unlink(missing_ok=True)
    command += ["--create", str(save)]
    if map_gen_settings is not None:
        settings = work_dir / "map-gen-settings.json"
        common.write_atomic(settings, json.dumps(map_gen_settings))
        command += ["--map-gen-settings", str(settings)]
    if seed is not None:
        command += ["--map-gen-seed", str(seed)]
    result = _run(command, work_dir)
    if result.returncode or not save.is_file():
        fail(f"factorio --create failed ({result.returncode}); see {work_dir / 'write-data/factorio-current.log'}")
    return save


def run_benchmark(work_dir, save_path, ticks: int, mods=None) -> BenchmarkResult:
    """Load `save_path` and run `ticks` updates with `mods` enabled; script output lands in the result's dir."""
    work_dir = Path(work_dir).resolve()
    command = _prepare(work_dir, mods)
    output = work_dir / "write-data/script-output"
    shutil.rmtree(output, ignore_errors=True)
    command += ["--benchmark", str(Path(save_path).resolve()), "--benchmark-ticks", str(int(ticks))]
    result = _run(command, work_dir)
    return BenchmarkResult(result.returncode, result.stdout, result.stderr, output)


def _as_list(value) -> list:
    # table_to_json writes an empty Lua table as {}.
    return value if isinstance(value, list) else []


def cluster_patches(resource_tiles: list[dict], spawn: dict, gaps: dict | None = None) -> list[dict]:
    """Group resource tiles into patches: same name, within the name's gap (Chebyshev, in tiles) of each other."""
    gaps = PATCH_GAPS if gaps is None else gaps
    by_name: dict[str, list[dict]] = {}
    for tile in resource_tiles:
        by_name.setdefault(tile["name"], []).append(tile)
    patches = []
    for name, tiles in sorted(by_name.items()):
        gap = gaps.get(name, DEFAULT_PATCH_GAP)
        cells = {(math.floor(t["x"]), math.floor(t["y"])): i for i, t in enumerate(tiles)}
        parent = list(range(len(tiles)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for (x, y), i in cells.items():
            for dx in range(-gap, gap + 1):
                for dy in range(-gap, gap + 1):
                    j = cells.get((x + dx, y + dy))
                    if j is not None:
                        parent[root(i)] = root(j)
        groups: dict[int, list[dict]] = {}
        for i, tile in enumerate(tiles):
            groups.setdefault(root(i), []).append(tile)
        for members in groups.values():
            xs = [t["x"] for t in members]
            ys = [t["y"] for t in members]
            nearest = min(members, key=lambda t: math.dist((t["x"], t["y"]), (spawn["x"], spawn["y"])))
            patches.append({
                "name": name,
                "tile_count": len(members),
                "total_amount": sum(t.get("amount", 0) for t in members),
                "centroid": {"x": sum(xs) / len(xs), "y": sum(ys) / len(ys)},
                "bbox": {"min_x": min(xs), "min_y": min(ys), "max_x": max(xs), "max_y": max(ys)},
                "nearest_to_spawn": {
                    "x": nearest["x"],
                    "y": nearest["y"],
                    "distance": math.dist((nearest["x"], nearest["y"]), (spawn["x"], spawn["y"])),
                },
            })
    patches.sort(key=lambda p: (p["nearest_to_spawn"]["distance"], p["name"]))
    return patches


def nearest_water(water_tiles: list[dict], spawn: dict) -> dict | None:
    """The water tile (by its left-top tile position) whose centre is closest to spawn, with that distance."""
    if not water_tiles:
        return None
    centre = lambda t: (t["x"] + 0.5, t["y"] + 0.5)
    tile = min(water_tiles, key=lambda t: math.dist(centre(t), (spawn["x"], spawn["y"])))
    return {"x": tile["x"], "y": tile["y"], "distance": math.dist(centre(tile), (spawn["x"], spawn["y"]))}


def summarize(seed_map: dict) -> dict:
    """Normalise the raw seed-inspector dump and add derived `resource_patches` and `nearest_water`."""
    result = dict(seed_map)
    for key in ("resources", "rocks", "trees", "cliffs", "water_tiles"):
        result[key] = _as_list(seed_map.get(key))
    result["resource_patches"] = cluster_patches(result["resources"], result["spawn"])
    result["nearest_water"] = nearest_water(result["water_tiles"], result["spawn"])
    return result


def inspect_seed(seed: int, radius: int = 128, out_path=None, map_gen_settings: dict | None = None, work_dir=None) -> dict:
    """Generate a fresh map for `seed` and return the starting area within `radius` tiles of spawn."""
    if radius <= 0:
        fail("radius must be positive")
    with tempfile.TemporaryDirectory(prefix="tastorio-seed-") as temporary:
        work = Path(work_dir) if work_dir else Path(temporary)
        mod = work / "mod-src" / "seed-inspector"
        shutil.rmtree(mod, ignore_errors=True)
        shutil.copytree(SEED_INSPECTOR, mod)
        (mod / "config.lua").write_text(f"return {{radius = {int(radius)}}}\n")
        save = create_save(work, "seed", seed=seed, map_gen_settings=map_gen_settings)
        result = run_benchmark(work, save, ticks=1, mods=[mod])
        dump = result.script_output_dir / "seed-map.json"
        if result.returncode or not dump.is_file():
            detail = (result.stdout + result.stderr).strip().splitlines()[-10:]
            fail(f"seed inspection failed ({result.returncode}):\n" + "\n".join(detail))
        seed_map = summarize(json.loads(dump.read_text(encoding="utf-8")))
    if out_path is not None:
        common.write_atomic(Path(out_path), json.dumps(seed_map, indent=1) + "\n")
    return seed_map


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.headless", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="dump the starting area of a seed as JSON")
    inspect.add_argument("--seed", type=int, required=True)
    inspect.add_argument("--radius", type=int, default=128, help="half-width of the square around spawn, in tiles")
    inspect.add_argument("--out", type=Path, help="write the full JSON here")
    inspect.add_argument("--map-gen-settings", type=Path, help="map-gen-settings JSON file")
    args = parser.parse_args(argv)

    def inspect_command():
        settings = None
        if args.map_gen_settings:
            try:
                settings = json.loads(args.map_gen_settings.read_text(encoding="utf-8"))
            except ValueError as error:
                fail(f"cannot parse {args.map_gen_settings}: {error}")
        seed_map = inspect_seed(args.seed, args.radius, args.out, settings)
        summary = {
            "seed": seed_map["seed"],
            "spawn": seed_map["spawn"],
            "counts": {key: len(seed_map[key]) for key in ("resources", "rocks", "trees", "cliffs", "water_tiles")},
            "nearest_water": seed_map["nearest_water"],
            "nearest_patches": {},
        }
        for patch in seed_map["resource_patches"]:
            summary["nearest_patches"].setdefault(patch["name"], patch)
        print(json.dumps(summary, indent=1))

    return common.run(inspect_command)


if __name__ == "__main__":
    raise SystemExit(main())
