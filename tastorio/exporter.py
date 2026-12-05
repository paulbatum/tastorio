"""Compile plans to FTG-format steps.lua, package them as a runner mod, and run them headless.

`emit_steps_lua` writes `step[n] = {n, "<action>", <positional args>, <modifiers>}` lines ending in `{"break"}`,
the layout the FTG generator emits. Two runners execute them:

- `ftg` (mods/ftg-runner/, vendored FTG runtime): needs a player, so it is for single player and sharing. `mine`
  position 4 is a tick count; FTG also advances when the mined entity is destroyed, so 1000 means "All".
- `tastorio` (mods/tastorio-runner/): also runs headless and writes a trace. `mine` position 4 is a tick limit
  (`math.huge` when unbounded) and `amount = n` counts operations.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tastorio.prototypes import Prototypes
from tastorio.steps import Plan, Step
from tastorio.validator import at, contains, rotate
from tools import common, headless
from tools.common import fail

RUNNERS = {"ftg": common.ROOT / "mods" / "ftg-runner", "tastorio": common.ROOT / "mods" / "tastorio-runner"}
FTG_FILES = ("control.lua", "goals.lua", "settings.lua", "locale/en/locale.cfg")
FTG_GOALS = ("Any%", "Steel Axe", "Getting On Track Like A Pro", "Supply challenge")
FTG_MINE_ALL = 1000
WSL_MODS_GLOB = "/mnt/c/Users/*/AppData/Roaming/Factorio/mods"
ACTIONS = {"cancel_craft": "cancel crafting", "never_idle": "never idle", "keep_walking": "keep walking",
           "keep_on_path": "keep on path", "keep_crafting": "keep crafting"}
LUA_MODIFIERS = ("cancel", "no_order", "wait_for", "walk_towards", "all")
EQUIP_SLOTS = {"armor": "Armor", "gun": "Weapon"}
DEFAULT_SLOT = "defines.inventory.chest"


class Raw(str):
    """Lua source emitted verbatim, such as `defines.direction.north`."""


def lua(value) -> str:
    match value:
        case Raw():
            return str(value)
        case None:
            return "nil"
        case bool():
            return "true" if value else "false"
        case float() if math.isinf(value):
            return "math.huge" if value > 0 else "-math.huge"
        case float() if value.is_integer():
            return str(int(value))
        case int() | float():
            return repr(value)
        case str():
            escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
            return f'"{escaped}"'
        case tuple() | list():
            return "{" + ", ".join(lua(v) for v in value) + "}"
    raise TypeError(f"cannot write {value!r} as Lua")


class _Emitter:
    def __init__(self, prototypes: Prototypes, runner: str):
        self.p = prototypes
        self.runner = runner
        self.placed: dict[tuple[float, float], tuple[str, str | None]] = {}  # position -> (entity, direction)

    def entity_at(self, position) -> str | None:
        if position in self.placed:
            return self.placed[position][0]
        for spot, (name, direction) in self.placed.items():
            if contains(at(rotate(self.p.entities[name].selection_box, direction), spot), position):
                return name
        return None

    def slot(self, step: Step, roles: tuple[str | None, ...]) -> Raw:
        entity = self.entity_at(step.position)
        if entity:
            for role in (step.inventory,) if step.inventory else roles:
                if role and (slot := self.p.inventory_slot_for(entity, role)):
                    return Raw(slot)
        return Raw(DEFAULT_SLOT)

    def args(self, step: Step) -> tuple[list, dict]:
        """Positional arguments after the action name, and extra named fields."""
        pos = step.position
        match step.kind:
            case "walk" | "launch":
                return [pos], {}
            case "mine":
                building = self.placed.pop(pos, None)
                if self.runner == "ftg":
                    return [pos, step.ticks if step.ticks is not None else self.ftg_mine_ticks(step, building)], {}
                if step.ticks is not None and step.amount is None:
                    return [pos, step.ticks], {}
                return [pos, math.inf if step.ticks is None else step.ticks], {"amount": step.amount or 1}
            case "craft" | "cancel_craft":
                return [step.amount or -1, step.recipe], {}
            case "build":
                if entity := self.p.placed_entity(step.item):
                    self.placed[pos] = (entity.name, step.direction)
                return [pos, step.item, Raw(f"defines.direction.{step.direction or 'north'}")], {}
            case "put":
                fuel = "fuel" if self.p.items[step.item].fuel_categories else None
                return [pos, step.item, step.amount or -1, self.slot(step, (fuel, "input", "chest"))], {}
            case "take":
                return [pos, step.item, step.amount or -1, self.slot(step, ("output", "chest"))], {}
            case "rotate":
                return [pos, step.reverse], {}
            case "recipe":
                return [pos, step.recipe], {}
            case "tech":
                return [step.tech], {}
            case "limit":
                return [pos, -1 if step.amount is None else step.amount, self.slot(step, ("chest",))], {}
            case "priority":
                return [pos, step.input_priority or "none", step.output_priority or "none"], {}
            case "filter":
                entity = self.entity_at(pos)
                kind = entity and self.p.entities[entity].type
                return [pos, step.item or "none", step.slot or 1, kind if kind in ("splitter", "inserter") else "inventory"], {}
            case "drop" | "throw":
                return [pos, step.item], {}
            case "pick" | "wait":
                return [step.ticks or 1], {}
            case "drive":
                return [step.ticks or 1, Raw(f"defines.riding.acceleration.{step.acceleration or 'nothing'}"),
                        Raw(f"defines.riding.direction.{step.steering or 'straight'}")], {}
            case "equip":
                item_type = self.p.items[step.item].type
                slot = EQUIP_SLOTS.get(item_type, "Ammo")
                return [-1 if step.amount is None else step.amount, step.item,
                        slot if slot == "Armor" else f"{slot} {step.slot or 1}"], {}
            case "shoot":
                return [pos, step.ticks or 1], {}
            case "send":
                return [pos, step.amount], {}
            case "save":
                return [step.name or "tastorio"], {}
            case "speed":
                return [step.speed or 1], {}
        return [], {}

    def ftg_mine_ticks(self, step: Step, building) -> int:
        """Ticks to hand-mine `amount` ore, or FTG's "All" for buildings, trees and rocks (FTG advances when they
        are destroyed). A single operation counts as ore only when it targets a tile centre."""
        amount = step.amount or 1
        on_tile_centre = step.x % 1 == 0.5 and step.y % 1 == 0.5
        if building or (amount == 1 and not on_tile_centre):
            return FTG_MINE_ALL
        # +2 ticks: 1 tick for mining_state setup + 1 tick for float completion in Factorio 2.1.
        return math.ceil(amount * self.p.entities["iron-ore"].minable_time * 60 / self.p.character.mining_speed) + 2

    def line(self, n: int, step: Step) -> str:
        positional, named = self.args(step)
        if step.comment:
            named["comment"] = step.comment
        named.update({m: True for m in LUA_MODIFIERS if getattr(step, m)})
        parts = [lua(n), lua(ACTIONS.get(step.kind, step.kind))] + [lua(v) for v in positional]
        parts += [f"{key} = {lua(value)}" for key, value in named.items()]
        return f"step[{n}] = {{{', '.join(parts)}}}"


def emit_steps_lua(plan: Plan, prototypes: Prototypes, runner: str = "ftg") -> str:
    """The FTG-format steps.lua for `plan`. Inventories are resolved from the entities earlier steps built."""
    emitter = _Emitter(prototypes, runner)
    lines = ["local step = {}", ""]
    lines += [emitter.line(n, step) for n, step in enumerate(plan.steps, 1)]
    lines += [f'step[{len(plan.steps) + 1}] = {{"break"}}', "", "return step", ""]
    return "\n".join(lines)


def goal_tech(plan: Plan, prototypes: Prototypes) -> str | None:
    """The technology named by the goal ("automation" or "research automation"), if any."""
    name = plan.goal.strip().removeprefix("research ").strip()
    return name if name in prototypes.technologies else None


def ftg_goal(plan: Plan) -> str:
    """The FTG goal matching the plan's goal; FTG's goals.lua errors on any other, so the rest run as Any%."""
    goal = plan.goal.strip().lower()
    if goal in ("steel axe", "steel-axe", "research steel-axe"):
        return "Steel Axe"
    return next((g for g in FTG_GOALS if g.lower() == goal), "Any%")


def ftg_variables_lua(plan: Plan, tas_name: str, version: str) -> str:
    """variables.lua as FTG's GenerateScript::AddVariableFile writes it."""
    settings = {"GOAL": ftg_goal(plan), "LOGLEVEL": 1, "PRINT_SAVEGAME": True, "PRINT_TECH": True, "PRINT_COMMENT": True}
    return "".join([
        "--[[ GENERATED FILE - do not modify this file as it is controlled from the FTG GUI ]]\n\n",
        *(f"{key} = {lua(value)}\n" for key, value in settings.items()),
        "\nlocal tas_generator = {\n",
        '\tname = "Tastorio",\n',
        f"\tversion = {lua(version)},\n",
        "\ttas = {\n",
        f"\t\tname = {lua(tas_name)},\n",
        f"\t\ttimestamp = {lua(time.strftime('%Y-%m-%d %H:%M:%S'))},\n",
        "\t},\n}\n\nreturn tas_generator\n",
    ])


def export_mod(plan: Plan, out_dir, prototypes: Prototypes, mod_name: str = "tastorio-run",
               stall_ticks: int = 600, crash_site: bool = True, runner: str = "ftg") -> Path:
    """Write `runner`'s mod ("ftg" or "tastorio") with `plan` as its steps to `out_dir/mod_name` and return it."""
    if runner not in RUNNERS:
        raise ValueError(f"unknown runner {runner!r}; expected one of {sorted(RUNNERS)}")
    mod = Path(out_dir) / mod_name
    shutil.rmtree(mod, ignore_errors=True)
    mod.mkdir(parents=True)
    info = json.loads((RUNNERS["tastorio"] / "info.json").read_text(encoding="utf-8"))
    info.update(name=mod_name, title=f"Tastorio run: {plan.goal}", description=f"TAS for: {plan.goal}")
    (mod / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if runner == "ftg":
        for name in FTG_FILES:
            (mod / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(RUNNERS["ftg"] / name, mod / name)
        variables = ftg_variables_lua(plan, mod_name, info["version"])
    else:
        shutil.copy(RUNNERS["tastorio"] / "control.lua", mod / "control.lua")
        settings = {"GOAL": plan.goal, "GOAL_TECH": goal_tech(plan, prototypes), "STALL_TICKS": int(stall_ticks),
                    "CREATE_CRASH_SITE": crash_site}
        variables = "return {\n" + "".join(f"  {key} = {lua(value)},\n" for key, value in settings.items()) + "}\n"
    (mod / "variables.lua").write_text(variables, encoding="utf-8")
    (mod / "steps.lua").write_text(emit_steps_lua(plan, prototypes, runner), encoding="utf-8")
    return mod


def export_multi_seed_mod(plans: list[Plan], out_dir, prototypes: Prototypes, mod_name: str = "tastorio-run",
                          stall_ticks: int = 600, crash_site: bool = True, runner: str = "ftg") -> Path:
    """Write a runner mod that dispatches between multiple pre-compiled plans by map seed at runtime.

    Uses a Lua 5.2 metatable in `steps.lua` so neither `ftg-runner/control.lua` nor `tastorio-runner/control.lua`
    needs modification. For single-seed community-standard FTG exports, use `export_mod`.
    """
    if not plans:
        raise ValueError("export_multi_seed_mod requires at least one plan")
    seen: set[int] = set()
    for plan in plans:
        if plan.seed is None:
            raise ValueError(f"plan {plan.goal!r} has no seed; multi-seed export requires explicit seeds")
        if plan.seed in seen:
            raise ValueError(f"duplicate seed {plan.seed} in multi-seed export")
        seen.add(plan.seed)
    mod = export_mod(plans[0], out_dir, prototypes, mod_name=mod_name, stall_ticks=stall_ticks,
                     crash_site=crash_site, runner=runner)
    for plan in plans:
        (mod / f"steps_{plan.seed}.lua").write_text(emit_steps_lua(plan, prototypes, runner), encoding="utf-8")
    entries = "\n".join(f'  [{plan.seed}] = require("steps_{plan.seed}"),' for plan in plans)
    default_seed = plans[0].seed
    dispatcher = (
        "local by_seed = {\n"
        f"{entries}\n"
        "}\n"
        "local active\n"
        "local function resolve()\n"
        "  if not active then\n"
        "    local seed = game and game.surfaces and game.surfaces.nauvis and game.surfaces.nauvis.map_gen_settings.seed\n"
        f"    active = by_seed[seed] or by_seed[{default_seed}]\n"
        "  end\n"
        "  return active\n"
        "end\n"
        "return setmetatable({}, {\n"
        "  __index = function(_, k) return resolve()[k] end,\n"
        "  __len = function() return #resolve() end,\n"
        "})\n"
    )
    (mod / "steps.lua").write_text(dispatcher, encoding="utf-8")
    return mod


def zip_mod(mod_dir, out_zip=None) -> Path:
    """Pack `mod_dir` as `<name>_<version>.zip` (beside it by default) with a `<name>_<version>/` top-level folder."""
    mod_dir = Path(mod_dir)
    info = json.loads((mod_dir / "info.json").read_text(encoding="utf-8"))
    stem = f"{info['name']}_{info['version']}"
    out_zip = Path(out_zip) if out_zip else mod_dir.parent / f"{stem}.zip"
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in mod_dir.rglob("*") if p.is_file()):
            archive.write(path, f"{stem}/{path.relative_to(mod_dir).as_posix()}")
    return out_zip


def default_mods_dir() -> Path:
    found = sorted(Path("/").glob(WSL_MODS_GLOB.lstrip("/")))
    if not found:
        fail(f"no Factorio mods directory matches {WSL_MODS_GLOB}; pass one explicitly")
    return found[0]


def install_mod(mod_dir, mods_dir=None) -> Path:
    """Copy an exported mod into `mods_dir` (default: the Windows Factorio install seen from WSL) and enable it."""
    mod_dir = Path(mod_dir)
    mods_dir = Path(mods_dir) if mods_dir else default_mods_dir()
    name = json.loads((mod_dir / "info.json").read_text(encoding="utf-8"))["name"]
    target = mods_dir / name
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(mod_dir, target)
    listing_path = mods_dir / "mod-list.json"
    listing = json.loads(listing_path.read_text(encoding="utf-8")) if listing_path.is_file() else {"mods": [{"name": "base", "enabled": True}]}
    entries = listing.setdefault("mods", [])
    entry = next((e for e in entries if e.get("name") == name), None)
    if entry is None:
        entries.append({"name": name, "enabled": True})
    else:
        entry["enabled"] = True
    common.write_atomic(listing_path, json.dumps(listing, indent=2) + "\n")
    return target


@dataclass
class RunResult:
    completed: bool
    reason: str | None  # "done" | "goal" | "stall", or None if the run had not finished
    final_tick: int | None
    steps_executed: int
    warnings: list[dict]
    errors: list[dict]
    final_position: dict | None
    final_inventory: dict[str, int]
    events: list[dict] = field(repr=False)

    def summary(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "events"}


def parse_trace(events: list[dict]) -> RunResult:
    complete = next((e for e in events if e["event"] == "complete"), None)
    of = lambda kind: [e for e in events if e["event"] == kind]
    inventory = (complete or {}).get("inventory")
    return RunResult(
        completed=complete is not None,
        reason=complete and complete["reason"],
        final_tick=complete["tick"] if complete else (events[-1]["tick"] if events else None),
        steps_executed=len(of("step")),
        warnings=of("warning"),
        errors=of("error"),
        final_position=complete and complete["position"],
        final_inventory=inventory if isinstance(inventory, dict) else {},  # table_to_json writes {} as []
        events=events,
    )


def run_plan_headless(plan: Plan, ticks: int, prototypes: Prototypes, work_dir=None, stall_ticks: int = 600) -> RunResult:
    """Run `plan` on a fresh map of its seed for `ticks` ticks in headless Factorio and parse the runner's trace."""
    with tempfile.TemporaryDirectory(prefix="tastorio-run-") as temporary:
        work = Path(work_dir) if work_dir else Path(temporary)
        mod = export_mod(plan, work / "mod-src", prototypes, stall_ticks=stall_ticks, runner="tastorio")
        save = headless.create_save(work, "plan", seed=plan.seed, map_gen_settings=plan.map_gen_settings)
        result = headless.run_benchmark(work, save, ticks, mods=[mod])
        trace = result.script_output_dir / "trace.jsonl"
        if result.returncode or not trace.is_file():
            detail = (result.stdout + result.stderr).strip().splitlines()[-15:]
            fail(f"headless run failed ({result.returncode}):\n" + "\n".join(detail))
        events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
    return parse_trace(events)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tastorio.exporter", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="write one or more plans as a runner mod (multi-seed when >1 plan)")
    export.add_argument("plans", type=Path, nargs="+")
    export.add_argument("--out", type=Path, required=True, help="directory to write the mod folder into")
    export.add_argument("--name", default="tastorio-run", help="mod name")
    export.add_argument("--runner", choices=sorted(RUNNERS), default="ftg",
                        help="ftg: the FTG runtime, for playing in the GUI and sharing; tastorio: the headless-capable runner")
    export.add_argument("--zip", action="store_true", help="also pack the mod as <name>_<version>.zip beside it")
    export.add_argument("--install", nargs="?", const="", metavar="MODS_DIR",
                        help="also install and enable the mod (default: the Windows Factorio mods directory)")
    run = commands.add_parser("run", help="run the plan in headless Factorio and print a summary")
    run.add_argument("plan", type=Path)
    run.add_argument("--ticks", type=int, required=True)
    run.add_argument("--stall-ticks", type=int, default=600)
    args = parser.parse_args(argv)

    def command():
        prototypes = Prototypes.load()
        if args.command == "export":
            loaded = [Plan.load(p) for p in args.plans]
            if len(loaded) == 1:
                mod = export_mod(loaded[0], args.out, prototypes, args.name, runner=args.runner)
            else:
                mod = export_multi_seed_mod(loaded, args.out, prototypes, args.name, runner=args.runner)
            print(mod)
            if args.zip:
                print(zip_mod(mod))
            if args.install is not None:
                print(install_mod(mod, args.install or None))
        else:
            plan = Plan.load(args.plan)
            result = run_plan_headless(plan, args.ticks, prototypes, stall_ticks=args.stall_ticks)
            print(json.dumps(result.summary(), indent=1))

    return common.run(command)


if __name__ == "__main__":
    raise SystemExit(main())
