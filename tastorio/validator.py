"""Fast offline pre-flight checks for a plan: names, reach, placement, recipe unlocks, and inventory."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from tastorio.prototypes import Box, Entity, Prototypes
from tastorio.steps import FIELDS, Plan, Step

# Freeplay `created_items` minus the crash-site ship and debris items the scenario moves into the wrecks
# (base/script/freeplay/freeplay.lua).
FREEPLAY_INVENTORY = {"wood": 1, "pistol": 1, "firearm-magazine": 2, "burner-mining-drill": 1, "stone-furnace": 1}
# The seed map has no cliff orientation, so cliffs block the 2x2 core every orientation covers.
CLIFF_BOX: Box = ((-1.0, -1.0), (1.0, 1.0))
QUARTER_TURNS = {"north": 0, "east": 1, "south": 2, "west": 3}
NAME_FIELDS = {"item": "items", "recipe": "recipes", "tech": "technologies"}
# kinds that act on an entity at (x, y), checked against reach_distance
ENTITY_KINDS = {"put", "take", "rotate", "recipe", "limit", "filter", "priority", "launch", "mine"}
CRAFT_DEPTH = 8


@dataclass(frozen=True)
class Diagnostic:
    step_index: int
    severity: str  # "error" | "warning"
    code: str
    message: str


@dataclass
class Placed:
    name: str
    position: tuple[float, float]
    collision: Box
    selection: Box
    entity: Entity


def rotate(box: Box, direction: str | None) -> Box:
    (left, top), (right, bottom) = box
    corners = [(left, top), (right, bottom)]
    for _ in range(QUARTER_TURNS.get(direction or "north", 0)):
        corners = [(-y, x) for x, y in corners]  # clockwise, with y pointing south
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return (min(xs), min(ys)), (max(xs), max(ys))


def at(box: Box, position: tuple[float, float]) -> Box:
    (left, top), (right, bottom) = box
    x, y = position
    return (left + x, top + y), (right + x, bottom + y)


def overlaps(a: Box, b: Box) -> bool:
    return a[0][0] < b[1][0] and b[0][0] < a[1][0] and a[0][1] < b[1][1] and b[0][1] < a[1][1]


def contains(box: Box, point: tuple[float, float]) -> bool:
    return box[0][0] <= point[0] <= box[1][0] and box[0][1] <= point[1] <= box[1][1]


def distance(point: tuple[float, float], box: Box) -> float:
    (left, top), (right, bottom) = box
    return math.hypot(max(left - point[0], 0, point[0] - right), max(top - point[1], 0, point[1] - bottom))


def segment_distance(start: tuple[float, float], end: tuple[float, float], box: Box) -> float:
    samples = max(1, math.ceil(math.dist(start, end) / 0.25))
    return min(distance((start[0] + (end[0] - start[0]) * i / samples, start[1] + (end[1] - start[1]) * i / samples), box)
               for i in range(samples + 1))


class _Run:
    def __init__(self, plan: Plan, prototypes: Prototypes, seed_map: dict | None, start_inventory: dict):
        self.plan, self.p, self.c = plan, prototypes, prototypes.character
        self.diagnostics: list[Diagnostic] = []
        spawn = (seed_map or {}).get("spawn", {"x": 0, "y": 0})
        self.position = (float(spawn["x"]), float(spawn["y"]))
        self.walk: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.placed: list[Placed] = []
        self.obstacles: list[Placed] = []
        self.water: set[tuple[int, int]] = set()
        self.resources: dict[tuple[int, int], str] = {}
        self.enabled = {name for name, recipe in prototypes.recipes.items() if recipe.enabled}
        self.researched: set[str] = set()
        self.triggers = [t for t in prototypes.technologies.values() if t.research_trigger]
        self.trigger_unlocks = {r: t.name for t in self.triggers for r in t.unlocks_recipes}
        self.produced = Counter()  # crafted or taken items, for craft-item triggers
        self.mined: set[str] = set()  # resources mined by hand or covered by a built drill, for mine-entity triggers
        self.inventory = Counter(start_inventory)
        self.seen = set(start_inventory)  # items with some source so far
        self.unbounded: set[str] = set()  # items gained in unknown quantity
        self.uncertain = False  # an earlier step yielded unknown items
        if seed_map:
            for row in seed_map.get("trees", []) + seed_map.get("rocks", []):
                if entity := prototypes.entities.get(row["name"]):
                    self.obstacles.append(self._place(entity, (row["x"], row["y"]), None))
            for row in seed_map.get("cliffs", []):
                position = (row["x"], row["y"])
                self.obstacles.append(Placed(row["name"], position, at(CLIFF_BOX, position), at(CLIFF_BOX, position),
                                             prototypes.entities[row["name"]]))
            for row in seed_map.get("crash_site", []):
                if entity := prototypes.entities.get(row["name"]):
                    self.placed.append(self._place(entity, (row["x"], row["y"]), None))
            self.water = {(math.floor(t["x"]), math.floor(t["y"])) for t in seed_map.get("water_tiles", [])}
            self.resources = {(math.floor(r["x"]), math.floor(r["y"])): r["name"] for r in seed_map.get("resources", [])}

    def report(self, i: int, severity: str, code: str, message: str):
        self.diagnostics.append(Diagnostic(i, severity, code, message))

    @staticmethod
    def _place(entity: Entity, position, direction) -> Placed:
        return Placed(entity.name, position, at(rotate(entity.collision_box, direction), position),
                      at(rotate(entity.selection_box, direction), position), entity)

    def target(self, position) -> tuple[list[Placed], Placed] | None:
        for group in (self.placed, self.obstacles):
            for placed in group:
                if contains(placed.selection, position):
                    return group, placed
        return None

    def reach(self, i: int, step: Step, box: Box, limit: float, what: str, severity: str = "error"):
        if step.walk_towards or distance(self.position, box) <= limit:
            return
        if self.walk and segment_distance(*self.walk, box) <= limit:
            return
        self.report(i, severity, "out-of-reach",
                    f"{step.kind} {what} is {distance(self.position, box):.2f} tiles from the character at "
                    f"({self.position[0]:g}, {self.position[1]:g}); reach is {limit:g}")

    def gain(self, item: str, count: float | None):
        self.seen.add(item)
        if count is None:
            self.unbounded.add(item)
        else:
            self.inventory[item] += count

    def use(self, i: int, item: str, count: float, craft_missing: bool = False, depth: int = 0):
        have = self.inventory[item]
        self.inventory[item] = max(0, have - count)
        if item in self.unbounded or have >= count:
            return
        short = count - have
        recipe = self.p.recipes.get(item)
        made = dict(recipe.products).get(item) if recipe else None
        if craft_missing and made and depth < CRAFT_DEPTH and item in self.enabled and self.p.handcraftable(item):
            times = math.ceil(short / made)
            for ingredient, amount in recipe.ingredients:
                self.use(i, ingredient, amount * times, True, depth + 1)
            self.inventory[item] += made * times - short
            self.produced[item] += made * times
            return
        if item in self.seen or self.uncertain:
            self.report(i, "warning", "short-item", f"needs {count:g} {item} but only about {have:g} are in inventory")
        else:
            self.report(i, "error", "missing-item", f"needs {item}, which no earlier step provides")

    def check_names(self, i: int, step: Step) -> bool:
        ok = True
        for field, table in NAME_FIELDS.items():
            name = getattr(step, field)
            if name is not None and name not in getattr(self.p, table):
                self.report(i, "error", f"unknown-{field}", f"unknown {field} {name!r}")
                ok = False
        missing = [f for f in FIELDS[step.kind] if f in ("x", "y", "recipe", "tech") and getattr(step, f) is None]
        missing += ["item"] if step.kind in ("build", "put", "take", "drop", "throw", "equip") and step.item is None else []
        if missing:
            self.report(i, "error", "missing-field", f"{step.kind} step needs {', '.join(missing)}")
        return ok and not missing

    def run(self) -> list[Diagnostic]:
        for i, step in enumerate(self.plan.steps):
            if self.check_names(i, step):
                getattr(self, "step_" + step.kind, lambda i, step: None)(i, step)
                self.fire_triggers()
        return self.diagnostics

    def research(self, name: str):
        self.researched.add(name)
        self.enabled.update(self.p.technologies[name].unlocks_recipes)

    def fire_triggers(self):
        """Approximate trigger research: crafted/taken items count as produced, drills on a resource as mining it."""
        fired = True
        while fired:
            fired = False
            for tech in self.triggers:
                if tech.name in self.researched or not all(p in self.researched for p in tech.prerequisites):
                    continue
                trigger = tech.research_trigger
                match trigger["type"]:
                    case "craft-item":
                        met = self.produced[trigger["item"]] >= trigger.get("count", 1)
                    case "mine-entity":
                        met = bool(self.mined & set(trigger["entities"]))
                    case _:
                        met = False
                if met:
                    self.research(tech.name)
                    fired = True

    def check_unlocked(self, i: int, recipe: str):
        if recipe in self.enabled:
            return
        if tech := self.trigger_unlocks.get(recipe):
            self.report(i, "warning", "locked-recipe",
                        f"recipe {recipe} needs trigger technology {tech} ({self.p.technologies[tech].research_trigger}), "
                        "which earlier steps do not clearly satisfy")
        else:
            self.report(i, "error", "locked-recipe", f"recipe {recipe} is not unlocked yet")

    def step_walk(self, i: int, step: Step):
        self.walk = (self.position, step.position)
        self.position = step.position

    def step_build(self, i: int, step: Step):
        entity = self.p.placed_entity(step.item)
        if entity is None:
            if not self.p.raw[self.p.items[step.item].type][step.item].get("place_as_tile"):
                self.report(i, "error", "not-placeable", f"{step.item} does not place an entity")
            self.use(i, step.item, 1)
            return
        new = self._place(entity, step.position, step.direction)
        self.reach(i, step, new.collision, self.c.build_distance, entity.name)
        for other in self.placed:
            if overlaps(new.collision, other.collision):
                self.report(i, "error", "overlap", f"{entity.name} overlaps {other.name} at {other.position}")
        for other in self.obstacles:
            if overlaps(new.collision, other.collision):
                self.report(i, "error", "obstructed", f"{entity.name} is blocked by unmined {other.name} at {other.position}")
        if entity.type != "offshore-pump":
            (left, top), (right, bottom) = new.collision
            wet = [(x, y) for x in range(math.floor(left), math.ceil(right)) for y in range(math.floor(top), math.ceil(bottom))
                   if (x, y) in self.water and overlaps(new.collision, ((x, y), (x + 1, y + 1)))]
            if wet:
                self.report(i, "error", "water", f"{entity.name} overlaps water tile {wet[0]}")
        self.use(i, step.item, 1)
        self.placed.append(new)
        if entity.type == "mining-drill":
            self.mined.update(name for (x, y), name in self.resources.items() if overlaps(new.collision, ((x, y), (x + 1, y + 1))))

    def step_mine(self, i: int, step: Step):
        found = self.target(step.position)
        if found:
            group, placed = found
            if group is self.obstacles:
                self.reach(i, step, placed.collision, self.c.reach_resource_distance, placed.name)
            else:
                self.reach(i, step, placed.selection, self.c.reach_distance, placed.name)
            group.remove(placed)
            for item, amount in placed.entity.minable_results:
                self.gain(item, amount)
            return
        tile = (math.floor(step.x), math.floor(step.y))
        if resource := self.resources.get(tile):
            res_box = at(self.p.entities[resource].collision_box, (tile[0] + 0.5, tile[1] + 0.5))
            self.reach(i, step, res_box, self.c.reach_resource_distance, resource)
            self.mined.add(resource)
            operations = None if step.ticks is not None and step.amount is None else step.amount or 1
            for item, amount in self.p.entities[resource].minable_results:
                self.gain(item, None if operations is None else amount * operations)
            return
        self.reach(i, step, (step.position, step.position), self.c.reach_distance, "target", "warning")
        self.uncertain = True

    def act_on_entity(self, i: int, step: Step) -> Placed | None:
        found = self.target(step.position)
        if found is None:
            self.reach(i, step, (step.position, step.position), self.c.reach_distance, "untracked target", "warning")
            return None
        placed = found[1]
        self.reach(i, step, placed.selection, self.c.reach_distance, placed.name)
        if step.inventory and self.p.inventory_slot_for(placed.name, step.inventory) is None:
            self.report(i, "error", "no-inventory", f"{placed.name} has no {step.inventory} inventory")
        return placed

    def step_put(self, i: int, step: Step):
        self.act_on_entity(i, step)
        self.use(i, step.item, step.amount or 1)
        if step.amount is None:
            self.inventory[step.item] = 0

    def step_take(self, i: int, step: Step):
        self.act_on_entity(i, step)
        count = None if step.amount is None or step.all else step.amount
        self.gain(step.item, count)
        self.produced[step.item] += math.inf if count is None else count

    def step_recipe(self, i: int, step: Step):
        self.act_on_entity(i, step)
        self.check_unlocked(i, step.recipe)

    step_rotate = step_limit = step_filter = step_priority = step_launch = act_on_entity

    def step_drop(self, i: int, step: Step):
        self.reach(i, step, (step.position, step.position), self.c.drop_item_distance, "position")
        self.use(i, step.item, 1)

    def step_throw(self, i: int, step: Step):
        self.use(i, step.item, 1)

    def step_equip(self, i: int, step: Step):
        self.use(i, step.item, step.amount or 1)

    def step_craft(self, i: int, step: Step):
        recipe = self.p.recipes[step.recipe]
        self.check_unlocked(i, step.recipe)
        if not self.p.handcraftable(step.recipe):
            self.report(i, "error", "not-handcraftable", f"recipe {step.recipe} ({', '.join(recipe.categories)}) cannot be crafted by hand")
            return
        if step.amount is None:
            for item, _ in recipe.products:
                self.gain(item, None)
                self.produced[item] = math.inf
            return
        for item, amount in recipe.ingredients:
            self.use(i, item, amount * step.amount, craft_missing=True)
        for item, amount in recipe.products:
            self.gain(item, amount * step.amount)
            self.produced[item] += amount * step.amount

    def step_tech(self, i: int, step: Step):
        tech = self.p.technologies[step.tech]
        if tech.research_trigger:
            self.report(i, "warning", "trigger-tech", f"{step.tech} completes by its trigger "
                        f"({tech.research_trigger}), not by research")
            return
        missing = [name for name in tech.prerequisites if name not in self.researched]
        if missing:
            self.report(i, "warning", "tech-prerequisite", f"{step.tech} needs {', '.join(missing)} researched first")
        self.research(step.tech)


def validate_plan(plan: Plan, prototypes: Prototypes, seed_map: dict | None = None,
                  start_inventory: dict | None = None) -> list[Diagnostic]:
    """Check `plan` without running the game. `start_inventory` defaults to the freeplay crash-site start."""
    return _Run(plan, prototypes, seed_map, FREEPLAY_INVENTORY if start_inventory is None else start_inventory).run()
