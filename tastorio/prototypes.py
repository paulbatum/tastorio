"""Typed view of the Factorio prototype dump (`data-raw-dump.json`) for the locked base profile."""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path

Box = tuple[tuple[float, float], tuple[float, float]]

# Every prototype type whose entries carry `stack_size` in the base dump.
ITEM_TYPES = (
    "item", "ammo", "armor", "blueprint", "blueprint-book", "capsule", "copy-paste-tool", "deconstruction-item",
    "gun", "item-with-entity-data", "module", "rail-planner", "repair-tool", "selection-tool", "spidertron-remote",
    "upgrade-item",
)
# Prototype types that have boxes but are not entities.
NOT_ENTITY_TYPES = {"tile", "optimized-decorative"}
EMPTY_BOX: Box = ((0.0, 0.0), (0.0, 0.0))
ENERGY_UNITS = {"": 1, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15}

CRAFTERS = {"assembling-machine", "furnace", "rocket-silo"}
CHESTS = {"container", "logistic-container", "linked-container", "infinity-container", "temporary-container"}
# role -> entity type -> defines.inventory name; "fuel" and "burnt_result" apply to any burner entity.
INVENTORY_ROLES = {
    "input": {**dict.fromkeys(CRAFTERS, "crafter_input"), "lab": "lab_input", **dict.fromkeys(CHESTS, "chest"),
              "car": "car_trunk", "spider-vehicle": "spider_trunk", "cargo-wagon": "cargo_wagon",
              "ammo-turret": "turret_ammo", "artillery-turret": "artillery_turret_ammo"},
    "output": {**dict.fromkeys(CRAFTERS, "crafter_output"), **dict.fromkeys(CHESTS, "chest"),
               "car": "car_trunk", "spider-vehicle": "spider_trunk", "cargo-wagon": "cargo_wagon"},
    "chest": {**dict.fromkeys(CHESTS, "chest"), "car": "car_trunk", "spider-vehicle": "spider_trunk",
              "cargo-wagon": "cargo_wagon"},
    "wreck": dict.fromkeys(CHESTS, "chest"),
    "modules": {**dict.fromkeys(CRAFTERS, "crafter_modules"), "lab": "lab_modules",
                "mining-drill": "mining_drill_modules", "beacon": "beacon_modules"},
    "ammo": {"ammo-turret": "turret_ammo", "car": "car_ammo", "spider-vehicle": "spider_ammo",
             "artillery-turret": "artillery_turret_ammo", "artillery-wagon": "artillery_wagon_ammo"},
}


@dataclass(frozen=True)
class Recipe:
    name: str
    categories: tuple[str, ...]
    energy: float
    ingredients: list[tuple[str, float]]
    products: list[tuple[str, float]]
    enabled: bool


@dataclass(frozen=True)
class Item:
    name: str
    type: str
    stack_size: int
    place_result: str | None
    fuel_value_mj: float
    fuel_categories: tuple[str, ...]


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    collision_box: Box
    selection_box: Box
    crafting_speed: float | None
    mining_speed: float | None
    inventory_size: int | None
    fuel_categories: tuple[str, ...]
    minable_time: float | None
    minable_results: list[tuple[str, float]]


@dataclass(frozen=True)
class Technology:
    name: str
    prerequisites: tuple[str, ...]
    count: int | None  # None for formula-priced (infinite) or trigger technologies
    time: float | None
    ingredients: list[tuple[str, int]]
    unlocks_recipes: tuple[str, ...]
    research_trigger: dict | None


@dataclass(frozen=True)
class Character:
    reach_distance: float
    reach_resource_distance: float
    build_distance: float
    drop_item_distance: float
    item_pickup_distance: float
    running_speed: float
    mining_speed: float
    crafting_categories: tuple[str, ...]
    inventory_size: int


def default_dump_path() -> Path:
    from tools import common, resources
    return resources.dump_dir(common.load_lock(), "base") / "write-data/script-output/data-raw-dump.json"


def energy_mj(text: str | None) -> float:
    if not text:
        return 0.0
    match = re.fullmatch(r"([\d.]+)\s*([kMGTP]?)J", text)
    if not match:
        raise ValueError(f"unrecognised energy value {text!r}")
    return float(match.group(1)) * ENERGY_UNITS[match.group(2)] / 1e6


def _box(raw) -> Box:
    if not raw:
        return EMPTY_BOX
    (left, top), (right, bottom) = raw[0][:2], raw[1][:2]
    return ((float(left), float(top)), (float(right), float(bottom)))


def _expected_amount(product: dict) -> float:
    amount = product["amount"] if "amount" in product else (product["amount_min"] + product["amount_max"]) / 2
    amount *= product.get("independent_probability", product.get("probability", 1))
    if shared := product.get("shared_probability"):
        amount *= shared["max"] - shared["min"]
    return amount + product.get("extra_count_fraction", 0)


def _amounts(entries) -> list[tuple[str, float]]:
    return [(entry["name"], _expected_amount(entry)) for entry in entries or []]


def _minable_results(minable: dict | None) -> list[tuple[str, float]]:
    if not minable:
        return []
    if "results" in minable:
        return _amounts(minable["results"])
    return [(minable["result"], minable.get("count", 1))] if "result" in minable else []


def _fuel_categories(prototype: dict) -> tuple[str, ...]:
    source = prototype.get("energy_source") or prototype.get("burner")
    if not source or source.get("type") != "burner":
        return ()
    return tuple(source.get("fuel_categories", ["chemical"]))


class Prototypes:
    def __init__(self, raw: dict):
        self.raw = raw
        self.recipes = {name: Recipe(
            name=name,
            categories=tuple(p.get("categories", ["crafting"])),
            energy=p.get("energy_required", 0.5),
            ingredients=_amounts(p.get("ingredients")),
            products=_amounts(p.get("results")),
            enabled=p.get("enabled", True),
        ) for name, p in raw["recipe"].items()}
        self.items = {name: Item(
            name=name,
            type=kind,
            stack_size=p["stack_size"],
            place_result=p.get("place_result"),
            fuel_value_mj=energy_mj(p.get("fuel_value")),
            fuel_categories=tuple(p.get("fuel_categories", [])),
        ) for kind in ITEM_TYPES for name, p in raw.get(kind, {}).items()}
        self.entities = {}
        for kind, group in raw.items():
            if kind in NOT_ENTITY_TYPES or not isinstance(group, dict):
                continue
            for name, p in group.items():
                if not isinstance(p, dict) or not ({"collision_box", "selection_box", "minable"} & p.keys()):
                    continue
                minable = p.get("minable")
                self.entities[name] = Entity(
                    name=name,
                    type=kind,
                    collision_box=_box(p.get("collision_box")),
                    selection_box=_box(p.get("selection_box")),
                    crafting_speed=p.get("crafting_speed"),
                    mining_speed=p.get("mining_speed"),
                    inventory_size=p.get("inventory_size"),
                    fuel_categories=_fuel_categories(p),
                    minable_time=minable.get("mining_time") if minable else None,
                    minable_results=_minable_results(minable),
                )
        self.technologies = {}
        for name, p in raw["technology"].items():
            unit = p.get("unit", {})
            self.technologies[name] = Technology(
                name=name,
                prerequisites=tuple(p.get("prerequisites", [])),
                count=unit.get("count"),
                time=unit.get("time"),
                ingredients=[(i["name"], i["amount"]) if isinstance(i, dict) else (i[0], i[1])
                             for i in unit.get("ingredients", [])],
                unlocks_recipes=tuple(e["recipe"] for e in p.get("effects", []) if e["type"] == "unlock-recipe"),
                research_trigger=p.get("research_trigger"),
            )
        c = raw["character"]["character"]
        self.character = Character(
            reach_distance=c["reach_distance"],
            reach_resource_distance=c["reach_resource_distance"],
            build_distance=c["build_distance"],
            drop_item_distance=c["drop_item_distance"],
            item_pickup_distance=c["item_pickup_distance"],
            running_speed=c["running_speed"],
            mining_speed=c["mining_speed"],
            crafting_categories=tuple(c["crafting_categories"]),
            inventory_size=c["inventory_size"],
        )

    @classmethod
    def load(cls, path=None) -> Prototypes:
        return _load(str(Path(path).resolve()) if path else str(default_dump_path()))

    def placed_entity(self, item_name: str) -> Entity | None:
        item = self.items.get(item_name)
        return self.entities.get(item.place_result) if item and item.place_result else None

    def handcraftable(self, recipe_name: str) -> bool:
        recipe = self.recipes.get(recipe_name)
        return bool(recipe) and bool(set(recipe.categories) & set(self.character.crafting_categories))

    def inventory_slot_for(self, entity_name: str, role: str) -> str | None:
        """The `defines.inventory.*` for a logical role ("fuel", "input", "output", "chest", "modules", "ammo",
        "wreck", "burnt_result") on an entity, or None if the entity has no such inventory."""
        entity = self.entities[entity_name]
        if role in ("fuel", "burnt_result"):
            name = role if entity.fuel_categories else None
        elif role in INVENTORY_ROLES:
            name = INVENTORY_ROLES[role].get(entity.type)
        else:
            raise ValueError(f"unknown inventory role {role!r}")
        return f"defines.inventory.{name}" if name else None


@functools.cache
def _load(path: str) -> Prototypes:
    return Prototypes(json.loads(Path(path).read_text(encoding="utf-8")))
