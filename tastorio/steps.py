"""Native TAS plan IR: a flat list of steps, serialised as JSON.

Each `Step` has a `kind` plus the subset of optional fields that kind uses (see `FIELDS`). Steps that act on
an entity address it by position (`x`, `y`), as Factorio and FTG do. Match on kind with
`match step: case Step(kind="build", item=item, x=x, y=y): ...`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

DIRECTIONS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")
INVENTORY_ROLES = ("fuel", "input", "output", "chest", "modules", "ammo", "wreck", "burnt_result")
PRIORITIES = ("left", "none", "right")
ACCELERATIONS = ("nothing", "accelerating", "braking", "reversing")
STEERING = ("left", "straight", "right")
MODIFIERS = ("walk_towards", "no_order", "wait_for", "cancel", "all", "split")

# kind -> fields the kind uses (besides modifiers and comment). `amount` is a count; None means "all"/default.
FIELDS = {
    "walk": ("x", "y"),
    "mine": ("x", "y", "amount", "ticks"),  # amount: mining operations (default 1); ticks: mine for this long instead
    "craft": ("recipe", "amount"),
    "cancel_craft": ("recipe", "amount"),
    "build": ("x", "y", "item", "direction"),
    "put": ("x", "y", "item", "amount", "inventory"),
    "take": ("x", "y", "item", "amount", "inventory"),
    "rotate": ("x", "y", "reverse"),
    "recipe": ("x", "y", "recipe"),
    "tech": ("tech",),
    "limit": ("x", "y", "amount", "inventory"),  # amount: number of open chest slots
    "priority": ("x", "y", "input_priority", "output_priority"),
    "filter": ("x", "y", "item", "slot"),
    "drop": ("x", "y", "item"),
    "pick": ("ticks",),
    "wait": ("ticks",),
    "launch": ("x", "y"),
    "enter": (),
    "drive": ("ticks", "acceleration", "steering"),
    "equip": ("item", "amount", "inventory"),
    "shoot": ("x", "y", "ticks"),
    "throw": ("x", "y", "item"),
    "send": ("x", "y", "amount"),
    "never_idle": (),
    "keep_walking": (),
    "keep_on_path": (),
    "keep_crafting": (),
    "pause": (),
    "save": ("name",),
    "speed": ("speed",),  # game speed multiplier
}
KINDS = tuple(FIELDS)


@dataclass
class Step:
    kind: str
    x: float | None = None
    y: float | None = None
    item: str | None = None
    recipe: str | None = None
    tech: str | None = None
    amount: int | None = None
    direction: str | None = None
    inventory: str | None = None
    reverse: bool = False
    input_priority: str | None = None
    output_priority: str | None = None
    slot: int | None = None
    ticks: int | None = None
    acceleration: str | None = None
    steering: str | None = None
    name: str | None = None
    speed: float | None = None
    walk_towards: bool = False
    no_order: bool = False
    wait_for: bool = False
    cancel: bool = False
    all: bool = False
    split: bool = False
    comment: str | None = None

    def __post_init__(self):
        if self.kind not in FIELDS:
            raise ValueError(f"unknown step kind {self.kind!r}")
        for name, allowed in (("direction", DIRECTIONS), ("inventory", INVENTORY_ROLES),
                              ("input_priority", PRIORITIES), ("output_priority", PRIORITIES),
                              ("acceleration", ACCELERATIONS), ("steering", STEERING)):
            value = getattr(self, name)
            if value is not None and value not in allowed:
                raise ValueError(f"{self.kind} step: {name} must be one of {allowed}, not {value!r}")

    @property
    def position(self) -> tuple[float, float] | None:
        return None if self.x is None or self.y is None else (self.x, self.y)

    def to_dict(self) -> dict:
        defaults = {f.name: f.default for f in fields(self)}
        return {k: v for k, v in asdict(self).items() if k == "kind" or v != defaults[k]}

    @classmethod
    def from_dict(cls, data: dict) -> Step:
        return cls(**data)


@dataclass
class Plan:
    goal: str
    seed: int | None
    steps: list[Step] = field(default_factory=list)
    map_gen_settings: dict | None = None

    def to_dict(self) -> dict:
        return {"goal": self.goal, "seed": self.seed, "map_gen_settings": self.map_gen_settings,
                "steps": [step.to_dict() for step in self.steps]}

    @classmethod
    def from_dict(cls, data: dict) -> Plan:
        return cls(goal=data["goal"], seed=data.get("seed"), map_gen_settings=data.get("map_gen_settings"),
                   steps=[Step.from_dict(step) for step in data.get("steps", [])])

    def to_json(self) -> str:
        data = self.to_dict()
        steps = ",\n".join("  " + json.dumps(step) for step in data.pop("steps"))
        header = json.dumps(data, indent=1)[:-2]
        return f'{header},\n "steps": [\n{steps}\n ]\n}}\n'

    @classmethod
    def from_json(cls, text: str) -> Plan:
        return cls.from_dict(json.loads(text))

    def save(self, path):
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path) -> Plan:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
