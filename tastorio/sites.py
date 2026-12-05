"""Seed-agnostic build sites extracted from a seed map: fuel sources and clear drill/furnace slots on each ore.

Obstacles (water, trees, rocks, cliffs, and the freeplay crash site) are rasterised into sets of blocked tiles,
so every placement check is a handful of set lookups. Drill positions are tile corners: a 2x2 entity at
`(dx, dy)` covers tiles `dx-1..dx` by `dy-1..dy`.
"""
from __future__ import annotations

import functools
import heapq
import math
from dataclasses import dataclass, field

from tastorio.prototypes import Box, Prototypes
from tastorio.validator import CLIFF_BOX, at

Point = tuple[float, float]
Tile = tuple[int, int]

# Freeplay and the runner create the crash site at (-5, -6); its debris flies out along entry_angle = 0.70
# (Factorio orientation -> (0.70 - 0.25) * 2*pi radians, WSW) 8 to 50 tiles from the ship (core/lualib/crash-site.lua).
CRASH_SITE = (-5.0, -6.0)
CRASH_SITE_RADIUS = 10.0
DEBRIS_ANGLE, DEBRIS_RANGE = (0.70 - 0.25) * 2 * math.pi, (8.0, 50.0)
SLOTS_PER_RESOURCE = 16
CHARACTER_HALF = 0.25  # half-width of the box a standing or walking character needs clear
# direction -> offset from drill to the furnace that receives its output
FURNACE_OFFSETS = {"south": (0, 2), "east": (2, 0), "north": (0, -2), "west": (-2, 0)}


@dataclass(frozen=True)
class DrillFurnaceSlot:
    drill: Point
    furnace: Point
    direction: str
    stand: Point
    distance: float


@dataclass(frozen=True)
class DrillSlot:
    drill: Point
    stand: Point
    distance: float


@dataclass(frozen=True)
class Wreck:
    name: str
    position: Point
    items: dict[str, int]


@dataclass
class Sites:
    seed: int | None
    spawn: Point
    map_exchange_string: str | None
    huge_rocks: list[Point]
    trees: list[Point]
    iron_slots: list[DrillFurnaceSlot]
    copper_slots: list[DrillFurnaceSlot]
    stone_slots: list[DrillFurnaceSlot]
    coal_slots: list[DrillSlot]
    nearest_water: Point | None  # centre of the water tile closest to spawn
    wrecks: list[Wreck] = field(default_factory=list)
    blocked: frozenset[Tile] = field(default=frozenset(), repr=False)  # no building here
    walk_blocked: frozenset[Tile] = field(default=frozenset(), repr=False)  # the character cannot stand here

    def clear(self, point: Point) -> bool:
        """Whether a character fits at `point`."""
        return not any((math.floor(point[0] + dx), math.floor(point[1] + dy)) in self.walk_blocked
                       for dx in (-CHARACTER_HALF, CHARACTER_HALF) for dy in (-CHARACTER_HALF, CHARACTER_HALF))

    def walkable(self, start: Point, end: Point) -> bool:
        """Whether the runner's walk from `start` to `end` (see `walk_path`) stays clear."""
        path = walk_path(start, end)
        for a, b in zip(path, path[1:]):
            samples = max(1, math.ceil(math.dist(a, b) / 0.25))
            if not all(self.clear((a[0] + (b[0] - a[0]) * i / samples, a[1] + (b[1] - a[1]) * i / samples))
                       for i in range(samples + 1)):
                return False
        return True

    def route(self, start: Point, end: Point) -> list[Point]:
        """Walk targets from `start` to `end`: direct if clear, else 1-waypoint detour, else smoothed A*."""
        if self.walkable(start, end):
            return [end]
        xs = range(math.floor(min(start[0], end[0])) - 24, math.ceil(max(start[0], end[0])) + 25, 2)
        ys = range(math.floor(min(start[1], end[1])) - 24, math.ceil(max(start[1], end[1])) + 25, 2)
        detours = sorted(((x + 0.5, y + 0.5) for x in xs for y in ys),
                         key=lambda w: math.dist(start, w) + math.dist(w, end))
        for waypoint in detours:
            if self.clear(waypoint) and self.walkable(start, waypoint) and self.walkable(waypoint, end):
                return [waypoint, end]
        try:
            return self._astar_route(start, end, step=2)
        except ValueError:
            return self._astar_route(start, end, step=1)

    def _astar_route(self, start: Point, end: Point, step: int = 2) -> list[Point]:
        """Multi-waypoint A* on a coarse grid, smoothed with `walkable` line-of-sight."""
        snap = lambda p: (round(p[0] / step) * step + 0.5, round(p[1] / step) * step + 0.5)
        s0, g0 = snap(start), snap(end)
        # Find nearest clear snapped nodes if start/end snap onto a blocked tile.
        def nearest_clear(pt: Point, origin: Point) -> Point:
            if self.clear(pt) and self.walkable(origin, pt):
                return pt
            for r in range(1, 6):
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        cand = (pt[0] + dx * step, pt[1] + dy * step)
                        if self.clear(cand) and self.walkable(origin, cand):
                            return cand
            return pt

        s_node = nearest_clear(s0, start)
        g_node = nearest_clear(g0, end)
        min_x = min(start[0], end[0]) - 48
        max_x = max(start[0], end[0]) + 48
        min_y = min(start[1], end[1]) - 48
        max_y = max(start[1], end[1]) + 48

        pq: list[tuple[float, float, Point]] = [(math.dist(s_node, g_node), 0.0, s_node)]
        came: dict[Point, Point | None] = {s_node: None}
        g_cost: dict[Point, float] = {s_node: 0.0}
        nbrs = [(dx * step, dy * step) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]

        while pq:
            _, cost, cur = heapq.heappop(pq)
            if cur == g_node or self.walkable(cur, end):
                # Reconstruct and greedily smooth waypoints.
                raw = [end]
                node: Point | None = cur
                while node is not None:
                    raw.append(node)
                    node = came[node]
                raw.append(start)
                raw.reverse()
                smoothed: list[Point] = []
                i = 0
                while i < len(raw) - 1:
                    j = len(raw) - 1
                    while j > i + 1 and not self.walkable(raw[i], raw[j]):
                        j -= 1
                    smoothed.append(raw[j])
                    i = j
                return smoothed
            if cost > g_cost.get(cur, math.inf):
                continue
            for dx, dy in nbrs:
                nxt = (cur[0] + dx, cur[1] + dy)
                if not (min_x <= nxt[0] <= max_x and min_y <= nxt[1] <= max_y):
                    continue
                nc = cost + math.hypot(dx, dy)
                if nc < g_cost.get(nxt, math.inf) and self.clear(nxt) and self.walkable(cur, nxt):
                    g_cost[nxt] = nc
                    came[nxt] = cur
                    heapq.heappush(pq, (nc + math.dist(nxt, g_node), nc, nxt))
        raise ValueError(f"no clear walk from {start} to {end}")


def walk_path(start: Point, end: Point) -> list[Point]:
    """The runner's walk: diagonally until one axis lines up with `end`, then straight."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    m = min(abs(dx), abs(dy))
    return [start, (start[0] + math.copysign(m, dx), start[1] + math.copysign(m, dy)), end]


def in_crash_site(point: Point) -> bool:
    dx, dy = point[0] - CRASH_SITE[0], point[1] - CRASH_SITE[1]
    along = dx * math.cos(DEBRIS_ANGLE) + dy * math.sin(DEBRIS_ANGLE)
    across = abs(dy * math.cos(DEBRIS_ANGLE) - dx * math.sin(DEBRIS_ANGLE))
    return math.hypot(dx, dy) <= CRASH_SITE_RADIUS or (DEBRIS_RANGE[0] <= along <= DEBRIS_RANGE[1] and across <= 2 + 0.1 * along)


def box_tiles(box: Box) -> list[Tile]:
    (left, top), (right, bottom) = box
    return [(x, y) for x in range(math.floor(left), math.ceil(right)) for y in range(math.floor(top), math.ceil(bottom))]


def footprint(position: Point) -> list[Tile]:
    x, y = int(position[0]), int(position[1])
    return [(x - 1, y - 1), (x, y - 1), (x - 1, y), (x, y)]


def _terrain(seed_map: dict, prototypes: Prototypes) -> tuple[set[Tile], set[Tile]]:
    """Return `(build_blocked, walk_blocked)` from water, trees, rocks, and cliffs.

    Trees also block their `selection_box` for building so a tree canopy can never shadow a built machine
    and intercept `update_selected_entity` during `put`/`take`.
    """
    walk = {(math.floor(t["x"]), math.floor(t["y"])) for t in seed_map.get("water_tiles", [])}
    build = set(walk)
    for row in seed_map.get("trees", []):
        entity = prototypes.entities.get(row["name"])
        col = entity.collision_box if entity else ((-0.5, -0.5), (0.5, 0.5))
        sel = entity.selection_box if entity else col
        walk.update(box_tiles(at(col, (row["x"], row["y"]))))
        build.update(box_tiles(at(col, (row["x"], row["y"]))))
        build.update(box_tiles(at(sel, (row["x"], row["y"]))))
    for row in seed_map.get("rocks", []):
        entity = prototypes.entities.get(row["name"])
        tiles = box_tiles(at(entity.collision_box if entity else ((-0.5, -0.5), (0.5, 0.5)), (row["x"], row["y"])))
        walk.update(tiles)
        build.update(tiles)
    for row in seed_map.get("cliffs", []):
        tiles = box_tiles(at(CLIFF_BOX, (row["x"], row["y"])))
        walk.update(tiles)
        build.update(tiles)
    return build, walk


@functools.cache
def _crash_site_tiles(prototypes: Prototypes) -> tuple[set[Tile], set[Tile]]:
    """Tiles of the whole crash site (radius and debris corridor), and those a character cannot cross."""
    reach = DEBRIS_RANGE[1] + 2 + 0.1 * DEBRIS_RANGE[1]
    xs = range(math.floor(CRASH_SITE[0] - reach), math.ceil(CRASH_SITE[0] + reach) + 1)
    ys = range(math.floor(CRASH_SITE[1] - reach), math.ceil(CRASH_SITE[1] + reach) + 1)
    zone = {(x, y) for x in xs for y in ys if in_crash_site((x + 0.5, y + 0.5))}
    ship = set(box_tiles(at(prototypes.entities["crash-site-spaceship"].collision_box, CRASH_SITE)))
    return zone, ship | {t for t in zone if math.dist((t[0] + 0.5, t[1] + 0.5), CRASH_SITE) > CRASH_SITE_RADIUS}


def _stand(tiles: list[Tile], blocked: set[Tile], spawn: Point) -> Point | None:
    """The clear tile centre bordering `tiles` that is closest to spawn."""
    xs, ys = [x for x, _ in tiles], [y for _, y in tiles]
    ring = [(x, y) for x in range(min(xs) - 1, max(xs) + 2) for y in range(min(ys) - 1, max(ys) + 2)
            if (x, y) not in blocked and (x, y) not in tiles]
    best = min(ring, key=lambda t: math.dist((t[0] + 0.5, t[1] + 0.5), spawn), default=None)
    return None if best is None else (best[0] + 0.5, best[1] + 0.5)


def _drills_nearest_first(tiles: list[Tile], spawn: Point):
    """Drill positions covering any of `tiles`, roughly nearest to spawn first (ore tiles come off a heap lazily)."""
    heap = [((x + 0.5 - spawn[0]) ** 2 + (y + 0.5 - spawn[1]) ** 2, x, y) for x, y in tiles]
    heapq.heapify(heap)
    seen: set[Tile] = set()
    while heap:
        _, x, y = heapq.heappop(heap)
        corners = {(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)} - seen
        seen |= corners
        yield from sorted(corners, key=lambda c: (math.dist(c, spawn), c))


def _slot(drill: Tile, name: str, resources: dict[Tile, str], amounts: dict[Tile, int], min_ore: int,
          blocked: set[Tile], spawn: Point, with_furnace: bool):
    """The slot for a drill at `drill` with the furnace (if any) nearest spawn, and the tiles it covers."""
    drill_tiles = footprint(drill)
    if any(t in blocked or resources.get(t, name) != name for t in drill_tiles):
        return None
    if sum(amounts.get(t, 0) for t in drill_tiles if resources.get(t) == name) < min_ore:
        return None
    point = (float(drill[0]), float(drill[1]))
    if not with_furnace:
        stand = _stand(drill_tiles, blocked, spawn)
        return stand and (DrillSlot(point, stand, math.dist(point, spawn)), drill_tiles)
    for direction, (ox, oy) in sorted(FURNACE_OFFSETS.items(), key=lambda o: math.dist((point[0] + o[1][0], point[1] + o[1][1]), spawn)):
        furnace = (point[0] + ox, point[1] + oy)
        tiles = drill_tiles + footprint(furnace)
        if not any(t in blocked for t in tiles) and (stand := _stand(tiles, blocked, spawn)):
            return DrillFurnaceSlot(point, furnace, direction, stand, math.dist(point, spawn)), tiles
    return None


def _slots(name: str, resources: dict[Tile, str], amounts: dict[Tile, int], tiles: list[Tile],
           blocked: set[Tile], spawn: Point, with_furnace: bool) -> list:
    """Up to SLOTS_PER_RESOURCE non-overlapping slots on `name`, nearest spawn first (skipping tiny edge specks)."""
    # Prefer slots with >= 1000 ore so drills don't mine an edge tile dry mid-run; fall back on tiny synthetic maps.
    min_ore = 1000 if any(amounts.get(t, 0) >= 1000 for t in tiles) else 1
    blocked = set(blocked)  # grows as slots claim tiles
    slots = []
    for drill in _drills_nearest_first(tiles, spawn):
        if found := _slot(drill, name, resources, amounts, min_ore, blocked, spawn, with_furnace):
            slots.append(found[0])
            blocked.update(found[1])
            if len(slots) == SLOTS_PER_RESOURCE:
                break
    return sorted(slots, key=lambda slot: slot.distance)


def extract_sites(seed_map: dict, prototypes: Prototypes) -> Sites:
    spawn = (float(seed_map["spawn"]["x"]), float(seed_map["spawn"]["y"]))
    terrain_build, terrain_walk = _terrain(seed_map, prototypes)
    zone, crash_walk = _crash_site_tiles(prototypes)
    wrecks: list[Wreck] = []
    if seed_map.get("crash_site"):
        crash_walk = set(crash_walk)
        for row in seed_map["crash_site"]:
            items = row.get("items")
            wrecks.append(Wreck(row["name"], (float(row["x"]), float(row["y"])), dict(items) if isinstance(items, dict) else {}))
            if entity := prototypes.entities.get(row["name"]):
                crash_walk.update(box_tiles(at(entity.collision_box, (row["x"], row["y"]))))
        wrecks.sort(key=lambda w: math.dist(w.position, spawn))
    blocked = terrain_build | zone | crash_walk
    resources = {(math.floor(r["x"]), math.floor(r["y"])): r["name"] for r in seed_map.get("resources", [])}
    amounts = {(math.floor(r["x"]), math.floor(r["y"])): int(r.get("amount", 1000)) for r in seed_map.get("resources", [])}
    by_name: dict[str, list[Tile]] = {}
    for tile, name in resources.items():
        by_name.setdefault(name, []).append(tile)

    def nearby(rows) -> list[Point]:
        points = [(r["x"], r["y"]) for r in rows if not in_crash_site((r["x"], r["y"]))]
        return sorted(points, key=lambda p: math.dist(p, spawn))

    water = [(t["x"] + 0.5, t["y"] + 0.5) for t in seed_map.get("water_tiles", [])]
    slots = lambda name, with_furnace=True: _slots(name, resources, amounts, by_name.get(name, []), blocked, spawn, with_furnace)
    return Sites(
        seed=seed_map.get("seed"),
        spawn=spawn,
        map_exchange_string=seed_map.get("map_exchange_string"),
        huge_rocks=nearby(r for r in seed_map.get("rocks", []) if r["name"] == "huge-rock"),
        trees=nearby(seed_map.get("trees", [])),
        iron_slots=slots("iron-ore"),
        copper_slots=slots("copper-ore"),
        stone_slots=slots("stone"),
        coal_slots=slots("coal", with_furnace=False),
        nearest_water=min(water, key=lambda p: math.dist(p, spawn), default=None),
        wrecks=wrecks,
        blocked=frozenset(blocked),
        walk_blocked=frozenset(terrain_walk | crash_walk),
    )
