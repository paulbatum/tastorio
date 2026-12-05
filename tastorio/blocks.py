"""Seed-agnostic build blocks placed on `Sites`: steam power with labs and assemblers, a self-feeding burner coal
loop, and a row of stone furnaces.

Each finder returns entity placements plus one clear `stand` point from which the character reaches every entity
(`reach_distance - REACH_MARGIN` to the entity's position). Positions are entity centres, as in Factorio: 2x2
entities sit on tile corners, odd-sized ones on tile centres.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from tastorio.prototypes import Box, Prototypes
from tastorio.sites import Point, Sites, Tile, box_tiles, footprint
from tastorio.validator import QUARTER_TURNS, at, overlaps, rotate

DIRECTIONS = ("north", "east", "south", "west")
REACH_MARGIN = 0.6
STAND_TRIES = 12
# Power chain in the frame of a pump facing north (water to its north), as offsets from the pump for side s = +-1:
# the pump outputs south into the boiler's water input; the boiler's steam output feeds the steam engine.
BOILER_OFFSET, ENGINE_OFFSET, INLAND_OFFSET = (0.5, 2.0), (4.0, 2.0), (3.0, 6.0)
# Tiles (as centre offsets, pump facing north) that must be water: offshore-pump's second tile_buildability_rule.
PUMP_WATER = [(dx, dy) for dx in (-1, 0, 1) for dy in (-2, -1)]
# Self-feeding burner drill cycles: (drill corner offset, direction), each feeding the next and the last the first.
COAL_LOOPS = {
    2: [[((0, 0), "east"), ((2, 0), "west")], [((0, 0), "south"), ((0, 2), "north")]],
    4: [[((0, 0), "east"), ((2, 0), "south"), ((2, 2), "west"), ((0, 2), "north")],
        [((0, 0), "south"), ((0, 2), "east"), ((2, 2), "north"), ((2, 0), "west")]],
}
FURNACE_SEARCH_RADIUS = 32


@dataclass(frozen=True)
class EntityPlacement:
    item: str
    position: Point
    direction: str | None = None


@dataclass(frozen=True)
class PowerLabBlock:
    pump: EntityPlacement
    boiler: EntityPlacement
    engine: EntityPlacement
    poles: list[EntityPlacement]
    labs: list[EntityPlacement]
    assemblers: list[EntityPlacement]
    stand: Point
    distance: float

    @property
    def entities(self) -> list[EntityPlacement]:
        return [self.pump, self.boiler, self.engine, *self.poles, *self.labs, *self.assemblers]


@dataclass(frozen=True)
class CoalLoop:
    drills: list[EntityPlacement]
    stand: Point
    distance: float


@dataclass(frozen=True)
class FurnaceRow:
    furnaces: list[EntityPlacement]
    stand: Point


def turn(offset: Point, direction: str | None) -> Point:
    """`offset` rotated clockwise from north to `direction` (y points south)."""
    x, y = offset
    for _ in range(QUARTER_TURNS.get(direction or "north", 0)):
        x, y = -y, x
    return x, y


def shift(point: Point, offset: Point) -> Point:
    return point[0] + offset[0], point[1] + offset[1]


def collision(placement: EntityPlacement, prototypes: Prototypes) -> Box:
    entity = prototypes.placed_entity(placement.item)
    return at(rotate(entity.collision_box, placement.direction), placement.position)


def placement_tiles(placement: EntityPlacement, prototypes: Prototypes) -> list[Tile]:
    return box_tiles(collision(placement, prototypes))


def occupied(placements, prototypes: Prototypes) -> set[Tile]:
    return {t for placement in placements for t in placement_tiles(placement, prototypes)}


def drill_output(drill: EntityPlacement, prototypes: Prototypes) -> Tile:
    """The tile a mining drill drops its output on."""
    entity = prototypes.placed_entity(drill.item)
    x, y = shift(drill.position, turn(tuple(prototypes.raw[entity.type][entity.name]["vector_to_place_result"]), drill.direction))
    return math.floor(x), math.floor(y)


def _tile_point(tile: Tile) -> Point:
    return tile[0] + 0.5, tile[1] + 0.5


def _reach(prototypes: Prototypes) -> float:
    return prototypes.character.reach_distance - REACH_MARGIN


def _supply(pole: Point, prototypes: Prototypes) -> Box:
    r = prototypes.raw["electric-pole"]["small-electric-pole"]["supply_area_distance"]
    return (pole[0] - r, pole[1] - r), (pole[0] + r, pole[1] + r)


def _power_chains(sites: Sites, water: set[Tile], prototypes: Prototypes):
    """Pump, boiler, and engine placements on shoreline tiles, nearest spawn first, with the land point to stand near."""
    obstacles = sites.blocked - water
    shore = {(x + dx, y + dy) for x, y in water for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0))} - water
    for tile in sorted(shore, key=lambda t: (math.dist(_tile_point(t), sites.spawn), t)):
        if tile in sites.blocked:
            continue
        pump_at = _tile_point(tile)
        for direction in DIRECTIONS:
            wet = [shift(pump_at, turn(offset, direction)) for offset in PUMP_WATER]
            if not all((math.floor(x), math.floor(y)) in water for x, y in wet):
                continue
            pump = EntityPlacement("offshore-pump", pump_at, direction)
            pump_tiles = set(placement_tiles(pump, prototypes))
            if pump_tiles & obstacles:
                continue
            for side in (1, -1):
                boiler = EntityPlacement("boiler", shift(pump_at, turn((BOILER_OFFSET[0] * side, BOILER_OFFSET[1]), direction)),
                                         DIRECTIONS[(DIRECTIONS.index(direction) + 2 - side) % 4])
                engine = EntityPlacement("steam-engine", shift(pump_at, turn((ENGINE_OFFSET[0] * side, ENGINE_OFFSET[1]), direction)),
                                         DIRECTIONS[(DIRECTIONS.index(direction) + 1) % 4])
                tiles = placement_tiles(boiler, prototypes) + placement_tiles(engine, prototypes)
                if not any(t in sites.blocked or t in pump_tiles for t in tiles):
                    inland = shift(pump_at, turn((INLAND_OFFSET[0] * side, INLAND_OFFSET[1]), direction))
                    yield [pump, boiler, engine], pump_tiles | set(tiles), inland


def _electrify(chain: list[EntityPlacement], taken: set[Tile], stand: Point, machines: list[str], sites: Sites,
               prototypes: Prototypes) -> tuple[list[EntityPlacement], list[EntityPlacement]] | None:
    """Greedily place `machines` (3x3) and small poles around `stand`, every machine powered from the engine."""
    limit, wire = _reach(prototypes), prototypes.raw["electric-pole"]["small-electric-pole"]["maximum_wire_distance"]
    sx, sy = math.floor(stand[0]), math.floor(stand[1])
    blocked = set(sites.blocked) | taken | {(sx, sy)}
    # Keep one clear exit corridor from `stand` so placed labs/poles never box the character in.
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ray = [(sx + k * dx, sy + k * dy) for k in range(1, 9)]
        if all(t not in blocked for t in ray):
            blocked.update(ray)
            break
    span = range(math.floor(-limit), math.ceil(limit) + 1)
    spots = sorted((p for dx in span for dy in span
                    if math.dist(p := (math.floor(stand[0]) + dx + 0.5, math.floor(stand[1]) + dy + 0.5), stand) <= limit),
                   key=lambda p: math.dist(p, stand))
    poles: list[Point] = []

    def pole_for(box: Box, also: set[Tile]) -> Point | None:
        for spot in spots:
            tile = (math.floor(spot[0]), math.floor(spot[1]))
            if (tile not in blocked and tile not in also and overlaps(_supply(spot, prototypes), box)
                    and (not poles or any(math.dist(spot, p) <= wire for p in poles))):
                return spot
        return None

    def add_pole(spot: Point):
        poles.append(spot)
        blocked.add((math.floor(spot[0]), math.floor(spot[1])))

    first = pole_for(collision(chain[2], prototypes), set())
    if first is None:
        return None
    add_pole(first)
    placed = []
    for item in machines:
        choice = None
        for spot in spots:
            machine = EntityPlacement(item, spot)
            tiles = set(placement_tiles(machine, prototypes))
            if tiles & blocked:
                continue
            box = collision(machine, prototypes)
            if any(overlaps(_supply(p, prototypes), box) for p in poles):
                choice = (machine, tiles, None)
                break
            if choice is None and (pole := pole_for(box, tiles)):
                choice = (machine, tiles, pole)
        if choice is None:
            return None
        machine, tiles, pole = choice
        placed.append(machine)
        blocked.update(tiles)
        if pole:
            add_pole(pole)
    return [EntityPlacement("small-electric-pole", p) for p in poles], placed


def find_power_lab_block(sites: Sites, seed_map: dict, prototypes: Prototypes, num_labs: int = 5,
                         num_assemblers: int = 0) -> PowerLabBlock:
    """Offshore pump, boiler, and steam engine on the shoreline nearest spawn, powering labs and assemblers."""
    water = {(math.floor(t["x"]), math.floor(t["y"])) for t in seed_map.get("water_tiles", [])}
    limit = _reach(prototypes)
    machines = ["lab"] * num_labs + ["assembling-machine-1"] * num_assemblers
    for chain, taken, inland in _power_chains(sites, water, prototypes):
        stands = []
        for dx in range(-10, 11):
            for dy in range(-10, 11):
                tile = (math.floor(inland[0]) + dx, math.floor(inland[1]) + dy)
                point = _tile_point(tile)
                if (tile not in sites.blocked and tile not in taken and sites.clear(point)
                        and all(math.dist(point, e.position) <= limit for e in chain)):
                    stands.append(point)
        for stand in sorted(stands, key=lambda p: math.dist(p, inland))[:STAND_TRIES]:
            if found := _electrify(chain, taken, stand, machines, sites, prototypes):
                poles, placed = found
                return PowerLabBlock(*chain, poles, placed[:num_labs], placed[num_labs:], stand, math.dist(stand, sites.spawn))
    raise ValueError(f"no shoreline fits a power block with {num_labs} labs and {num_assemblers} assemblers")


def find_coal_loop(sites: Sites, seed_map: dict, prototypes: Prototypes, size: int = 2) -> CoalLoop:
    """`size` burner drills on coal nearest spawn, each dropping coal into the next one's fuel slot."""
    if size not in COAL_LOOPS:
        raise ValueError(f"coal loops have {' or '.join(map(str, COAL_LOOPS))} drills, not {size}")
    coal = {(math.floor(r["x"]), math.floor(r["y"])) for r in seed_map.get("resources", []) if r["name"] == "coal"}
    limit = _reach(prototypes)
    for x, y in sorted(coal, key=lambda t: (math.dist(_tile_point(t), sites.spawn), t)):
        for template in COAL_LOOPS[size]:
            drills = [EntityPlacement("burner-mining-drill", (float(x + 1 + dx), float(y + 1 + dy)), direction)
                      for (dx, dy), direction in template]
            tiles = {t for drill in drills for t in footprint(drill.position)}
            if any(t not in coal or t in sites.blocked for t in tiles):
                continue
            xs, ys = [t[0] for t in tiles], [t[1] for t in tiles]
            ring = [_tile_point((tx, ty)) for tx in range(min(xs) - 1, max(xs) + 2) for ty in range(min(ys) - 1, max(ys) + 2)
                    if (tx, ty) not in tiles]
            ring = [p for p in ring if sites.clear(p) and all(math.dist(p, d.position) <= limit for d in drills)]
            if ring:
                stand = min(ring, key=lambda p: (math.dist(p, sites.spawn), p))
                return CoalLoop(drills, stand, math.dist(stand, sites.spawn))
    raise ValueError(f"no coal fits a {size}-drill loop")


def _furnace_rows(stand: Tile, count: int):
    """Furnace corner positions along the aisle through `stand`: one side first, then both sides."""
    sx, sy = stand
    reach = range(-count, count + 1)
    for horizontal in (True, False):
        sides = [[(sx + 2 * i, sy + side) if horizontal else (sx + side, sy + 2 * i) for i in reach] for side in (-1, 2)]
        yield from sides
        yield sides[0] + sides[1]


def find_furnace_row(sites: Sites, prototypes: Prototypes, near: Point, count: int = 8,
                     avoid: set[Tile] | None = None) -> FurnaceRow:
    """`count` stone furnaces along an aisle nearest `near`, all reachable from one stand in the aisle."""
    avoid = avoid or set()
    blocked = sites.blocked | avoid
    walk_blocked = sites.walk_blocked | avoid
    limit = _reach(prototypes)
    span = range(-FURNACE_SEARCH_RADIUS, FURNACE_SEARCH_RADIUS + 1)
    tiles = [(math.floor(near[0]) + dx, math.floor(near[1]) + dy) for dx in span for dy in span]
    for tile in sorted(tiles, key=lambda t: (math.dist(_tile_point(t), near), t)):
        stand = _tile_point(tile)
        if tile in blocked or not sites.clear(stand):
            continue
        for row in _furnace_rows(tile, count):
            slots = [(float(x), float(y)) for x, y in row
                     if math.dist((x, y), stand) <= limit and not any(t in blocked for t in footprint((x, y)))]
            if len(slots) >= count:
                slots = sorted(sorted(slots, key=lambda p: (math.dist(p, stand), p))[:count])
                furnaces = [EntityPlacement("stone-furnace", p) for p in slots]
                after = replace(sites, walk_blocked=walk_blocked | occupied(furnaces, prototypes))
                if not after.clear(sites.spawn):
                    continue
                try:
                    path = [sites.spawn, *after.route(sites.spawn, stand)]
                except ValueError:
                    continue
                if all(after.walkable(a, b) for a, b in zip(path, path[1:])):
                    return FurnaceRow(furnaces, stand)
    raise ValueError(f"no room for {count} furnaces near {near}")
