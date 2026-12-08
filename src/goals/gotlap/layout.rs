//! The powered machine field, service routes and rail site for a GOTLAP build configuration.
use super::{Build, GotlapConfig, build_list};
use crate::{
    blocks::*,
    layout::{BaseLayout, build_base_layout},
    sites::footprint,
    types::*,
};
use anyhow::{Result, anyhow, ensure};
use rustc_hash::FxHashSet;
use std::{ops::Deref, sync::Arc};

/// What a powered field pad holds. Assembler pads are anonymous: the planner picks (and may change) each assembler's
/// recipe after placing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PadKind {
    Lab,
    Assembler,
}
#[derive(Debug)]
pub struct FieldMachine {
    pub placement: EntityPlacement,
    pub kind: PadKind,
    pub cell: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TourStop {
    Iron(usize),
    Copper(usize),
    Loop(usize),
    Stone(usize),
}
#[derive(Debug)]
pub struct GotlapLayout {
    pub base: BaseLayout,
    pub coal_loops: Vec<CoalLoop>,
    pub power: PowerBlock,
    pub cells: Vec<MachineCell>,
    pub link_poles: Vec<Vec<EntityPlacement>>,
    pub machines: Vec<FieldMachine>,
    pub steel_row: FurnaceRow,
    pub rail: RailSite,
    pub tour: Vec<TourStop>,
    pub power_pole_crafts: i64,
    pub need_wood: i64,
    pub builds: Vec<Build>,
}
impl GotlapLayout {
    /// Pads of `kind` in layout order (the order expansions fill them).
    pub fn pads(&self, kind: PadKind) -> impl Iterator<Item = &FieldMachine> + '_ {
        self.machines.iter().filter(move |m| m.kind == kind)
    }

    /// The field pad at `pos`.
    pub fn pad_at(&self, pos: Point) -> Option<&FieldMachine> {
        self.machines.iter().find(|m| m.placement.position == pos)
    }
}
impl Deref for GotlapLayout {
    type Target = BaseLayout;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}
pub fn build_layout(sites: &Arc<Sites>, map: &SeedMap, p: &Prototypes, cfg: &GotlapConfig) -> Result<GotlapLayout> {
    ensure!(cfg.labs0 == 2 && cfg.labs >= cfg.labs0, "automation loading requires two starting labs");
    ensure!(cfg.red > 0 && cfg.green > 0, "red and green science assemblers are required");
    ensure!(
        [cfg.iron, cfg.copper, cfg.labs, cfg.red, cfg.green, cfg.engine, cfg.gear, cfg.cable]
            .into_iter()
            .all(|n| u8::try_from(n).is_ok()),
        "expansion counts exceed the build list's capacity"
    );
    ensure!(
        cfg.iron >= 4 && cfg.copper >= 2
            && cfg.iron <= sites.iron_slots.len()
            && cfg.copper <= sites.copper_slots.len()
            && cfg.stone_drills <= sites.stone_slots.len(),
        "requested ore slots unavailable"
    );
    let mut rejected = FxHashSet::default();
    loop {
        let n = rejected.len();
        let result = try_layout(sites, map, p, cfg, &mut rejected);
        if result.is_ok() || n == rejected.len() || rejected.len() >= STAND_TRIES {
            return result;
        }
    }
}

// Retry field siting when a later block closes the only exit from a machine cell.
fn try_layout(
    sites: &Arc<Sites>,
    map: &SeedMap,
    p: &Prototypes,
    cfg: &GotlapConfig,
    rejected: &mut FxHashSet<Tile>,
) -> Result<GotlapLayout> {
    let slots = [
        &sites.iron_slots[..cfg.iron],
        &sites.copper_slots[..cfg.copper],
        &sites.stone_slots[..cfg.stone_drills],
    ];
    let mut footprints = FxHashSet::default();
    for slot in slots.iter().flat_map(|s| s.iter()) {
        footprints.extend(footprint(slot.drill));
        footprints.extend(footprint(slot.furnace));
    }
    let mut avoid = footprints.clone();
    let mut coal_loops = find_coal_loops(sites, map, p, 4, cfg.loops, &avoid);
    ensure!(
        coal_loops.len() == cfg.loops && !coal_loops.is_empty(),
        "insufficient coal loops"
    );
    let opening: Vec<_> = slots[0]
        .iter()
        .take(6)
        .chain(slots[1].iter().take(2))
        .map(|s| s.stand)
        .chain([coal_loops[0].stand])
        .collect();
    let anchor = Point::new(
        opening.iter().map(|p| p.x).sum::<f64>() / opening.len() as f64,
        opening.iter().map(|p| p.y).sum::<f64>() / opening.len() as f64,
    );
    for c in &coal_loops {
        avoid.extend(occupied(&c.drills, p));
        avoid.insert(Tile::containing(c.stand));
    }
    let mut power = find_power_block(sites, map, p, &PowerSpec { chains: 1 }, anchor, &avoid)?;
    avoid.extend(&power.tiles);
    avoid.insert(Tile::containing(power.stand));
    let source = power.first_pole(sites, p, &avoid)?;
    avoid.insert(Tile::containing(source.position));
    let builds = build_list(cfg);
    let assemblers = cfg.assemblers.max(builds.iter().filter_map(|&b| super::assembler_count(b)).sum());
    let mut kinds = vec![PadKind::Lab; cfg.labs];
    kinds.extend(std::iter::repeat_n(PadKind::Assembler, assemblers));
    let mut cell_avoid = avoid.clone();
    cell_avoid.extend(rejected.iter().copied());
    let cells = find_machine_cells(sites, p, power.stand, kinds.len(), &cell_avoid)?;
    for cell in &cells {
        avoid.extend(cell.reserved_tiles());
    }
    let mut poles = vec![source.clone()];
    let mut link_poles = vec![];
    let mut machines = vec![];
    for (i, cell) in cells.iter().enumerate() {
        let from = poles.iter().map(|e| e.position).collect::<Vec<_>>();
        let to = cell.poles.iter().map(|e| e.position).collect::<Vec<_>>();
        let mut links = connect_poles(&from, &to, sites, &avoid);
        avoid.extend(occupied(&links, p));
        poles.extend_from_slice(&links);
        poles.extend_from_slice(&cell.poles);
        if i == 0 {
            links.insert(0, source.clone());
        }
        link_poles.push(links);
        for &position in &cell.slots {
            let Some(&kind) = kinds.get(machines.len()) else { break };
            let item = if kind == PadKind::Lab { "lab" } else { "assembling-machine-1" };
            machines.push(FieldMachine {
                placement: EntityPlacement {
                    item: item.into(),
                    position,
                    direction: None,
                },
                kind,
                cell: i,
            });
        }
    }
    let placements: Vec<_> = machines.iter().map(|m| m.placement.clone()).collect();
    ensure!(
        machines.len() == kinds.len() && check_power_network(&power, &placements, &poles, p),
        "incomplete machine field or disconnected power"
    );
    let mut steel_row = find_furnace_row(sites, p, cells[0].stand, cfg.steel_furnaces, Some(&avoid))?;
    avoid.extend(occupied(&steel_row.furnaces, p));
    avoid.insert(Tile::containing(steel_row.stand));
    let mut rail_sites = (**sites).clone();
    for cell in &cells {
        for tile in cell.exit_corridor.iter().copied().chain([Tile::containing(cell.stand)]) {
            avoid.remove(&tile);
            rail_sites.blocked.insert(tile);
        }
    }
    let near = cells.iter().map(|c| c.stand).collect::<Vec<_>>();
    let mut rail = find_rail_site(&rail_sites, p, &near, &avoid)?;
    // Construction reservations include walkable service corridors. Route against physical footprints only.
    for c in &coal_loops {
        footprints.extend(occupied(&c.drills, p));
    }
    footprints.extend(&power.tiles);
    footprints.extend(occupied(placements.iter().chain(&poles).chain(&steel_row.furnaces), p));
    let make_stands = |loops: &[CoalLoop], power_stand: Point, cells: &[MachineCell], steel: Point, rail: Point| {
        loops
            .iter()
            .map(|l| l.stand)
            .chain([power_stand])
            .chain(cells.iter().map(|c| c.stand))
            .chain([steel, rail])
            .collect::<Vec<_>>()
    };
    let mut stands = make_stands(&coal_loops, power.stand, &cells, steel_row.stand, rail.stand);
    let mut base = build_base_layout(sites, map, p, &footprints, &stands, slots, &[]);
    // Later construction can cut off the stand selected for an early block. Keep its
    // buildings and move service to a connected tile reaching every interaction.
    let limit = p.character.reach_distance - 0.8;
    let restore_access = |stand: &mut Point, targets: &[Point], forbidden: &[Tile]| -> Result<bool> {
        if base.spawn_reach.contains(&Tile::containing(*stand)) {
            return Ok(false);
        }
        *stand = base
            .spawn_reach
            .iter()
            .copied()
            .filter(|t| {
                let point = t.centre();
                !forbidden.contains(t) && targets.iter().all(|target| point.dist(*target) <= limit)
            })
            .min_by(|a, b| a.centre().dist(*stand).total_cmp(&b.centre().dist(*stand)).then(a.cmp(b)))
            .ok_or_else(|| anyhow!("no accessible service stand for block at {stand:?}"))?
            .centre();
        Ok(true)
    };
    let mut moved = restore_access(&mut power.stand, &power.chains[0].entities().map(|e| e.position), &[])?;
    for l in &mut coal_loops {
        moved |= restore_access(&mut l.stand, &l.drills.iter().map(|d| d.position).collect::<Vec<_>>(), &[])?;
    }
    for cell in &cells {
        let tile = Tile::containing(cell.stand);
        if !base.spawn_reach.contains(&tile) {
            rejected.insert(tile);
            anyhow::bail!("machine cell has no reachable exit at {:?}", cell.stand);
        }
    }
    moved |= restore_access(
        &mut steel_row.stand,
        &steel_row.furnaces.iter().map(|e| e.position).collect::<Vec<_>>(),
        &[],
    )?;
    moved |= restore_access(
        &mut rail.stand,
        &[rail.loco.position, rail.rails[0].position, rail.rails[1].position],
        &placement_tiles(&rail.loco, p),
    )?;
    if moved {
        stands = make_stands(&coal_loops, power.stand, &cells, steel_row.stand, rail.stand);
        base = build_base_layout(sites, map, p, &footprints, &stands, slots, &[]);
    }
    exclude_ambiguous_mining_targets(&mut base, map, p);
    let tour = harvest_tour(&base, &coal_loops, &stands, cells[0].stand)?;
    let power_pole_crafts = (link_poles[0].len() + cells[0].poles.len()).div_ceil(2) as i64;
    let need_wood = (poles.len().div_ceil(2) + 2 * cfg.stone_drills) as i64;
    Ok(GotlapLayout {
        base,
        coal_loops,
        power,
        cells,
        link_poles,
        machines,
        steel_row,
        rail,
        tour,
        power_pole_crafts,
        need_wood,
        builds,
    })
}

fn exclude_ambiguous_mining_targets(base: &mut BaseLayout, map: &SeedMap, p: &Prototypes) {
    // A canopy over a rock or tree trunk can select the wrong entity when the runner clicks its centre.
    let selection_boxes: Vec<_> = map
        .trees
        .iter()
        .chain(&map.rocks)
        .filter_map(|entity| {
            let pos = Point::new(entity.x, entity.y);
            let proto = p.entities.get(&entity.name)?;
            Some((pos, crate::sites::at(proto.selection_box, pos)))
        })
        .collect();
    let unambiguous = |target: &Point| {
        !selection_boxes.iter().any(|(pos, bounds)| pos != target && crate::validator::contains(*bounds, *target))
    };
    base.huge_rocks.retain(unambiguous);
    base.big_rocks.retain(unambiguous);
    for (tree, wood) in base.sites.trees.iter().zip(&mut base.tree_wood) {
        if !unambiguous(tree) {
            *wood = 0;
        }
    }
}

fn harvest_tour(base: &BaseLayout, coal_loops: &[CoalLoop], stands: &[Point], start: Point) -> Result<Vec<TourStop>> {
    let mut stops = Vec::new();
    for (list, stop) in [
        (&base.iron_slots, TourStop::Iron as fn(usize) -> TourStop),
        (&base.copper_slots, TourStop::Copper),
        (&base.stone_slots, TourStop::Stone),
    ] {
        stops.extend(list.iter().enumerate().map(|(i, s)| (stop(i), s.stand)));
    }
    stops.extend(coal_loops.iter().enumerate().map(|(i, l)| (TourStop::Loop(i), l.stand)));
    for &s in stands.iter().chain(stops.iter().map(|(_, p)| p)) {
        ensure!(
            base.spawn_reach.contains(&Tile::containing(s)),
            "unreachable service stand {s:?}"
        );
    }
    let mut prev = start;
    let mut tour = Vec::new();
    while !stops.is_empty() {
        let nearest = stops
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let d = |pos| base.route_cache.poi_distance(prev, pos).unwrap_or(f64::INFINITY);
                d(a.1).total_cmp(&d(b.1))
            })
            .unwrap()
            .0;
        let (stop, pos) = stops.remove(nearest);
        tour.push(stop);
        prev = pos;
    }
    Ok(tour)
}
