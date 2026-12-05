"""Milestone 1: Steel Axe% two-level optimizer and TAS plan compiler.

Level 1: Solves a multi-resource CP-SAT macro model over the Factorio 2.1.25 Steel Axe% tech tree:
  steam-power (50 iron) + electronics (10 copper) -> automation-science-pack (craft 1 lab)
  -> [optional: automation (10 red sci -> assembling-machine-1)]
  -> steel-processing (50 red sci) -> steel-axe (50 steel plates = 250 iron plates).

Level 2: Uses `tastorio.scheduler.optimize_steel_axe_schedule` (beam search over atomic macro-tasks
on the fast `tastorio.sim.SimState` simulator) to choose the fastest task order, batching, stone
strategy, and hand-crafting vs automation split, then replays the winning schedule into a verified Plan.

CLI: `uv run python -m tastorio.steel_axe --seed N [--map-gen-settings FILE] [--out plan.json] [--verify]`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from ortools.sat.python import cp_model

from tastorio.prototypes import Prototypes
from tastorio.scheduler import optimize_steel_axe_schedule, replay_schedule
from tastorio.sites import Sites, extract_sites
from tastorio.steps import Plan
from tastorio.validator import validate_plan
from tools import common
from tools.common import fail

MACRO_DT = 10  # seconds per macro CP-SAT step
VERIFY_TICKS = 70000  # ~19.4 min cap for headless verification


@dataclass(frozen=True)
class SteelAxeConfig:
    """Solved macro buildout parameters for a Steel Axe% run."""
    n_iron_drills: int
    n_copper_drills: int
    n_coal_drills: int
    n_labs: int
    n_assemblers: int
    use_automation: bool
    n_steel_furnaces: int
    est_finish_s: int
    est_steel_proc_s: int
    est_power_s: int


def solve_steel_axe_macro(
    sites: Sites,
    prototypes: Prototypes,
    horizon_s: int = 420,
    max_iron_drills: int = 12,
    max_copper_drills: int = 4,
    max_labs: int = 6,
    max_assemblers: int = 6,
    max_steel_furnaces: int = 12,
) -> SteelAxeConfig:
    """Solve the macro Steel Axe% buildout (machine counts + automation decision) with CP-SAT."""
    H = horizon_s // MACRO_DT
    model = cp_model.CpModel()

    iron_d = [model.new_int_var(1, max_iron_drills, f"id_{t}") for t in range(H)]
    cop_d = [model.new_int_var(0, max_copper_drills, f"cd_{t}") for t in range(H)]
    coal_d = [model.new_int_var(0, 2, f"coald_{t}") for t in range(H)]
    labs = [model.new_int_var(0, max_labs, f"lab_{t}") for t in range(H)]
    asms = [model.new_int_var(0, max_assemblers, f"asm_{t}") for t in range(H)]
    steel_f = [model.new_int_var(0, max_steel_furnaces, f"sf_{t}") for t in range(H)]
    power = [model.new_bool_var(f"pwr_{t}") for t in range(H)]

    add_iron = [model.new_int_var(0, max_iron_drills, f"ai_{t}") for t in range(H)]
    add_cop = [model.new_int_var(0, max_copper_drills, f"ac_{t}") for t in range(H)]
    add_coal = [model.new_int_var(0, 2, f"acoal_{t}") for t in range(H)]
    add_lab = [model.new_int_var(0, max_labs, f"al_{t}") for t in range(H)]
    add_asm = [model.new_int_var(0, max_assemblers, f"aa_{t}") for t in range(H)]
    add_sf = [model.new_int_var(0, max_steel_furnaces, f"asf_{t}") for t in range(H)]
    add_pwr = [model.new_bool_var(f"ap_{t}") for t in range(H)]

    got_steam = [model.new_bool_var(f"gs_{t}") for t in range(H)]
    got_elec = [model.new_bool_var(f"ge_{t}") for t in range(H)]
    got_auto = [model.new_bool_var(f"ga_{t}") for t in range(H)]
    got_steel_proc = [model.new_bool_var(f"gsp_{t}") for t in range(H)]
    done = [model.new_bool_var(f"done_{t}") for t in range(H)]

    hand_red = [model.new_int_var(0, 2, f"hr_{t}") for t in range(H)]
    asm_red = [model.new_int_var(0, max_assemblers, f"ar_{t}") for t in range(H)]
    sci_auto = [model.new_int_var(0, max_labs, f"sa_{t}") for t in range(H)]
    sci_steel = [model.new_int_var(0, 2 * max_labs, f"ss_{t}") for t in range(H)]
    steel_smelt_8 = [model.new_int_var(0, 5 * max_steel_furnaces, f"sm_{t}") for t in range(H)]

    iron_inv2 = [model.new_int_var(0, 4000, f"ii_{t}") for t in range(H)]
    cop_inv2 = [model.new_int_var(0, 2000, f"ci_{t}") for t in range(H)]
    red_inv = [model.new_int_var(0, 100, f"ri_{t}") for t in range(H)]
    cum_iron2 = [model.new_int_var(0, 6000, f"cumi_{t}") for t in range(H)]
    cum_cop2 = [model.new_int_var(0, 3000, f"cumc_{t}") for t in range(H)]
    cum_auto = [model.new_int_var(0, 20, f"cuma_{t}") for t in range(H)]
    cum_sp = [model.new_int_var(0, 60, f"cumsp_{t}") for t in range(H)]
    cum_steel8 = [model.new_int_var(0, 500, f"cumst_{t}") for t in range(H)]

    model.add(sum(add_coal) == 2)
    model.add(sum(add_pwr) == 1)

    for t in range(H):
        if t == 0:
            model.add(iron_d[0] == 1)
            model.add(add_iron[0] == 0)
            model.add(cop_d[0] == 0)
            model.add(add_cop[0] == 0)
            model.add(coal_d[0] == 0)
            model.add(add_coal[0] == 0)
            model.add(labs[0] == 0)
            model.add(add_lab[0] == 0)
            model.add(asms[0] == 0)
            model.add(add_asm[0] == 0)
            model.add(steel_f[0] == 0)
            model.add(add_sf[0] == 0)
            model.add(power[0] == 0)
            model.add(add_pwr[0] == 0)
        else:
            model.add(iron_d[t] == iron_d[t - 1] + add_iron[t])
            model.add(cop_d[t] == cop_d[t - 1] + add_cop[t])
            model.add(coal_d[t] == coal_d[t - 1] + add_coal[t])
            model.add(labs[t] == labs[t - 1] + add_lab[t])
            model.add(asms[t] == asms[t - 1] + add_asm[t])
            model.add(steel_f[t] == steel_f[t - 1] + add_sf[t])
            model.add(power[t] == power[t - 1] + add_pwr[t])
            model.add(got_steam[t] >= got_steam[t - 1])
            model.add(got_elec[t] >= got_elec[t - 1])
            model.add(got_auto[t] >= got_auto[t - 1])
            model.add(got_steel_proc[t] >= got_steel_proc[t - 1])
            model.add(done[t] >= done[t - 1])

        iron_prod2 = 5 * iron_d[t - 1] if t >= 2 else 0
        cop_prod2 = 5 * cop_d[t - 1] if t >= 2 else 0
        loot2 = 12 if t == 1 else 0
        model.add(coal_d[t] >= 2 * power[t])

        iron_spend2 = (
            18 * add_iron[t]
            + 18 * add_cop[t]
            + 18 * add_coal[t]
            + 84 * add_pwr[t]
            + 72 * add_lab[t]
            + 44 * add_asm[t]
            + 4 * (hand_red[t] + asm_red[t])
        )
        cop_spend2 = (
            2 * add_pwr[t]
            + 30 * add_lab[t]
            + 9 * add_asm[t]
            + 2 * (hand_red[t] + asm_red[t])
        )

        steel_iron2 = model.new_int_var(0, 1000, f"sti_{t}")
        model.add(8 * steel_iron2 >= 10 * steel_smelt_8[t])

        prev_i = 0 if t == 0 else iron_inv2[t - 1]
        prev_c = 0 if t == 0 else cop_inv2[t - 1]
        prev_r = 0 if t == 0 else red_inv[t - 1]
        prev_ci = 0 if t == 0 else cum_iron2[t - 1]
        prev_cc = 0 if t == 0 else cum_cop2[t - 1]
        prev_ca = 0 if t == 0 else cum_auto[t - 1]
        prev_csp = 0 if t == 0 else cum_sp[t - 1]
        prev_cst = 0 if t == 0 else cum_steel8[t - 1]

        model.add(iron_inv2[t] == prev_i + iron_prod2 + loot2 - iron_spend2 - steel_iron2)
        model.add(cop_inv2[t] == prev_c + cop_prod2 - cop_spend2)
        model.add(red_inv[t] == prev_r + hand_red[t] + asm_red[t] - sci_auto[t] - sci_steel[t])

        model.add(cum_iron2[t] == prev_ci + iron_prod2)
        model.add(cum_cop2[t] == prev_cc + cop_prod2)
        model.add(cum_auto[t] == prev_ca + sci_auto[t])
        model.add(cum_sp[t] == prev_csp + sci_steel[t])
        model.add(cum_steel8[t] == prev_cst + steel_smelt_8[t])

        model.add(cum_iron2[t] >= 100).only_enforce_if(got_steam[t])
        model.add(cum_cop2[t] >= 20).only_enforce_if(got_elec[t])
        model.add(add_pwr[t] <= got_steam[t])
        model.add(add_lab[t] <= max_labs * got_elec[t])
        model.add(add_lab[t] <= max_labs * got_steam[t])
        model.add(hand_red[t] <= 2 * power[t])
        model.add(hand_red[t] <= 2 * labs[t])
        model.add(cum_auto[t] >= 10).only_enforce_if(got_auto[t])
        model.add(add_asm[t] <= max_assemblers * got_auto[t])
        model.add(asm_red[t] <= asms[t])
        model.add(asm_red[t] <= max_assemblers * power[t])
        model.add(2 * sci_auto[t] + sci_steel[t] <= 2 * labs[t])
        model.add(sci_auto[t] + sci_steel[t] <= 2 * max_labs * power[t])
        model.add(cum_sp[t] >= 50).only_enforce_if(got_steel_proc[t])
        model.add(steel_smelt_8[t] <= 5 * steel_f[t])
        model.add(steel_smelt_8[t] <= 5 * max_steel_furnaces * got_steel_proc[t])
        model.add(cum_steel8[t] >= 400).only_enforce_if(done[t])

        model.add(
            9 * add_iron[t]
            + 9 * add_cop[t]
            + 9 * add_coal[t]
            + 16 * add_pwr[t]
            + 20 * add_lab[t]
            + 14 * add_asm[t]
            + 1 * add_sf[t]
            + 11 * hand_red[t]
            <= 24
        )

    model.add(done[H - 1] == 1)
    finish_step = model.new_int_var(0, H - 1, "finish_step")
    model.add(finish_step == H - sum(done))
    model.minimize(
        finish_step * 1000
        + iron_d[H - 1] * 2
        + cop_d[H - 1] * 2
        + labs[H - 1] * 3
        + asms[H - 1] * 2
        + steel_f[H - 1]
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 15.0
    solver.parameters.num_workers = 2
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Steel Axe macro CP-SAT failed: {solver.status_name(status)}")

    f_step = int(solver.value(finish_step))
    sp_step = H - sum(int(solver.value(got_steel_proc[t])) for t in range(H))
    pwr_step = H - sum(int(solver.value(power[t])) for t in range(H))
    n_asms = int(solver.value(asms[H - 1]))
    return SteelAxeConfig(
        n_iron_drills=int(solver.value(iron_d[H - 1])),
        n_copper_drills=int(solver.value(cop_d[H - 1])),
        n_coal_drills=4,
        n_labs=int(solver.value(labs[H - 1])),
        n_assemblers=n_asms,
        use_automation=n_asms > 0,
        n_steel_furnaces=int(solver.value(steel_f[H - 1])),
        est_finish_s=f_step * MACRO_DT,
        est_steel_proc_s=sp_step * MACRO_DT,
        est_power_s=pwr_step * MACRO_DT,
    )


def compile_steel_axe_plan(
    seed_map: dict,
    prototypes: Prototypes,
    cfg: SteelAxeConfig,
    map_gen_settings: dict | None = None,
    beam_width: int = 20,
) -> Plan:
    """Search for the fastest Steel Axe% schedule anchored by `cfg`, then replay it into a `Plan`."""
    search_res = optimize_steel_axe_schedule(
        seed_map,
        prototypes,
        macro_iron=cfg.n_iron_drills,
        macro_copper=cfg.n_copper_drills,
        macro_labs=cfg.n_labs,
        macro_asms=cfg.n_assemblers if cfg.use_automation else 0,
        macro_steel=cfg.n_steel_furnaces,
        beam_width=beam_width,
    )
    return replay_schedule(search_res, prototypes, map_gen_settings=map_gen_settings)


def build_steel_axe_plan(
    seed_map: dict,
    prototypes: Prototypes,
    map_gen_settings: dict | None = None,
    beam_width: int = 20,
) -> tuple[Plan, SteelAxeConfig]:
    sites = extract_sites(seed_map, prototypes)
    cfg = solve_steel_axe_macro(sites, prototypes)
    search_res = optimize_steel_axe_schedule(
        seed_map,
        prototypes,
        macro_iron=cfg.n_iron_drills,
        macro_copper=cfg.n_copper_drills,
        macro_labs=cfg.n_labs,
        macro_asms=cfg.n_assemblers if cfg.use_automation else 0,
        macro_steel=cfg.n_steel_furnaces,
        beam_width=beam_width,
    )
    plan = replay_schedule(search_res, prototypes, map_gen_settings=map_gen_settings)
    winner = search_res.config
    final_cfg = SteelAxeConfig(
        n_iron_drills=winner.n_iron_drills,
        n_copper_drills=winner.n_copper_drills,
        n_coal_drills=winner.n_coal_drills,
        n_labs=winner.n_labs,
        n_assemblers=winner.n_assemblers,
        use_automation=winner.use_automation,
        n_steel_furnaces=winner.n_steel_furnaces,
        est_finish_s=search_res.est_ticks // 60,
        est_steel_proc_s=cfg.est_steel_proc_s,
        est_power_s=cfg.est_power_s,
    )
    return plan, final_cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tastorio.steel_axe", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--map-gen-settings", type=Path, help="map-gen-settings JSON file")
    parser.add_argument("--seed-map", type=Path, help="reuse an existing seed-map JSON")
    parser.add_argument("--out", type=Path, help="write the plan JSON here")
    parser.add_argument("--beam-width", type=int, default=20, help="beam search width per macro candidate")
    parser.add_argument("--verify", action="store_true", help="run the plan in headless Factorio and print a summary")
    args = parser.parse_args(argv)

    def command():
        from tastorio.exporter import run_plan_headless
        from tools.headless import inspect_seed
        settings = json.loads(args.map_gen_settings.read_text(encoding="utf-8")) if args.map_gen_settings else None
        prototypes = Prototypes.load()
        seed_map = (json.loads(args.seed_map.read_text(encoding="utf-8")) if args.seed_map
                    else inspect_seed(args.seed, radius=128, map_gen_settings=settings))
        sites = extract_sites(seed_map, prototypes)
        macro_cfg = solve_steel_axe_macro(sites, prototypes)
        search_res = optimize_steel_axe_schedule(
            seed_map, prototypes,
            macro_iron=macro_cfg.n_iron_drills,
            macro_copper=macro_cfg.n_copper_drills,
            macro_labs=macro_cfg.n_labs,
            macro_asms=macro_cfg.n_assemblers if macro_cfg.use_automation else 0,
            macro_steel=macro_cfg.n_steel_furnaces,
            beam_width=args.beam_width,
            verbose=True,
        )
        plan = replay_schedule(search_res, prototypes, map_gen_settings=settings)
        diagnostics = validate_plan(plan, prototypes, seed_map)
        for d in diagnostics:
            print(f"step {d.step_index} {d.severity} {d.code}: {d.message}")
        if any(d.severity == "error" for d in diagnostics):
            fail("plan failed validation")
        print(
            f"Solved Steel Axe%: {search_res.config} "
            f"({len(plan.steps)} steps, est {search_res.est_ticks} ticks = {search_res.est_ticks / 60:.1f}s, "
            f"{search_res.candidates_evaluated} macro candidates, {search_res.states_expanded} states expanded)"
        )
        print("Tasks:", " -> ".join(repr(t) for t in search_res.tasks))
        if args.out:
            plan.save(args.out)
            print(args.out)
        if args.verify:
            res = run_plan_headless(plan, VERIFY_TICKS, prototypes, stall_ticks=1200)
            print(json.dumps(res.summary(), indent=1))

    return common.run(command)


if __name__ == "__main__":
    raise SystemExit(main())
