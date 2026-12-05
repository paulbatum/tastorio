# tastorio package

Offline modelling of TAS plans. Run tests with `uv run python -m unittest discover -s tests`.

- `tastorio/prototypes.py` — typed lookups over the locked base `data-raw-dump.json` (`Prototypes.load()`): recipes, items, entities, technologies, character constants, and `inventory_slot_for(entity, role)`, which maps logical inventory roles to `defines.inventory.*`. Factorio 2.1 schema notes: recipes have `categories` lists, items have `fuel_categories` lists, and early technologies unlock by `research_trigger` rather than science.
- `tastorio/steps.py` — the plan IR: `Plan` holds a flat list of `Step`s. `FIELDS` lists the step kinds and the fields each uses; JSON omits default-valued fields and writes one step per line. Kinds and modifiers cover the FTG step set so plans can be exported to FTG later.
- `tastorio/validator.py` — `validate_plan(plan, prototypes, seed_map=None)` returns `Diagnostic`s. It simulates position, placed entities, seed-map obstacles, unlocked recipes, and an approximate inventory (freeplay crash-site start). Errors mark steps that cannot work; warnings mark ones the approximations cannot confirm (untracked targets, inventory shortfalls, trigger technologies).

Known approximations: build positions are not snapped to the grid, cliffs block a fixed 2x2 box (the seed map has no cliff orientation), and machine output is only known through `take` steps.
