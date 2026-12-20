-- Dumps the starting area of nauvis to script-output/seed-map.json on the first tick.
local crash_site = require("crash-site")
local config = require("config")

local function positions(entities)
  local rows = {}
  for _, entity in pairs(entities) do
    rows[#rows + 1] = {name = entity.name, x = entity.position.x, y = entity.position.y}
  end
  return rows
end

local function dump()
  local surface = game.surfaces.nauvis
  local radius = config.radius
  local spawn = game.forces.player.get_spawn_position(surface)
  surface.request_to_generate_chunks(spawn, math.ceil(radius / 32))
  surface.force_generate_chunk_requests()
  local area = {{spawn.x - radius, spawn.y - radius}, {spawn.x + radius, spawn.y + radius}}

  local resources = {}
  for _, entity in pairs(surface.find_entities_filtered{area = area, type = "resource"}) do
    resources[#resources + 1] = {name = entity.name, x = entity.position.x, y = entity.position.y, amount = entity.amount}
  end
  local rocks = {}
  for _, entity in pairs(surface.find_entities_filtered{area = area, type = "simple-entity"}) do
    if string.find(entity.name, "rock", 1, true) then
      rocks[#rocks + 1] = {name = entity.name, x = entity.position.x, y = entity.position.y}
    end
  end
  local water_tiles = {}
  for _, tile in pairs(surface.find_tiles_filtered{area = area, collision_mask = "water_tile"}) do
    water_tiles[#water_tiles + 1] = {name = tile.name, x = tile.position.x, y = tile.position.y}
  end

  local trees = positions(surface.find_entities_filtered{area = area, type = "tree"})
  local cliffs = positions(surface.find_entities_filtered{area = area, type = "cliff"})

  -- Recreate the freeplay crash site (same call as tastorio-runner and ftg-runner) to record wreck positions & loot.
  local force = game.forces.player
  surface.create_entity{name = "character", force = force,
    position = surface.find_non_colliding_position("character", spawn, 10, 0.5)}
  crash_site.create_crash_site(surface, {-5, -6}, {["firearm-magazine"] = 8}, {["iron-plate"] = 8})
  local crash_site_containers = {}
  for _, entity in pairs(surface.find_entities_filtered{area = {{-60, -60}, {60, 60}}, type = "container"}) do
    local inv = entity.get_inventory(defines.inventory.chest)
    local items = {}
    if inv then
      for _, item in pairs(inv.get_contents()) do
        items[item.name] = (items[item.name] or 0) + item.count
      end
    end
    crash_site_containers[#crash_site_containers + 1] = {
      name = entity.name, x = entity.position.x, y = entity.position.y, items = items,
    }
  end

  local crash_site_debris = {}
  for _, entity in pairs(surface.find_entities_filtered{area = {{-60, -60}, {60, 60}}, type = "simple-entity-with-owner"}) do
    if string.find(entity.name, "crash-site", 1, true) then
      crash_site_debris[#crash_site_debris + 1] = {name = entity.name, x = entity.position.x, y = entity.position.y}
    end
  end

  helpers.write_file("seed-map.json", helpers.table_to_json{
    seed = surface.map_gen_settings.seed,
    map_exchange_string = game.get_map_exchange_string(),
    radius = radius,
    spawn = {x = spawn.x, y = spawn.y},
    resources = resources,
    rocks = rocks,
    trees = trees,
    cliffs = cliffs,
    water_tiles = water_tiles,
    crash_site = crash_site_containers,
    crash_site_debris = crash_site_debris,
  }, false)
end

script.on_event(defines.events.on_tick, function()
  if not storage.dumped then
    storage.dumped = true
    dump()
  end
end)
