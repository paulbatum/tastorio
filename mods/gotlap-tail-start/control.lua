-- Test-only companion of plans/gotlap-tail.json, run beside the tastorio runner in headless.
-- It stands in for the factory the tail plan would normally follow:
-- * a steel chest at CHEST holding the items the plan takes;
-- * the furnace-trigger techs (steam-power, electronics) researched; the runner's lab mirror fires the third;
-- * every queued lab tech finishes on the next tick.
local CHEST = {4.5, -2.5}
local ITEMS = {
  ["iron-plate"] = 51, ["copper-plate"] = 10, ["lab"] = 1, ["stone"] = 1, ["steel-plate"] = 31,
  ["engine-unit"] = 20, ["electronic-circuit"] = 10,
}

script.on_init(function()
  local surface, force = game.surfaces.nauvis, game.forces.player
  surface.request_to_generate_chunks(CHEST, 1)
  surface.force_generate_chunk_requests()
  local chest = surface.create_entity{name = "steel-chest", position = CHEST, force = force}
  for name, count in pairs(ITEMS) do chest.insert{name = name, count = count} end
  for _, tech in pairs{"steam-power", "electronics"} do force.technologies[tech].researched = true end
end)

script.on_event(defines.events.on_tick, function()
  for _, tech in ipairs(game.forces.player.research_queue) do tech.researched = true end
end)
