-- Drives a script-created character (no player) through walking, crafting, and mining,
-- then writes what happened to script-output/character-probe.json.
local WALK_TICKS = 60
local END_TICK = 400

script.on_event(defines.events.on_tick, function(event)
  local surface = game.surfaces.nauvis
  if not storage.character then
    surface.request_to_generate_chunks({0, 0}, 4)
    surface.force_generate_chunk_requests()
    local character = surface.create_entity{name = "character", position = surface.find_non_colliding_position("character", {0, 0}, 10, 0.5), force = "player"}
    character.insert{name = "iron-plate", count = 10}
    storage.character = character
    storage.result = {
      players = #game.players,
      inventory_size = #character.get_main_inventory(),
      crafts_queued = character.begin_crafting{recipe = "iron-gear-wheel", count = 2},
    }
    storage.start = character.position
    character.walking_state = {walking = true, direction = defines.direction.east}
    storage.walk_end = event.tick + WALK_TICKS
    return
  end
  local character, result = storage.character, storage.result
  if event.tick == storage.walk_end then
    character.walking_state = {walking = false, direction = defines.direction.east}
    result.walked_x = character.position.x - storage.start.x
    result.walked_y = character.position.y - storage.start.y
    local ore = surface.find_entities_filtered{position = character.position, radius = 128, name = "iron-ore", limit = 1}[1]
    character.teleport(surface.find_non_colliding_position("character", ore.position, 5, 0.5))
    result.can_reach_ore = character.can_reach_entity(ore)
    -- Mining acts on the selected entity; without update_selected_entity, mining_state resets to false.
    character.update_selected_entity(ore.position)
    result.selected = character.selected and character.selected.name
    character.mining_state = {mining = true, position = ore.position}
  elseif event.tick == END_TICK then
    local inventory = character.get_main_inventory()
    result.gears = inventory.get_item_count("iron-gear-wheel")
    result.iron_ore = inventory.get_item_count("iron-ore")
    result.still_mining = character.mining_state.mining
    helpers.write_file("character-probe.json", helpers.table_to_json(result), false)
  end
end)
