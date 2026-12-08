-- Tastorio TAS runner: executes an FTG-format steps.lua (`step[n] = {n, "walk", {x, y}}` ... `{"break"}`).
-- Player mode (single player) drives game.players[1]; headless mode (--benchmark, no players) drives a
-- script-created character. Both are LuaControl, so every step handler is shared.
-- Progress is written as JSON lines to script-output/trace.jsonl.
local crash_site = require("crash-site")
local config = require("variables")
local steps = require("steps")

local STALL_TICKS = config.STALL_TICKS or 600
-- Freeplay's starting items after the crash site takes its ship and debris items back.
local START_ITEMS = {["wood"] = 1, ["pistol"] = 1, ["firearm-magazine"] = 2, ["burner-mining-drill"] = 1, ["stone-furnace"] = 1}
local WALK_THRESHOLD = 0.05
local MINE_REACH_TICKS = 5
local BLOCK_TICKS_PER_STEP = 15
-- DIRECTIONS[dx][dy] for unit steps in x and y (y points south).
local DIRECTIONS = {
  [-1] = {[-1] = defines.direction.northwest, [0] = defines.direction.west, [1] = defines.direction.southwest},
  [0] = {[-1] = defines.direction.north, [1] = defines.direction.south},
  [1] = {[-1] = defines.direction.northeast, [0] = defines.direction.east, [1] = defines.direction.southeast},
}
local EQUIP_SLOTS = {
  ["Armor"] = {defines.inventory.character_armor, 1},
  ["Ammo 1"] = {defines.inventory.character_ammo, 1},
  ["Ammo 2"] = {defines.inventory.character_ammo, 2},
  ["Ammo 3"] = {defines.inventory.character_ammo, 3},
  ["Weapon 1"] = {defines.inventory.character_guns, 1, true},
  ["Weapon 2"] = {defines.inventory.character_guns, 2, true},
  ["Weapon 3"] = {defines.inventory.character_guns, 3, true},
}

-- The few places where a LuaPlayer and a character entity differ.
local function character(c) return c.is_player() and c.character or c end
local function say(message) if storage.mode == "player" then storage.control.print(message) end end

local function emit(event)
  event.tick = game.tick
  helpers.write_file("trace.jsonl", helpers.table_to_json(event) .. "\n", true)
end

local function position(c) return {x = c.position.x, y = c.position.y} end

local function inventory_counts(c)
  local counts = {}
  for _, item in pairs(c.get_main_inventory().get_contents()) do
    counts[item.name] = (counts[item.name] or 0) + item.count
  end
  return counts
end

local function report(severity, index, message)
  local step = steps[index]
  local key = severity .. index .. message
  if storage.reported[key] then return end
  storage.reported[key] = true
  emit{event = severity, step_index = index - 1, task_id = step[1], action = step[2], message = message}
  say(string.format("[%s] step %s %s: %s", severity, tostring(step[1]), step[2], message))
end

local function finish(reason)
  local c = storage.control
  storage.finished = true
  c.walking_state = {walking = false, direction = defines.direction.north}
  emit{event = "complete", reason = reason, position = position(c), inventory = inventory_counts(c)}
  say(string.format("TAS %s at tick %d (%.2f, %.2f)", reason, game.tick, c.position.x, c.position.y))
end

-- Walking: head for storage.destination along the quadrant chosen when the walk started, so the
-- character never oscillates around the target.
local function walk_direction(c)
  local walk = storage.walk
  if not walk then return nil end
  local p = c.position
  local dx = walk.sx * (walk.x - p.x) > WALK_THRESHOLD and walk.sx or 0
  local dy = walk.sy * (walk.y - p.y) > WALK_THRESHOLD and walk.sy or 0
  local direction = DIRECTIONS[dx][dy]
  if not direction then storage.walk = nil end
  return direction
end

local function walking() return storage.walk ~= nil and not storage.walk.towards end

local SPLITTERS = {["splitter"] = true, ["lane-splitter"] = true}
local CRAFTERS = {["assembling-machine"] = true}
local SILOS = {["rocket-silo"] = true}
local TRUNKS = {["car"] = defines.inventory.car_trunk, ["spider-vehicle"] = defines.inventory.car_trunk,
  ["cargo-wagon"] = defines.inventory.cargo_wagon}

-- Select the entity at `pos` and check it is in reach and, if `types` is given, of one of those types.
local function target(c, pos, types)
  c.update_selected_entity(pos)
  local entity = c.selected
  if not entity then return nil, string.format("no entity at (%g, %g)", pos[1], pos[2]) end
  if types and not types[entity.type] then return nil, entity.name .. " does not support this step" end
  if not c.can_reach_entity(entity) then return nil, "cannot reach " .. entity.name end
  return entity
end

local function target_inventory(c, step, slot)
  local entity, message = target(c, step[3])
  if not entity then return nil, message end
  local inventory = entity.get_inventory(slot or defines.inventory.chest)
  if not inventory then return nil, entity.name .. " has no such inventory" end
  return inventory, entity
end

-- Step handlers return "done", "busy" (still working), or nil plus a message (blocked).
local handlers = {}

function handlers.walk(step, state, c)
  if walking() then return "busy" end
  local p, x, y = c.position, step[3][1], step[3][2]
  storage.walk = {x = x, y = y, sx = x >= p.x and 1 or -1, sy = y >= p.y and 1 or -1, towards = step.walk_towards}
  return "done"
end

function handlers.mine(step, state, c)
  if walking() then return "busy" end
  local pos = step[3]
  c.update_selected_entity(pos)
  c.mining_state = {mining = true, position = pos}
  if not state.entity then
    state.entity = c.selected
    if not state.entity then return nil, string.format("nothing to mine at (%g, %g)", pos[1], pos[2]) end
    state.ticks, state.operations, state.quiet = 0, 0, 0
    state.amount = state.entity.type == "resource" and state.entity.amount or nil
  end
  state.ticks = state.ticks + 1
  local entity, mined = state.entity, false
  if not entity.valid then
    mined = true
  elseif state.amount and entity.amount < state.amount then
    state.operations = state.operations + state.amount - entity.amount
    state.amount, mined = entity.amount, true
  end
  local amount_limit = step.amount or (step[4] == 1000 and 1 or nil)
  if not entity.valid or state.ticks >= (step[4] or math.huge) or (amount_limit and state.operations >= amount_limit) then
    c.mining_state = {mining = false}
    return "done"
  end
  state.quiet = (mined or c.character_mining_progress > 0) and 0 or state.quiet + 1
  if state.quiet > MINE_REACH_TICKS then return nil, "cannot mine " .. entity.name end
  return "busy"
end

function handlers.craft(step, state, c)
  local recipe = c.force.recipes[step[4]]
  if not recipe then return nil, "unknown recipe " .. step[4] end
  if not recipe.enabled then return nil, step[4] .. " is not unlocked" end
  if step.cancel then
    while c.crafting_queue_size > 0 do c.cancel_crafting{index = 1, count = 1000000} end
  end
  if step.wait_for and c.crafting_queue_size > 0 then return "busy" end
  local craftable, count = c.get_craftable_count(step[4]), step[3]
  if count < 1 then count = craftable end
  if count < 1 or craftable < count then return nil, "not enough ingredients for " .. step[4] end
  c.begin_crafting{recipe = step[4], count = count}
  return "done"
end

handlers["cancel crafting"] = function(step, state, c)
  for _, queued in pairs(c.crafting_queue or {}) do
    if queued.recipe == step[4] and (step[3] < 1 or queued.count >= step[3]) then
      c.cancel_crafting{index = queued.index, count = step[3] < 1 and queued.count or step[3]}
      return "done"
    end
  end
  return nil, "no queued " .. step[4] .. " to cancel"
end

function handlers.build(step, state, c)
  local item, pos = step[4] == "straight-rail" and "rail" or step[4], step[3]
  if c.get_item_count(item) < 1 then return nil, "no " .. item .. " to build" end
  local prototype = prototypes.item[item]
  if not prototype then return nil, "unknown item " .. item end
  local tile = prototype.place_as_tile_result
  if tile then
    local p = c.position
    if (p.x - pos[1]) ^ 2 + (p.y - pos[2]) ^ 2 > c.build_distance ^ 2 then return nil, "cannot reach tile" end
    c.surface.set_tiles{{name = tile.result.name, position = pos}}
  else
    local entity = prototype.place_result
    if not entity then return nil, item .. " cannot be built" end
    if not c.can_place_entity{name = entity.name, position = pos, direction = step[5]} then
      return nil, "cannot place " .. entity.name
    end
    local built = c.surface.create_entity{name = entity.name, position = pos, direction = step[5], force = c.force,
      player = c.is_player() and c or nil, raise_built = true}
    if not built then return nil, "failed to build " .. entity.name end
    if built.name == config.GOAL_ENTITY then storage.goal_built = true end
  end
  c.remove_item{name = item, count = 1}
  return "done"
end

function handlers.put(step, state, c)
  local inventory, entity = target_inventory(c, step, step[6])
  if not inventory then return nil, entity end
  local item, have, room = step[4], c.get_item_count(step[4]), inventory.get_insertable_count(step[4])
  local count = step[5] < 1 and math.min(have, room) or step[5]
  if count < 1 or have < count then return nil, "not enough " .. item .. " to put" end
  if room < count then return nil, "no room for " .. item .. " in " .. entity.name end
  -- get_insertable_count over-reports (all free crafter slots; iron plates before steel-processing), so a put the game
  -- accepts only in part is reported rather than silently short.
  local inserted = inventory.insert{name = item, count = count}
  if inserted > 0 then c.remove_item{name = item, count = inserted} end
  if inserted < count then
    report("warning", storage.current, string.format("short insert: %d of %d %s into %s", inserted, count, item, entity.name))
  end
  return "done"
end

function handlers.take(step, state, c)
  local inventory, entity = target_inventory(c, step, step[6])
  if not inventory then return nil, entity end
  if step.all then
    local moved = 0
    for _, item in pairs(inventory.get_contents()) do
      local count = c.insert{name = item.name, count = item.count, quality = item.quality}
      if count > 0 then
        inventory.remove{name = item.name, count = count, quality = item.quality}
        moved = moved + count
      end
    end
    if moved < 1 then return nil, "nothing to take from " .. entity.name end
    return "done"
  end
  local item, have = step[4], inventory.get_item_count(step[4])
  local count = step[5] < 1 and have or step[5]
  if count < 1 or have < count then return nil, "not enough " .. item .. " in " .. entity.name end
  if c.get_main_inventory().get_insertable_count(item) < count then return nil, "no room for " .. item end
  c.insert{name = item, count = inventory.remove{name = item, count = count}}
  return "done"
end

function handlers.rotate(step, state, c)
  local entity, message = target(c, step[3])
  if not entity then return nil, message end
  entity.rotate{reverse = step[4] or false}
  return "done"
end

function handlers.recipe(step, state, c)
  local entity, message = target(c, step[3], CRAFTERS)
  if not entity then return nil, message end
  local name = step[4] ~= "none" and step[4] or nil
  if name and not c.force.recipes[name].enabled then return nil, name .. " is not unlocked" end
  if step.wait_for and entity.crafting_progress > 0 then return "busy" end
  -- Changing a recipe hands the machine's contents back. Let queued work finish first so none is cancelled.
  local current = entity.get_recipe()
  if current and current.name ~= name then
    if entity.is_crafting() then return "busy" end
    local input = entity.get_inventory(defines.inventory.crafter_input)
    if input and not input.is_empty() then return nil, "machine still holds ingredients" end
  end
  for _, item in pairs(entity.set_recipe(name)) do
    local inserted = c.insert(item)
    if inserted < item.count then report("warning", storage.current, "recipe change spilled " .. (item.count - inserted) .. " " .. item.name) end
  end
  return "done"
end

function handlers.tech(step, state, c)
  if step.cancel and c.force.current_research then c.force.cancel_current_research() end
  if not c.force.add_research(step[3]) then report("warning", storage.current, "could not queue research " .. step[3]) end
  return "done"
end

function handlers.limit(step, state, c)
  local inventory, entity = target_inventory(c, step, step[5])
  if not inventory then return nil, entity end
  if step[4] < 0 then inventory.set_bar() else inventory.set_bar(step[4] + 1) end
  return "done"
end

function handlers.priority(step, state, c)
  local entity, message = target(c, step[3], SPLITTERS)
  if not entity then return nil, message end
  entity.splitter_input_priority = step[4]
  entity.splitter_output_priority = step[5]
  return "done"
end

function handlers.filter(step, state, c)
  local entity, message = target(c, step[3])
  if not entity then return nil, message end
  local item = step[4] ~= "none" and step[4] or nil
  if SPLITTERS[entity.type] then
    entity.splitter_filter = item
  elseif entity.filter_slot_count > 0 then
    entity.set_filter(step[5], item)
  else
    local inventory = TRUNKS[entity.type] and entity.get_inventory(TRUNKS[entity.type]) or entity.get_output_inventory()
    if not (inventory and inventory.supports_filters()) then return nil, entity.name .. " has no filterable inventory" end
    inventory.set_filter(step[5], item)
  end
  return "done"
end

function handlers.drop(step, state, c)
  local item, pos, p = step[4], step[3], c.position
  if c.get_item_count(item) < 1 then return nil, "no " .. item .. " to drop" end
  if (p.x - pos[1]) ^ 2 + (p.y - pos[2]) ^ 2 > c.drop_item_distance ^ 2 then return nil, "cannot reach drop position" end
  c.surface.spill_item_stack{position = pos, stack = {name = item, count = 1}, allow_belts = true}
  c.remove_item{name = item, count = 1}
  return "done"
end

function handlers.pick(step, state, c)
  storage.pick = storage.pick + (tonumber(step[3]) or 1)
  return "done"
end

function handlers.wait(step, state, c)
  state.left = (state.left or step[3]) - 1
  return state.left <= 0 and "done" or "busy"
end

function handlers.launch(step, state, c)
  local entity, message = target(c, step[3], SILOS)
  if not entity then return nil, message end
  if not entity.launch_rocket() then return nil, "rocket is not ready" end
  return "done"
end

function handlers.enter(step, state, c)
  if storage.drive > 0 then return "busy" end
  local driving = c.driving
  c.driving = not driving
  if c.driving == driving then return nil, "no vehicle to enter" end
  return "done"
end

function handlers.drive(step, state, c)
  if storage.drive > 0 or walking() then return "busy" end
  storage.drive = step[3]
  storage.riding = {acceleration = step[4], direction = step[5]}
  storage.walk = nil
  return "done"
end

function handlers.equip(step, state, c)
  local slot = EQUIP_SLOTS[step[5]]
  if not slot then return nil, "unknown equipment slot " .. tostring(step[5]) end
  local main, stack = c.get_main_inventory(), c.get_inventory(slot[1])[slot[2]]
  local item, amount = step[4], step[3]
  if slot[3] then character(c).selected_gun_index = slot[2] end
  if stack.valid_for_read and (amount < 1 or stack.name ~= item) then
    if main.get_insertable_count(stack.name) < stack.count then return nil, "no room to unequip " .. stack.name end
    main.insert(stack)
    stack.clear()
  end
  if amount < 1 then return "done" end
  local have = stack.valid_for_read and stack.count or 0
  if have < amount then
    if main.get_item_count(item) < amount - have then return nil, "not enough " .. item .. " to equip" end
    local removed = main.remove{name = item, count = amount - have}
    if have == 0 then stack.set_stack{name = item, count = removed} else stack.count = have + removed end
  elseif have > amount then
    main.insert{name = item, count = have - amount}
    stack.count = amount
  end
  return "done"
end

function handlers.shoot(step, state, c)
  state.left = (state.left or tonumber(step[4]) or 1) - 1
  c.update_selected_entity(step[3])
  c.shooting_state = {state = defines.shooting.shooting_selected, position = step[3]}
  return state.left <= 0 and "done" or "busy"
end

function handlers.throw(step, state, c)
  local stack = c.get_main_inventory().find_item_stack(step[4])
  if not stack then return nil, "no " .. step[4] .. " to throw" end
  stack.use_capsule(character(c), step[3])
  return "done"
end

function handlers.speed(step, state, c)
  if storage.mode == "player" then game.speed = step[3] end
  return "done"
end

function handlers.pause(step, state, c)
  if storage.mode == "player" then
    game.tick_paused = true
    say("TAS paused")
  end
  return "done"
end

function handlers.save(step, state, c)
  if storage.mode == "player" then game.auto_save(step[3]) end
  return "done"
end

local function noop() return "done" end
for _, kind in pairs{"never idle", "keep walking", "keep on path", "keep crafting", "send"} do handlers[kind] = noop end

-- Steps that take no game action, so the next step may run in the same tick.
local INSTANT = {walk = true, drive = true, pick = true, speed = true, pause = true, save = true, tech = true,
  ["never idle"] = true, ["keep walking"] = true, ["keep on path"] = true, ["keep crafting"] = true, send = true}

local function run(index, state, c)
  local step = steps[index]
  local handler = handlers[step[2]]
  storage.current = index
  if not handler then
    report("warning", index, "unsupported step")
    return "done"
  end
  local ok, status, message = pcall(handler, step, state, c)
  if not ok then
    report("error", index, status)
    return nil
  end
  return status, message
end

local function completed(index)
  local step = steps[index]
  emit{event = "step", step_index = index - 1, task_id = step[1], action = step[2], position = position(storage.control)}
  storage.progressed = true
end

-- A run of no_order steps: each tick, execute the first of them that can run.
local function run_block(c)
  local block = storage.block
  if not block then
    block = {pending = {}, states = {}, start = game.tick}
    local index = storage.index
    while steps[index] and steps[index].no_order do
      table.insert(block.pending, index)
      index = index + 1
    end
    block.after = index
    block.size = #block.pending
    storage.block = block
  end
  for n, index in ipairs(block.pending) do
    block.states[index] = block.states[index] or {}
    local status = run(index, block.states[index], c)
    if status == "done" then
      completed(index)
      table.remove(block.pending, n)
      break
    elseif status == "busy" then
      storage.progressed = true
    end
  end
  if #block.pending == 0 then
    storage.index, storage.state, storage.block = block.after, {}, nil
  elseif game.tick - block.start > BLOCK_TICKS_PER_STEP * block.size then
    for _, index in pairs(block.pending) do report("error", index, "no_order step never became possible") end
    finish("stall")
  end
end

local function run_steps(c)
  while true do
    local index = storage.index
    local step = steps[index]
    if not step or step[1] == "break" then return end
    if step.no_order then return run_block(c) end
    local status, message = run(index, storage.state, c)
    if status ~= "done" then
      if status == "busy" then
        storage.progressed = true
      elseif message and not walking() then
        report("warning", index, message)
      end
      return
    end
    completed(index)
    storage.index, storage.state = index + 1, {}
    if not INSTANT[step[2]] then return end
  end
end

local function at_end()
  local step = steps[storage.index]
  return (not step or step[1] == "break") and not storage.walk and storage.drive == 0 and storage.pick == 0
end

local function start()
  local surface = game.surfaces.nauvis
  local player = game.players[1]
  local c
  if player then
    storage.mode = "player"
    if player.controller_type == defines.controllers.cutscene then player.exit_cutscene() end
    c = player
  else
    storage.mode = "headless"
    local force = game.forces.player
    local spawn = force.get_spawn_position(surface)
    -- With no player, distant parts of the route need to be generated before the run.
    local radius = 3
    local spawn_chunk_x, spawn_chunk_y = math.floor(spawn.x / 32), math.floor(spawn.y / 32)
    for _, step in ipairs(steps) do
      local pos = step[3]
      if type(pos) == "table" and type(pos[1]) == "number" and type(pos[2]) == "number" then
        radius = math.max(radius, math.abs(math.floor(pos[1] / 32) - spawn_chunk_x),
          math.abs(math.floor(pos[2] / 32) - spawn_chunk_y))
      end
    end
    surface.request_to_generate_chunks(spawn, radius)
    surface.force_generate_chunk_requests()
    c = surface.create_entity{name = "character", force = force,
      position = surface.find_non_colliding_position("character", spawn, 10, 0.5)}
    for name, count in pairs(START_ITEMS) do c.insert{name = name, count = count} end
    if config.CREATE_CRASH_SITE then
      crash_site.create_crash_site(surface, {-5, -6}, {["firearm-magazine"] = 8}, {["iron-plate"] = 8})
    end
  end
  surface.always_day = true
  storage.control = c
  storage.index, storage.state, storage.reported = 1, {}, {}
  storage.drive, storage.pick, storage.idle = 0, 0, 0
  storage.last_position = position(c)
  helpers.write_file("trace.jsonl", "", false)
  emit{event = "start", mode = storage.mode, position = position(c)}
  say("TAS started")
end

script.on_init(function()
  if remote.interfaces["freeplay"] then
    remote.call("freeplay", "set_skip_intro", true)
    remote.call("freeplay", "set_disable_crashsite", not config.CREATE_CRASH_SITE)
  end
end)

script.on_event(defines.events.on_research_finished, function(event)
  if not storage.mode or storage.finished then return end
  emit{event = "research", name = event.research.name}
  say("Researched " .. event.research.name)
  if event.research.name == config.GOAL_TECH then finish("goal") end
end)

script.on_event(defines.events.on_tick, function()
  if not storage.mode then start() end
  if storage.finished then return end
  local c = storage.control
  if not c.valid or not character(c) then return end
  storage.progressed = false
  walk_direction(c)
  run_steps(c)
  if storage.finished then return end
  if storage.goal_built then
    emit{event = "built", name = config.GOAL_ENTITY}
    return finish("goal")
  end

  local direction = walk_direction(c)
  c.walking_state = {walking = direction ~= nil, direction = direction or defines.direction.north}
  if storage.pick > 0 then
    c.picking_state = true
    storage.pick = storage.pick - 1
  end
  if storage.drive > 0 then
    c.riding_state = storage.riding
    storage.drive = storage.drive - 1
  end
  if at_end() then return finish("done") end

  -- In headless mode (no LuaPlayer), hand-crafting does not fire craft-item research triggers (e.g. crafting a lab
  -- for automation-science-pack). Mirror the engine trigger when prerequisites are met and the item is in inventory.
  if storage.mode == "headless" then
    local tech = c.force.technologies["automation-science-pack"]
    if tech and not tech.researched and c.get_item_count("lab") >= 1 then
      local ready = true
      for _, prereq in pairs(tech.prerequisites) do
        if not prereq.researched then ready = false; break end
      end
      if ready then tech.researched = true end
    end
  end

  local p, last = c.position, storage.last_position
  if storage.progressed or p.x ~= last.x or p.y ~= last.y then storage.idle = 0 else storage.idle = storage.idle + 1 end
  storage.last_position = position(c)
  if storage.mode == "headless" and storage.idle >= STALL_TICKS then
    report("error", math.min(storage.index, #steps), string.format("no progress for %d ticks", STALL_TICKS))
    finish("stall")
  end
end)
