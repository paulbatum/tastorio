return {
  GOAL = "",
  -- Finish with reason "goal" when this technology is researched.
  GOAL_TECH = nil,
  -- Finish with reason "goal" when an entity with this name is built.
  GOAL_ENTITY = nil,
  -- Headless only: stop with reason "stall" after this many ticks without progress.
  STALL_TICKS = 600,
  -- Freeplay crash site: the runner recreates it in headless runs; in single player it tells freeplay whether to make one.
  CREATE_CRASH_SITE = true,
}
