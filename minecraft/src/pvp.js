// PvP duel: identical kits, different tactics. Payoff is the match result.
import {
  Tracker, arrows, chase, chaseAndHit, isBlocking, isDrawing, retreat, shoot, towards
} from './tactics.js'

export const KIT = [
  ['hotbar.0', 'iron_sword'], ['hotbar.1', 'iron_axe'], ['hotbar.2', 'bow'], ['inventory.0', 'arrow', 16],
  ['weapon.offhand', 'shield'], ['armor.head', 'iron_helmet'], ['armor.chest', 'iron_chestplate'],
  ['armor.legs', 'iron_leggings'], ['armor.feet', 'iron_boots']
]
export const RADIUS = 12
export const LIMIT_TICKS = 60 * 20

// Keep the shield up, dropping it only to land a fully charged hit.
function createGuard () {
  let arrowUntil = 0
  return (body, foe) => {
    // An arrow stays in flight after the opponent stops drawing.
    if (isDrawing(foe)) arrowUntil = body.tick + 12
    body.select('sword')
    chase(body, foe)
    if (body.charge >= 1 && body.reachTo(foe) < 3) {
      body.use(null)
      body.hit(foe)
    } else if (body.distanceTo(foe) < 5 || body.tick < arrowUntil) {
      body.use('shield')
    } else {
      body.use(null)
    }
  }
}

function jumpCrit (body, foe) {
  body.use(null)
  body.select('sword')
  body.face(foe)
  const close = body.reachTo(foe) < 4
  // Critical hits need a fall and no sprint.
  if (body.reachTo(foe) > 1.5) body.go(...towards(body, foe), { sprint: !close, jump: close && body.charge > 0.5 })
  else body.move({ jump: body.charge > 0.5 })
  if (body.charge >= 1 && body.falling) body.hit(foe)
}

function kite (body, foe, arena, velocity) {
  const distance = body.distanceTo(foe)
  if (arrows(body) === 0 && body.using !== 'bow') return chaseAndHit(body, foe)
  if (distance < 3.5 && body.using !== 'bow') {
    // Cornered: trade a hit, then keep moving.
    if (body.charge >= 1 && body.held === 'sword' && body.reachTo(foe) < 3) {
      body.face(foe)
      body.hit(foe)
    }
    body.select('sword')
    return retreat(body, foe, arena)
  }
  if (distance < 7 && body.using !== 'bow') return retreat(body, foe, arena)
  shoot(body, foe, velocity)
  retreat(body, foe, arena, { look: false })
}

export const STRATEGIES = {
  // Baseline: wander and swing at random.
  random: rng => {
    let heading = 0
    return (body, foe) => {
      body.use(null)
      if (rng() < 0.05) heading = rng() * 2 * Math.PI
      body.face(foe)
      body.go(Math.cos(heading), Math.sin(heading))
      if (rng() < 0.1) body.hit(foe)
    }
  },
  // Sprint in and click as fast as possible, ignoring attack cooldown.
  spammer: () => (body, foe) => chaseAndHit(body, foe, { charge: 0.1 }),
  // Sprint in and swing only at full strength.
  rusher: () => (body, foe) => chaseAndHit(body, foe),
  // Jump to land critical hits.
  critter: () => jumpCrit,
  // Slow, heavy hits that disable shields.
  axer: () => (body, foe) => chaseAndHit(body, foe, { tool: 'axe' }),
  // Keep away and shoot; fight with the sword once out of arrows.
  archer: () => {
    const tracker = new Tracker()
    return (body, foe, arena) => kite(body, foe, arena, tracker.update(foe))
  },
  // Hide behind the shield between hits.
  guard: createGuard,
  // Read the opponent: axe against shields, shield against bows, otherwise critical hits.
  adaptive: () => {
    let blockedUntil = 0
    let arrowUntil = 0
    const guard = createGuard()
    return (body, foe) => {
      if (isBlocking(foe)) blockedUntil = body.tick + 30
      if (isDrawing(foe)) arrowUntil = body.tick + 12
      if (body.tick < arrowUntil && body.distanceTo(foe) > 4) return guard(body, foe)
      if (body.tick < blockedUntil) return chaseAndHit(body, foe, { tool: 'axe' })
      return jumpCrit(body, foe)
    }
  }
}
