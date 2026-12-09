// Movement and combat primitives shared by the PvP and hunt strategies.
export function mulberry32 (seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

// Track a target's velocity, because the protocol does not report it for players.
export class Tracker {
  constructor () { this.last = null; this.velocity = { x: 0, z: 0 } }
  update (entity) {
    if (this.last && this.last.id === entity.id) {
      this.velocity.x += 0.3 * (entity.position.x - this.last.x - this.velocity.x)
      this.velocity.z += 0.3 * (entity.position.z - this.last.z - this.velocity.z)
    } else {
      this.velocity = { x: 0, z: 0 }
    }
    this.last = { id: entity.id, x: entity.position.x, z: entity.position.z }
    return this.velocity
  }
}

export const towards = (body, entity) => [entity.position.x - body.position.x, entity.position.z - body.position.z]

// Run to a target and stop just inside reach.
export function chase (body, target, options) {
  body.face(target)
  if (body.reachTo(target) > 1.5) body.go(...towards(body, target), options)
  else body.move({ jump: options?.jump })
}

export function chaseAndHit (body, target, { tool = 'sword', charge = 1 } = {}) {
  body.use(null)
  body.select(tool)
  chase(body, target)
  if (body.charge >= charge) body.hit(target)
}

// Move away from a threat, bending towards the arena center near walls.
export function retreat (body, threat, arena, { look = true } = {}) {
  let [dx, dz] = towards(body, threat)
  const length = Math.hypot(dx, dz) || 1
  dx /= -length
  dz /= -length
  const cx = body.position.x - arena.x
  const cz = body.position.z - arena.z
  const margin = arena.radius - 4
  const pull = Math.max(0, Math.max(Math.abs(cx), Math.abs(cz)) - margin) / 2
  if (pull > 0) {
    // Slide sideways around the threat instead of backing into a corner.
    const turn = dx * -cz + dz * cx > 0 ? 1 : -1
    const radius = Math.hypot(cx, cz) || 1
    dx += pull * (-cx / radius + turn * -cz / radius)
    dz += pull * (-cz / radius + turn * cx / radius)
  }
  if (look) body.bot.look(Math.atan2(-dx, -dz), 0, true)
  body.go(dx, dz)
}

// Draw, hold aim, and release at full power.
export function shoot (body, target, velocity) {
  body.use('bow')
  body.aim(target, velocity)
  if (body.drawn) body.stopUsing()
}

export const arrows = body => body.bot.inventory.count(body.bot.registry.itemsByName.arrow.id, null)

// Living-entity flags: bit 0 is "using an item", bit 1 selects the off hand.
export const isBlocking = entity => (entity.metadata[8] & 3) === 3
export const isDrawing = entity => (entity.metadata[8] & 3) === 1
