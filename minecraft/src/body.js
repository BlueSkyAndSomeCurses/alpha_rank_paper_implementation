// A bot body that limits every strategy to what a vanilla player could do.
import mineflayer from 'mineflayer'
import { VERSION } from './server.js'

export const EYE = 1.62
export const REACH = 3
// Ticks for a full-strength swing: 20 / attack speed (1.6 and 0.9 for iron tools).
const SWING_TICKS = { sword: 12.5, axe: 20 / 0.9 }
export const SLOTS = { sword: 0, axe: 1, bow: 2 }
const DRAW_TICKS = 22
const CONTROLS = ['forward', 'back', 'left', 'right', 'jump', 'sprint', 'sneak']

const clamp = (value, low, high) => Math.max(low, Math.min(high, value))

export class Body {
  static async connect (name, port) {
    const bot = mineflayer.createBot({
      host: '127.0.0.1', port, username: name, auth: 'offline', version: VERSION,
      viewDistance: 'tiny', physicsEnabled: true, checkTimeoutInterval: 120000
    })
    await new Promise((resolve, reject) => {
      bot.once('spawn', resolve)
      bot.once('kicked', reason => reject(new Error(`${name} kicked: ${JSON.stringify(reason)}`)))
      bot.once('error', reject)
    })
    return new Body(bot)
  }

  constructor (bot) {
    this.bot = bot
    this.controller = null
    this.tick = 0
    this.reset()
    // The client packet reports item cooldowns, such as a shield disabled by an axe.
    bot._client.on('set_cooldown', packet => {
      if (String(packet.cooldownGroup ?? '').includes('shield')) this.shieldReadyAt = this.tick + packet.cooldownTicks
    })
    bot.on('physicsTick', () => {
      this.tick++
      if (this.controller) this.controller(this)
    })
  }

  reset () {
    this.using = null
    this.usingSince = 0
    this.lastSwing = this.tick - 100
    this.shieldReadyAt = 0
    this.held = null
    this.swings = 0
    this.shots = 0
    this.select('sword')
  }

  get position () { return this.bot.entity.position }
  get health () { return this.bot.health }
  get onGround () { return this.bot.entity.onGround }
  // The server must have seen a descent before it grants a critical hit, and it
  // processes this tick's attack before this tick's movement.
  get falling () { return !this.bot.entity.onGround && this.bot.entity.velocity.y < -0.2 }
  get shieldReady () { return this.tick >= this.shieldReadyAt }
  get charge () { return clamp((this.tick - this.lastSwing + 0.5) / SWING_TICKS[this.held === 'axe' ? 'axe' : 'sword'], 0, 1) }
  get drawn () { return this.using === 'bow' && this.tick - this.usingSince >= DRAW_TICKS }

  // Distance from the eyes to the nearest point of the target's hitbox, as the server measures reach.
  reachTo (entity) {
    const p = this.position
    const half = entity.width / 2
    const dx = Math.max(0, Math.abs(entity.position.x - p.x) - half)
    const dz = Math.max(0, Math.abs(entity.position.z - p.z) - half)
    const eye = p.y + EYE
    const dy = Math.max(0, entity.position.y - eye, eye - entity.position.y - entity.height)
    return Math.hypot(dx, dy, dz)
  }

  distanceTo (entity) {
    return Math.hypot(entity.position.x - this.position.x, entity.position.z - this.position.z)
  }

  face (entity) {
    const p = this.position
    const dx = entity.position.x - p.x
    const dz = entity.position.z - p.z
    const dy = entity.position.y + entity.height * 0.6 - p.y - EYE
    this.bot.look(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)), true)
  }

  // Aim a full-draw arrow, leading the target by its recent velocity.
  aim (entity, velocity) {
    const p = this.position
    let best = null
    for (let t = 1; t <= 40 && !best; t++) {
      const travel = 3 * (1 - 0.99 ** t) / 0.01
      const dx = entity.position.x + velocity.x * t - p.x
      const dz = entity.position.z + velocity.z * t - p.z
      const flat = Math.hypot(dx, dz)
      if (travel >= flat) {
        // Arrows lose 0.05 blocks/tick of vertical speed and 1% of all speed per tick.
        const drop = 0.05 * (t - (1 - 0.99 ** t) / 0.01) / 0.01
        const dy = entity.position.y + entity.height * 0.6 - p.y - EYE + 0.1 + drop
        best = [Math.atan2(-dx, -dz), Math.atan2(dy, flat)]
      }
    }
    if (best) this.bot.look(best[0], best[1], true)
  }

  select (tool) {
    if (this.held === tool) return
    // Switching away cancels a bow draw without firing.
    if (this.using === 'bow') {
      this.using = null
      this.bot.usingHeldItem = false
    }
    this.stopUsing()
    this.bot.setQuickBarSlot(SLOTS[tool])
    this.held = tool
    this.lastSwing = this.tick + 1 // the server resets attack strength on its next tick
  }

  // item is 'shield' (off hand), 'bow' (main hand), or null.
  use (item) {
    if (item === 'shield' && !this.shieldReady) item = null
    if (this.using === item) return
    this.stopUsing()
    if (!item) return
    if (item === 'bow') this.select('bow')
    this.bot.activateItem(item === 'shield')
    this.using = item
    this.usingSince = this.tick
  }

  stopUsing () {
    if (!this.using) return
    if (this.using === 'bow') this.shots++
    this.bot.deactivateItem()
    this.using = null
  }

  // Move along a horizontal world direction while keeping the current view.
  go (dx, dz, { sprint = true, jump = false } = {}) {
    const length = Math.hypot(dx, dz)
    if (length < 1e-6) return this.move({ jump })
    const yaw = this.bot.entity.yaw
    const ahead = (-Math.sin(yaw) * dx - Math.cos(yaw) * dz) / length
    const right = (Math.cos(yaw) * dx - Math.sin(yaw) * dz) / length
    const forward = ahead > 0.38
    this.move({ forward, back: ahead < -0.38, right: right > 0.38, left: right < -0.38, sprint: sprint && forward, jump })
  }

  move (controls = {}) {
    if (this.using === 'shield' && !this.shieldReady) this.using = null
    const wanted = { ...controls }
    // Vanilla slows players who block or draw. Mineflayer does not, so sneak instead.
    if (this.using) Object.assign(wanted, { sprint: false, sneak: true })
    for (const control of CONTROLS) this.bot.setControlState(control, Boolean(wanted[control]))
  }

  // Swing at a target in reach. Returns whether the attack was sent.
  hit (entity) {
    if (this.using || this.held === 'bow' || this.reachTo(entity) > REACH) return false
    this.bot.attack(entity)
    this.lastSwing = this.tick
    this.swings++
    return true
  }

  halt () {
    this.controller = null
    this.use(null)
    this.bot.clearControlStates()
  }
}
