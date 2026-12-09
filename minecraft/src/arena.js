// One walled arena with two connected bots that plays matches back to back.
import { Body } from './body.js'
import * as hunt from './hunt.js'
import * as pvp from './pvp.js'
import { mulberry32 } from './tactics.js'

export const MODES = { pvp, hunt }
const FLOOR = -60
const SPACING = 160

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

async function until (condition, what, timeout = 15000) {
  const deadline = Date.now() + timeout
  while (!condition()) {
    if (Date.now() > deadline) throw new Error(`Timed out: ${what}`)
    await sleep(50)
  }
}

export class Arena {
  constructor (server, index, mode) {
    this.server = server
    this.index = index
    this.mode = mode
    this.config = MODES[mode]
    this.x = (index % 6) * SPACING + 0.5
    this.z = Math.floor(index / 6) * SPACING + 0.5
    this.radius = this.config.RADIUS
    this.names = [`a${index}_0`, `a${index}_1`]
  }

  async open () {
    const { command } = this.server
    const [x, z, r] = [Math.floor(this.x), Math.floor(this.z), this.radius + 1]
    command(`forceload add ${x - r} ${z - r} ${x + r} ${z + r}`)
    await sleep(1500)
    command(`fill ${x - r} ${FLOOR} ${z - r} ${x + r} ${FLOOR + 5} ${z + r} barrier outline`)
    command(`fill ${x - r + 1} ${FLOOR} ${z - r + 1} ${x + r - 1} ${FLOOR + 4} ${z + r - 1} air`)
    this.bodies = []
    for (const name of this.names) {
      this.bodies.push(await Body.connect(name, this.server.port))
      command(`gamemode survival ${name}`)
      command(`spawnpoint ${name} ${x} ${FLOOR} ${z}`)
    }
    if (this.mode === 'hunt') {
      command(`team add t${this.index}`)
      command(`team modify t${this.index} friendlyFire false`)
      command(`team join t${this.index} ${this.names[0]}`)
      command(`team join t${this.index} ${this.names[1]}`)
    }
    for (const [i, body] of this.bodies.entries()) this.listen(body, i)
  }

  // The server names the attacker in damage_event, then reports the new health.
  listen (body, index) {
    const client = body.bot._client
    if (index === 0) {
      client.on('damage_event', packet => this.onDamage?.(packet.entityId, packet.sourceCauseId - 1))
      body.bot.on('entityUpdate', entity => this.onUpdate?.(entity))
    }
    body.bot.on('death', () => this.onDeath?.(index))
    body.bot.on('end', reason => { this.lost = `${this.names[index]} disconnected: ${reason}` })
  }

  async reset (flip) {
    const { command } = this.server
    const r = this.radius
    const region = `x=${Math.floor(this.x) - r - 1},y=${FLOOR - 2},z=${Math.floor(this.z) - r - 1},dx=${2 * r + 2},dy=12,dz=${2 * r + 2}`
    command(`kill @e[type=!player,${region}]`)
    await until(() => this.bodies.every(body => body.health > 0 && body.shieldReady), 'respawn and shield cooldown')
    const offset = this.mode === 'pvp' ? 8 : 11
    for (const [i, name] of this.names.entries()) {
      const side = (i === 0) !== flip ? -1 : 1
      const [x, z, yaw] = this.mode === 'pvp'
        ? [this.x + side * offset, this.z, side * 90]
        : [this.x + side * 3, this.z + offset, 180]
      this.bodies[i].goal = { x, z }
      command(`clear ${name}`)
      command(`effect clear ${name}`)
      command(`effect give ${name} instant_health 1 10 true`)
      command(`effect give ${name} saturation 1 20 true`)
      for (const [slot, item, count = 1] of this.config.KIT) {
        const components = item === 'arrow' ? '' : '[unbreakable={}]'
        command(`item replace entity ${name} ${slot} with ${item}${components} ${count}`)
      }
      command(`tp ${name} ${x} ${FLOOR} ${z} ${yaw} 0`)
    }
    if (this.mode === 'hunt') {
      command(`summon iron_golem ${this.x} ${FLOOR} ${this.z - 6} {attributes:[{id:"attack_damage",base:${this.config.GOLEM_ATTACK}}]}`)
      for (let i = 0; i < this.config.PIGS; i++) {
        const angle = 2 * Math.PI * (i + 0.5) / this.config.PIGS
        command(`summon pig ${this.x + 11 * Math.cos(angle)} ${FLOOR} ${this.z + 11 * Math.sin(angle)}`)
      }
    }
    const sword = this.bodies[0].bot.registry.itemsByName.iron_sword.id
    await until(() => this.bodies.every(body => body.health === 20 && body.bot.inventory.slots[36]?.type === sword &&
      Math.hypot(body.position.x - body.goal.x, body.position.z - body.goal.z) < 0.5), 'arena reset')
    await sleep(600)
    for (const body of this.bodies) body.reset()
    // Let attack strength recharge after selecting the sword.
    await sleep(700)
  }

  mobs (body, name) {
    return Object.values(body.bot.entities).filter(entity => entity.name === name && entity.isValid &&
      !this.dead.has(entity.id) && Math.abs(entity.position.x - this.x) <= this.radius + 1 &&
      Math.abs(entity.position.z - this.z) <= this.radius + 1)
  }

  // Play strategies[0] against strategies[1]. swap changes connections; flip changes sides.
  // controllers replaces the named strategies, for scripted checks.
  async play ({ strategies, seed, swap, flip, controllers, limit = this.config.LIMIT_TICKS }) {
    await this.reset(flip)
    const ids = this.bodies.map(body => body.bot.entity.id)
    const player = slot => swap ? 1 - slot : slot // connection slot to strategy index
    const damage = [0, 0]
    const golemDamage = [0, 0]
    const golemDamageTaken = [0, 0]
    const pigs = [0, 0]
    const deaths = [null, null]
    const health = new Map()
    const cause = new Map()
    this.dead = new Set()
    let golemKiller = null
    const starts = this.bodies.map(body => body.tick)
    // Bots stop ticking while they respawn, so time matches with the wall clock.
    const began = Date.now()
    const elapsed = () => Math.round((Date.now() - began) / 50)

    const observer = this.bodies[0]
    const golem = this.mode === 'hunt' ? this.mobs(observer, 'iron_golem')[0] : null
    const pigCount = this.mode === 'hunt' ? this.mobs(observer, 'pig').length : 0
    if (this.mode === 'hunt' && (!golem || pigCount !== this.config.PIGS)) throw new Error('Mobs did not spawn')
    if (golem) health.set(golem.id, 100)

    this.onDamage = (target, source) => cause.set(target, source)
    this.onUpdate = entity => {
      const now = entity.metadata?.[9]
      if (typeof now !== 'number') return
      const before = health.get(entity.id) ?? (entity.name === 'player' ? 20 : entity.name === 'pig' ? 10 : 100)
      if (now === before) return
      health.set(entity.id, now)
      const slot = ids.indexOf(cause.get(entity.id))
      const loss = before - now
      if (slot >= 0 && loss > 0) {
        damage[player(slot)] += loss
        if (entity.id === golem?.id) golemDamage[player(slot)] += loss
      }
      const victim = ids.indexOf(entity.id)
      if (golem && victim >= 0 && loss > 0 && cause.get(entity.id) === golem.id) golemDamageTaken[player(victim)] += loss
      if (now <= 0 && !this.dead.has(entity.id)) {
        this.dead.add(entity.id)
        if (slot >= 0 && entity.name === 'pig') pigs[player(slot)]++
        if (entity.id === golem?.id) golemKiller = slot >= 0 ? player(slot) : null
      }
    }
    this.onDeath = slot => {
      deaths[player(slot)] ??= elapsed()
      this.bodies[slot].halt()
    }

    const world = {
      arena: this,
      golem: () => golem && !this.dead.has(golem.id) ? golem : null,
      golemHealth: () => health.get(golem.id),
      pigs: null,
      partnerEngaged: body => golemDamage[1 - player(this.bodies.indexOf(body))] > 0
    }
    for (const [slot, body] of this.bodies.entries()) {
      const name = strategies[player(slot)]
      const create = controllers?.[player(slot)] ?? this.config.STRATEGIES[name]
      const step = create(mulberry32(seed * 2 + player(slot)))
      if (this.mode === 'pvp') {
        const foe = body.bot.players[this.names[1 - slot]]?.entity
        if (!foe) throw new Error('Opponent not visible')
        body.controller = () => step(body, foe, this)
      } else {
        const view = { ...world, pigs: () => this.mobs(body, 'pig'), golem: () => world.golem() && body.bot.entities[golem.id] }
        body.controller = () => step(body, view)
      }
    }

    const finished = () => this.lost || elapsed() >= limit || (this.mode === 'pvp'
      ? deaths.some(tick => tick !== null)
      : deaths.every(tick => tick !== null) || (this.dead.has(golem.id) && pigs[0] + pigs[1] === pigCount))
    while (!finished()) await sleep(25)
    const ticks = elapsed()
    const seconds = (Date.now() - began) / 1000
    const botTicks = strategies.map((_, i) => this.bodies[player(i)].tick - starts[player(i)])
    // A trade can kill both players within one tick of each other.
    await sleep(150)
    for (const body of this.bodies) body.halt()
    this.onDamage = this.onUpdate = this.onDeath = null
    if (this.lost) throw new Error(this.lost)

    const record = {
      strategies, seed, swap, flip, ticks, botTicks, seconds, deaths, damage,
      swings: strategies.map((_, i) => this.bodies[player(i)].swings),
      shots: strategies.map((_, i) => this.bodies[player(i)].shots)
    }
    if (this.mode === 'pvp') {
      const alive = deaths.map(tick => tick === null)
      return { ...record, score: alive[0] === alive[1] ? 0.5 : Number(alive[0]) }
    }
    return { ...record, golemAttack: this.config.GOLEM_ATTACK, pigs, golemDamage, golemDamageTaken, golemKilled: this.dead.has(golem.id), golemKiller }
  }

  close () {
    for (const body of this.bodies ?? []) body.bot.quit()
  }
}
