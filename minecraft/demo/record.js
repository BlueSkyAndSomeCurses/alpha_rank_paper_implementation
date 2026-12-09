// Play each clip's matchup on the real server and save what every entity did, tick by tick.
// Usage: node demo/record.js [clip id ...]
import { mkdirSync, writeFileSync } from 'node:fs'
import { Arena } from '../src/arena.js'
import { startServer } from '../src/server.js'
import { CLIPS } from './clips.js'

const FLOOR = -60
const POST_ROLL = 2500
const round = value => Math.round(value * 1e4) / 1e4

// Listen to an arena without touching how the match is played.
class Recorder {
  constructor (arena) {
    this.arena = arena
    this.tracks = {}
    this.events = []
    this.start = null
    this.ids = arena.bodies.map(body => body.bot.entity.id)
    this.dead = [false, false]
    this.arrows = new Map()
    this.removers = []
    for (const [i, body] of arena.bodies.entries()) {
      let swings = body.swings
      this.on(body.bot, 'physicsTick', () => {
        if (this.start === null && body.controller) this.start = performance.now()
        if (this.start === null || this.dead[i]) return
        if (body.swings > swings) this.event('swing', `player${i}`)
        swings = body.swings
        const { position: p, yaw, pitch } = body.bot.entity
        this.sample(`player${i}`, 'player', p, yaw, pitch, {
          health: body.health, held: body.held, using: body.using, sneak: body.bot.getControlState('sneak'),
          drawn: body.using ? body.tick - body.usingSince : 0
        })
      })
      this.on(body.bot, 'death', () => {
        if (this.start === null || this.dead[i]) return
        this.dead[i] = true
        this.event('death', `player${i}`)
      })
      const client = body.bot._client
      this.on(client, 'damage_event', packet => this.event('damage', this.key(packet.entityId), this.key(packet.sourceCauseId - 1)))
      this.on(client, 'animation', packet => { if (packet.animation === 4) this.event('crit', this.key(packet.entityId)) })
      this.on(client, 'entity_status', packet => {
        const type = { 4: 'attack', 29: 'block', 30: 'disable' }[packet.entityStatus]
        if (type) this.event(type, this.key(packet.entityId))
      })
    }
    this.timer = setInterval(() => this.mobs(), 50)
  }

  on (emitter, name, listener) {
    emitter.on(name, listener)
    this.removers.push(() => emitter.removeListener(name, listener))
  }

  get time () { return Math.round(performance.now() - this.start) }

  key (id) {
    const player = this.ids.indexOf(id)
    return player >= 0 ? `player${player}` : `entity${id}`
  }

  // Both bots receive most packets, so drop the second copy.
  event (type, key, source) {
    if (this.start === null) return
    const event = { t: this.time, type, key, source }
    const copy = this.events.some(e => e.type === type && e.key === key && e.source === source && event.t - e.t < 40)
    if (!copy) this.events.push(event)
  }

  sample (key, type, p, yaw, pitch, state) {
    const track = (this.tracks[key] ??= { type, samples: [] })
    track.samples.push({
      t: this.time, x: round(p.x - this.arena.x), y: round(p.y - FLOOR), z: round(p.z - this.arena.z),
      yaw: round(yaw), pitch: round(pitch), ...state
    })
  }

  mobs () {
    if (this.start === null) return
    const alive = this.dead.findIndex(dead => !dead)
    const { bot } = this.arena.bodies[Math.max(alive, 0)]
    for (const entity of Object.values(bot.entities)) {
      const { x, z } = entity.position
      if (Math.max(Math.abs(x - this.arena.x), Math.abs(z - this.arena.z)) > this.arena.radius + 2) continue
      if (entity.name === 'arrow') this.arrow(entity)
      if (entity.name !== 'iron_golem' && entity.name !== 'pig') continue
      this.sample(`entity${entity.id}`, entity.name, entity.position, entity.yaw, entity.pitch, {
        health: entity.metadata?.[9] ?? (entity.name === 'pig' ? 10 : 100), head: round(entity.headYaw ?? entity.yaw)
      })
    }
  }

  // The server rarely sends arrow positions; clients simulate the flight, so do the same.
  arrow (entity) {
    const { position: p, velocity: v } = entity
    const sent = [p.x, p.y, p.z, v.x, v.y, v.z].join()
    let arrow = this.arrows.get(entity.id)
    if (arrow?.sent !== sent) {
      const { landed = false } = arrow ?? {}
      arrow = { sent, p: p.clone(), v: v.clone(), landed }
      this.arrows.set(entity.id, arrow)
    } else if (!arrow.landed) {
      arrow.p.add(arrow.v)
      arrow.v.scale(0.99)
      arrow.v.y -= 0.05
    }
    if (arrow.p.y <= FLOOR) {
      arrow.p.y = FLOOR
      arrow.landed = true
    }
    const flat = Math.hypot(arrow.v.x, arrow.v.z)
    if (flat > 0.01) arrow.angles = [Math.atan2(-arrow.v.x, -arrow.v.z), Math.atan2(arrow.v.y, flat)]
    this.sample(`entity${entity.id}`, 'arrow', arrow.p, ...(arrow.angles ?? [0, 0]), {})
  }

  stop () {
    clearInterval(this.timer)
    for (const remove of this.removers) remove()
    return { tracks: this.tracks, events: this.events }
  }
}

const wanted = process.argv.slice(2)
const clips = CLIPS.filter(clip => !wanted.length || wanted.includes(clip.id))
mkdirSync('runtime/demo', { recursive: true })
const server = await startServer()
try {
  const arenas = {}
  for (const [index, mode] of ['pvp', 'hunt'].entries()) {
    if (!clips.some(clip => clip.mode === mode)) continue
    arenas[mode] = new Arena(server, index, mode)
    await arenas[mode].open()
  }
  for (const { id, mode, strategies, typical } of clips) {
    const arena = arenas[mode]
    for (let seed = 1000; ; seed++) { // the tournaments used seeds 0 to 39
      if (seed === 1010) throw new Error(`${id}: no typical match in 10 attempts`)
      const recorder = new Recorder(arena)
      const match = await arena.play({ strategies, seed, swap: false, flip: false })
      await new Promise(resolve => setTimeout(resolve, POST_ROLL))
      const trace = recorder.stop()
      const keep = typical(match)
      console.log(`${id} seed ${seed}: ${match.seconds.toFixed(1)} s, ${keep ? 'kept' : 'not typical, retrying'}`)
      if (!keep) continue
      writeFileSync(`runtime/demo/${id}.json`, JSON.stringify({ id, mode, strategies, radius: arena.radius, match, ...trace }))
      break
    }
  }
  for (const arena of Object.values(arenas)) arena.close()
} finally {
  await server.stop()
}
process.exit(0)
