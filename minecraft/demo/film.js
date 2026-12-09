// Replay a recorded match in 3D and draw each video frame on a canvas.
import * as THREE from 'three'
import { clamp, createArrow, createGolem, createPig, createPlayer, texture, tint } from './models.js'

const [WIDTH, HEIGHT] = [1920, 1080]
const INTRO = 2.2 // seconds
const OUTRO = 3.5
const COLORS = ['#4aa3ff', '#ffa033']
const FONT = '"Helvetica Neue", Helvetica, Arial, sans-serif'
const REWARD = { golem: 6, death: 3, minDamage: 10 } // as in experiments/minecraft.py
const CREATE = { iron_golem: createGolem, pig: createPig, arrow: createArrow }

const smooth = (values, radius) => values.map((_, i) => {
  const near = values.slice(Math.max(0, i - radius), i + radius + 1)
  return near.reduce((sum, value) => sum + value, 0) / near.length
})
const lerp = (a, b, f) => a + (b - a) * f
const unwrap = angles => {
  let last = angles[0]
  return angles.map(angle => (last += Math.atan2(Math.sin(angle - last), Math.cos(angle - last))))
}
const ease = x => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x) }

function random (seed) { // small deterministic generator for particles
  return () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 }
}

// Smooth network jitter and add the leg movement the game client would compute.
function prepare ({ type, samples }) {
  const radius = type === 'player' ? 1 : type === 'arrow' ? 0 : 3
  const columns = {
    t: smooth(samples.map(s => s.t), Math.min(4, type === 'arrow' ? 0 : 4)),
    yaw: smooth(unwrap(samples.map(s => s.yaw)), radius),
    head: smooth(unwrap(samples.map(s => s.head ?? s.yaw)), radius)
  }
  // Keep the ends of averaged windows in place.
  columns.t[0] = samples[0].t
  for (const axis of ['x', 'y', 'z', 'pitch']) columns[axis] = smooth(samples.map(s => s[axis]), type === 'player' ? 0 : radius)
  let [walk, stride, body] = [0, 0, columns.head[0]]
  const result = samples.map((sample, i) => {
    const moved = i ? Math.hypot(columns.x[i] - columns.x[i - 1], columns.z[i] - columns.z[i - 1]) : 0
    stride += (Math.min(moved * 4, 1) - stride) * 0.4
    walk += stride
    if (type === 'player') body += (columns.head[i] - body) * 0.35
    const row = { ...sample, walk, stride, body: type === 'player' ? body : columns.yaw[i] }
    for (const [name, values] of Object.entries(columns)) row[name] = values[i]
    return row
  })
  for (let i = 1; i < result.length; i++) result[i].t = Math.max(result[i].t, result[i - 1].t + 1)
  return result
}

function at (rows, t) {
  let [low, high] = [0, rows.length - 1]
  if (t <= rows[0].t) return rows[0]
  if (t >= rows[high].t) return rows[high]
  while (high - low > 1) {
    const middle = (low + high) >> 1
    if (rows[middle].t <= t) low = middle
    else high = middle
  }
  const f = (t - rows[low].t) / (rows[high].t - rows[low].t)
  const row = { ...rows[low] }
  for (const name of ['x', 'y', 'z', 'yaw', 'head', 'body', 'pitch', 'walk', 'stride', 'drawn']) {
    if (row[name] !== undefined) row[name] = lerp(row[name], rows[high][name], f)
  }
  if (rows[high].drawn < rows[low].drawn) row.drawn = rows[low].drawn
  return row
}

async function ground (scene, radius) {
  const map = (await texture('block/grass_block_top')).clone()
  map.wrapS = map.wrapT = THREE.RepeatWrapping
  map.repeat.set(400, 400)
  map.generateMipmaps = true
  map.minFilter = THREE.LinearMipmapLinearFilter
  map.anisotropy = 16
  map.needsUpdate = true
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshLambertMaterial({ map, color: '#91bd59' }))
  floor.rotation.x = -Math.PI / 2
  floor.receiveShadow = true
  scene.add(floor)
  // The server's walls are invisible barriers, so mark where they stand.
  const edge = radius + 0.5
  for (const [x, z, w, d] of [[0, edge, 2 * edge, 0.12], [0, -edge, 2 * edge, 0.12], [edge, 0, 0.12, 2 * edge], [-edge, 0, 0.12, 2 * edge]]) {
    const line = new THREE.Mesh(new THREE.BoxGeometry(w, 0.03, d), new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.6 }))
    line.position.set(x, 0.015, z)
    scene.add(line)
  }
}

class Film {
  async open (trace, info) {
    Object.assign(this, { trace, info, speed: info.speed })
    const { match, mode } = trace
    this.end = match.seconds * 1000
    const timeout = match.ticks >= info.limit
    this.last = timeout ? this.end : this.end + 2300
    this.events = trace.events.filter(event => event.t <= this.end + 200)
    this.duration = INTRO + this.end / 1000 / this.speed + OUTRO

    const canvas = new OffscreenCanvas(WIDTH, HEIGHT)
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true })
    this.renderer.setSize(WIDTH, HEIGHT, false)
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFShadowMap
    this.context = document.getElementById('out').getContext('2d')
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color('#a9ccff')
    this.scene.fog = new THREE.Fog('#a9ccff', 45, 150)
    this.camera = new THREE.PerspectiveCamera(42, WIDTH / HEIGHT, 0.1, 400)
    // Move the action down, clear of the panels at the top.
    this.lower = mode === 'hunt' ? 130 : 50
    this.camera.setViewOffset(WIDTH, HEIGHT, 0, -this.lower, WIDTH, HEIGHT)
    this.scene.add(new THREE.HemisphereLight('#ffffff', '#a8b890', 2.1))
    const sun = new THREE.DirectionalLight('#fff4dc', 2.2)
    sun.position.set(14, 30, 9)
    sun.castShadow = true
    sun.shadow.mapSize.set(4096, 4096)
    Object.assign(sun.shadow.camera, { left: -24, right: 24, top: 24, bottom: -24, near: 1, far: 80 })
    sun.shadow.bias = -0.0005
    sun.shadow.normalBias = 0.03
    this.scene.add(sun)
    await ground(this.scene, trace.radius)

    this.entities = []
    for (const [key, track] of Object.entries(trace.tracks)) {
      const player = track.type === 'player' ? Number(key.at(-1)) : null
      const view = player === null ? await CREATE[track.type]() : await createPlayer(player ? 'alex' : 'steve')
      const rows = prepare(track)
      const own = this.events.filter(event => event.key === key)
      let death = own.find(event => event.type === 'death')?.t ?? null
      if (player === null && track.type !== 'arrow') death = track.samples.find(sample => sample.health <= 0)?.t ?? null
      if (death !== null && death > this.end + 200) death = null
      const times = type => own.filter(event => event.type === type).map(event => event.t)
      const entity = { key, type: track.type, player, view, rows, death, hurt: times('damage'), attack: times('attack'), swing: times('swing') }
      this.scene.add(view.root)
      this.entities.push(entity)
    }
    this.entities.sort((a, b) => (a.player ?? 9) - (b.player ?? 9))
    this.players = this.entities.filter(entity => entity.player !== null)
    this.golem = this.entities.find(entity => entity.type === 'iron_golem')
    if (mode === 'hunt') this.creditPigs()
    await this.createParticles()
    this.hearts = {}
    for (const name of ['container', 'full', 'half']) this.hearts[name] = (await texture(`gui/sprites/hud/heart/${name}`)).image
    this.planCamera()
    return this.duration
  }

  // The last player to damage a pig gets it. Check against the official match record.
  creditPigs () {
    this.kills = [[], []]
    for (const pig of this.entities.filter(entity => entity.type === 'pig' && entity.death !== null)) {
      const hits = this.events.filter(event => event.type === 'damage' && event.key === pig.key && event.t <= pig.death + 60)
      const killer = hits.at(-1)?.source
      if (killer?.startsWith('player')) this.kills[Number(killer.at(-1))].push(pig.death)
    }
    const counted = this.kills.map(times => times.length)
    if (String(counted) !== String(this.trace.match.pigs)) throw new Error(`Pig kills differ: ${counted} and ${this.trace.match.pigs}`)
  }

  async createParticles () {
    this.particles = []
    const maps = { crit: await texture('particle/critical_hit'), block: await texture('particle/generic_0'), puff: await texture('particle/generic_5') }
    const add = (t, entity, kind, count, seed) => {
      const rng = random(seed)
      const p = at(entity.rows, t)
      for (let i = 0; i < count; i++) {
        const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: maps[kind], transparent: true, depthWrite: false, color: kind === 'crit' ? '#ffe08a' : '#ffffff' }))
        // Sprites assume flipped textures.
        sprite.material.rotation = Math.PI
        const angle = rng() * 2 * Math.PI
        const wide = kind === 'puff' ? (entity.type === 'iron_golem' ? 1 : 0.5) : 0.35
        this.scene.add(sprite)
        this.particles.push({
          sprite, t, life: kind === 'puff' ? 900 : 500, size: kind === 'puff' ? 0.4 : 0.2,
          from: [p.x + Math.cos(angle) * wide * rng(), p.y + (kind === 'puff' ? 0.2 : 0.8) + rng() * (kind === 'puff' ? entity.view.height * 0.4 : 0.8), p.z + Math.sin(angle) * wide * rng()],
          speed: kind === 'puff' ? [0.4 * Math.cos(angle), 0.8 * rng() + 0.3, 0.4 * Math.sin(angle)] : [2.4 * Math.cos(angle), 2 * rng() + 0.5, 2.4 * Math.sin(angle)],
          fall: kind === 'puff' ? 0 : 6
        })
      }
    }
    for (const [i, event] of this.events.entries()) {
      const entity = this.entities.find(other => other.key === event.key)
      if (entity && event.type === 'crit') add(event.t, entity, 'crit', 14, i + 1)
      if (entity && (event.type === 'block' || event.type === 'disable')) add(event.t, entity, 'block', 8, i + 1)
    }
    for (const [i, entity] of this.entities.entries()) if (entity.death !== null) add(entity.death + 1000, entity, 'puff', 18, i + 500)
  }

  aim ({ x, z, distance, angle }) {
    const rise = this.golem ? 0.42 : 0.3
    this.camera.position.set(x + Math.sin(angle) * Math.cos(rise) * distance, 1 + Math.sin(rise) * distance, z + Math.cos(angle) * Math.cos(rise) * distance)
    this.camera.lookAt(x, 1, z)
    this.camera.updateMatrixWorld()
  }

  // Follow the players and the golem on a smoothed path, far enough away to see them all.
  planCamera () {
    const step = 50
    const count = Math.ceil(this.last / step) + 1
    const focus = Array.from({ length: count }, (_, i) => {
      const actors = [...this.players, ...(this.golem ? [this.golem] : [])]
      const present = actors.filter(entity => entity.death === null || i * step < entity.death + 1200)
      return (present.length ? present : actors).map(entity => ({ ...at(entity.rows, i * step), height: entity.view.height }))
    })
    const middle = axis => focus.map(points => {
      const values = points.map(p => p[axis])
      return (Math.max(...values) + Math.min(...values)) / 2
    })
    // Start hunts from the side, so that the players and the golem are both in view.
    let angle = this.trace.mode === 'pvp' ? 0 : Math.PI / 2 - 0.35
    const angles = focus.map(([a, b]) => {
      if (this.trace.mode === 'hunt') return (angle -= 0.004)
      // View duels from the side, whichever side is closer to the current view.
      if (b && Math.hypot(b.x - a.x, b.z - a.z) > 1) {
        angle += 0.1 * Math.atan(Math.tan(Math.atan2(b.x - a.x, b.z - a.z) - Math.PI / 2 - angle))
      }
      return angle
    })
    const radius = Math.round(700 * Math.sqrt(this.speed) / step)
    const soft = values => {
      const padded = [...Array(2 * radius).fill(values[0]), ...values, ...Array(2 * radius).fill(values.at(-1))]
      return smooth(smooth(padded, radius), radius).slice(2 * radius, 2 * radius + count)
    }
    this.path = { step, x: soft(middle('x')), z: soft(middle('z')), angle: soft(angles) }
    const top = this.golem ? 260 : 215
    const fits = points => points.every(({ x, y, z, height }) => [y, y + height + 0.5].every(level => {
      const p = new THREE.Vector3(x, level, z).project(this.camera)
      const pixel = (1 - p.y) / 2 * HEIGHT
      return Math.abs(p.x) < 0.88 && pixel > top && pixel < HEIGHT - 60
    }))
    const needed = focus.map((points, i) => {
      let distance = this.golem ? 10 : 7
      const place = () => this.aim({ x: this.path.x[i], z: this.path.z[i], angle: this.path.angle[i], distance })
      for (place(); distance < 45 && !fits(points); place()) distance += 0.5
      return distance
    })
    // Take the largest distance nearby, so that smoothing never moves the camera too close.
    this.path.distance = soft(needed.map((_, i) => Math.max(...needed.slice(Math.max(0, i - 2 * radius), i + 2 * radius + 1))))
  }

  render (seconds) {
    const t = clamp((seconds - INTRO) * this.speed * 1000, 0, this.last)
    const now = {}
    for (const entity of this.entities) now[entity.key] = this.place(entity, t)
    for (const { sprite, t: start, life, size, from, speed, fall } of this.particles) {
      const age = (t - start) / 1000
      sprite.visible = age >= 0 && age * 1000 < life
      if (!sprite.visible) continue
      sprite.position.set(from[0] + speed[0] * age, Math.max(0.05, from[1] + speed[1] * age - fall * age * age / 2), from[2] + speed[2] * age)
      sprite.material.opacity = (life > 500 ? 0.7 : 1) * (1 - (age * 1000 / life) ** 2)
      sprite.scale.setScalar(size)
    }
    const index = clamp(t / this.path.step, 0, this.path.x.length - 1)
    const [low, high] = [Math.floor(index), Math.min(Math.ceil(index), this.path.x.length - 1)]
    const view = Object.fromEntries(['x', 'z', 'distance', 'angle'].map(name => [name, lerp(this.path[name][low], this.path[name][high], index - low)]))
    view.distance *= 1 + 0.2 * (1 - ease(seconds / INTRO))
    this.aim(view)
    this.renderer.render(this.scene, this.camera)
    this.context.drawImage(this.renderer.domElement, 0, 0)
    this.overlay(seconds, t, now)
  }

  place (entity, t) {
    const { view, rows, death } = entity
    const row = at(rows, death === null ? t : Math.min(t, death))
    const gone = entity.type === 'arrow' ? t < rows[0].t || t > rows.at(-1).t : death !== null && t > death + 1000
    view.root.visible = !gone
    const since = times => Math.min(...times.filter(time => time <= t).map(time => t - time), Infinity)
    view.root.position.set(row.x, row.y - (row.sneak ? 0.125 : 0), row.z)
    if (entity.type === 'arrow') {
      view.root.rotation.y = row.yaw
      view.pose(row)
      return row
    }
    const fallen = death !== null && t > death ? Math.min(1, Math.sqrt((t - death) / 1000 * 1.6)) : 0
    view.root.rotation.set(0, row.body, fallen * Math.PI / 2)
    const swing = since(entity.swing) / 300
    const attack = 10 - since(entity.attack) / 50
    view.pose({ ...row, turn: clamp(row.head - row.body, -1.3, 1.3), swing: swing < 1 ? swing : 0, attack: Math.max(0, attack), age: t / 50 })
    tint(view, since(entity.hurt) < 500 || fallen ? 1 : 0)
    return { ...row, health: death !== null && t >= death ? 0 : row.health, gone }
  }

  reward (player, t) {
    const { match } = this.trace
    const pigs = this.kills[player].filter(time => time <= t).length
    const golem = this.golem.death !== null && t >= this.golem.death && match.golemDamage[player] >= REWARD.minDamage ? REWARD.golem : 0
    const death = this.players[player].death !== null && t >= this.players[player].death ? -REWARD.death : 0
    return { pigs, golem, death, total: pigs + golem + death }
  }

  text (value, x, y, { size = 30, weight = 500, color = '#fff', align = 'left', alpha = 1 } = {}) {
    const c = this.context
    c.save()
    c.globalAlpha *= alpha
    c.font = `${weight} ${size}px ${FONT}`
    c.textAlign = align
    c.textBaseline = 'alphabetic'
    c.fillStyle = color
    c.fillText(value, x, y)
    const { width } = c.measureText(value)
    c.restore()
    return width
  }

  panel (x, y, w, h, { radius = 14, color = 'rgba(14, 20, 30, 0.78)' } = {}) {
    const c = this.context
    c.fillStyle = color
    c.beginPath()
    c.roundRect(x, y, w, h, radius)
    c.fill()
  }

  overlay (seconds, t, now) {
    const c = this.context
    const { strategies, mode, match } = this.trace
    const tags = []
    for (const entity of this.players) {
      const row = now[entity.key]
      if (row.gone) continue
      const p = new THREE.Vector3(row.x, row.y + 2.35, row.z).project(this.camera)
      c.font = `700 28px ${FONT}`
      tags.push({ player: entity.player, x: (p.x + 1) / 2 * WIDTH, y: (1 - p.y) / 2 * HEIGHT, w: c.measureText(strategies[entity.player]).width + 28 })
    }
    if (tags.length === 2) {
      // Slide overlapping tags apart sideways, gradually as the players get closer.
      const [a, b] = tags
      const near = 1 - ease((Math.abs(a.y - b.y) - 30) / 60)
      const push = Math.max(0, (a.w + b.w) / 2 + 10 - Math.abs(a.x - b.x)) / 2 * near
      this.side = Math.abs(a.x - b.x) > 40 || !this.side ? Math.sign(a.x - b.x) || 1 : this.side
      const cross = Math.sign(a.x - b.x) === this.side ? 0 : Math.abs(a.x - b.x)
      a.x += this.side * (push + cross)
      b.x -= this.side * (push + cross)
    }
    for (const { player, x, y, w } of tags) {
      this.panel(x - w / 2, y - 34, w, 42, { radius: 8, color: 'rgba(14, 20, 30, 0.7)' })
      this.text(strategies[player], x, y - 4, { size: 28, weight: 700, color: COLORS[player], align: 'center' })
    }

    const [w, h] = [520, mode === 'hunt' ? 206 : 158]
    for (const { key, player } of this.players) {
      const x = player ? WIDTH - 48 - w : 48
      this.panel(x, 44, w, h)
      c.fillStyle = COLORS[player]
      c.beginPath()
      c.roundRect(x, 44, 8, h, [14, 0, 0, 14])
      c.fill()
      this.text(strategies[player], x + 30, 92, { size: 42, weight: 700, color: COLORS[player] })
      this.text(this.info.tactics[player], x + 30, 128, { size: 25, color: '#dfe5ee' })
      c.imageSmoothingEnabled = false
      const health = Math.ceil(now[key].health)
      for (let i = 0; i < 10; i++) {
        const spot = [x + 30 + i * 37, 146, 36, 36]
        c.drawImage(this.hearts.container, ...spot)
        if (health >= 2 * i + 2) c.drawImage(this.hearts.full, ...spot)
        else if (health === 2 * i + 1) c.drawImage(this.hearts.half, ...spot)
      }
      c.imageSmoothingEnabled = true
      if (mode === 'hunt') {
        const reward = this.reward(player, t)
        const parts = [`${reward.pigs} ${reward.pigs === 1 ? 'pig' : 'pigs'}`]
        if (reward.golem) parts.push(`golem +${reward.golem}`)
        if (reward.death) parts.push(`died −${REWARD.death}`)
        this.text(parts.join('  ·  '), x + 30, 226, { size: 25, color: '#dfe5ee' })
        this.text(`Reward ${String(reward.total).replace('-', '−')}`, x + w - 24, 226, { size: 27, weight: 700, align: 'right' })
      }
    }

    const clock = Math.min(t, this.end) / 1000
    this.panel(WIDTH / 2 - 85, 44, 170, 58)
    this.text(`${clock.toFixed(1)} s`, WIDTH / 2, 85, { size: 34, weight: 700, align: 'center' })
    if (this.golem) {
      const health = Math.max(0, now[this.golem.key].health)
      this.panel(WIDTH / 2 - 230, 116, 460, 76)
      this.text('Iron golem', WIDTH / 2 - 208, 148, { size: 25, weight: 600 })
      this.text(`${Math.ceil(health)} / 100`, WIDTH / 2 + 208, 148, { size: 25, weight: 600, align: 'right' })
      this.panel(WIDTH / 2 - 208, 162, 416, 14, { radius: 7, color: 'rgba(255, 255, 255, 0.2)' })
      if (health > 0) this.panel(WIDTH / 2 - 208, 162, 4.16 * health, 14, { radius: 7, color: '#e8e2d4' })
    }
    const speed = { 0.5: 'Half speed' }[this.speed] ?? (this.speed === 1 ? null : `${this.speed}× speed`)
    if (speed) {
      this.panel(WIDTH - 48 - 170, HEIGHT - 92, 170, 48, { radius: 10 })
      this.text(speed, WIDTH - 48 - 85, HEIGHT - 60, { size: 25, weight: 600, align: 'center' })
    }

    const intro = 1 - ease((seconds - INTRO + 0.4) / 0.4)
    const outro = ease((seconds - (this.duration - OUTRO) - 0.5) / 0.4)
    if (intro > 0) this.card(this.info.title, this.info.subtitle, intro)
    if (outro > 0) this.card(this.info.result, this.info.tournament, outro)
  }

  card (title, subtitle, alpha) {
    const c = this.context
    c.save()
    c.globalAlpha = alpha
    c.font = `700 60px ${FONT}`
    const first = c.measureText(title).width
    c.font = `500 34px ${FONT}`
    const w = Math.max(first, c.measureText(subtitle).width) + 120
    this.panel(WIDTH / 2 - w / 2, HEIGHT - 250, w, 170, { radius: 18, color: 'rgba(14, 20, 30, 0.86)' })
    this.text(title, WIDTH / 2, HEIGHT - 170, { size: 60, weight: 700, align: 'center' })
    this.text(subtitle, WIDTH / 2, HEIGHT - 112, { size: 34, align: 'center', color: '#dfe5ee' })
    c.restore()
  }
}

let film
window.openFilm = async (trace, info) => { film = new Film(); return film.open(trace, info) }
window.drawFrame = seconds => {
  film.render(seconds)
  return document.getElementById('out').toDataURL('image/jpeg', 0.95).split(',')[1]
}
