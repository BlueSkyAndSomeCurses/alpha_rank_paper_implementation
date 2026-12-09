// Minecraft entity models, built from the game's textures. Sizes, pivots, and poses follow
// the vanilla models: units are pixels, y points down, and -z is the front.
import * as THREE from 'three'

const TEXTURES = '/runtime/client/assets/minecraft/textures/'
const cache = new Map()
const loader = new THREE.TextureLoader()

export function texture (name) {
  if (!cache.has(name)) {
    cache.set(name, loader.loadAsync(`${TEXTURES}${name}.png`).then(map => {
      map.magFilter = map.minFilter = THREE.NearestFilter
      map.generateMipmaps = false
      map.flipY = false
      map.colorSpace = THREE.SRGBColorSpace
      return map
    }))
  }
  return cache.get(name)
}

const material = async (name, extra) => new THREE.MeshLambertMaterial({
  map: await texture(name), alphaTest: 0.1, side: THREE.DoubleSide, ...extra
})

function quads (faces) {
  const position = []
  const normal = []
  const uv = []
  for (const { points, coords, n } of faces) {
    const [a, b, c] = points.map(p => new THREE.Vector3(...p))
    const outward = b.clone().sub(a).cross(c.clone().sub(a)).dot(new THREE.Vector3(...n)) > 0
    for (const i of outward ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]) {
      position.push(...points[i])
      uv.push(...coords[i])
      normal.push(...n)
    }
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3))
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3))
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
  return geometry
}

// One textured box, unwrapped the way Minecraft does it.
function box ([u, v], [x, y, z], [w, h, d], [tw, th], { grow = 0, mirror = false } = {}) {
  let [x0, x1] = [x - grow, x + w + grow]
  const [y0, y1, z0, z1] = [y - grow, y + h + grow, z - grow, z + d + grow]
  if (mirror) [x0, x1] = [x1, x0]
  const s = mirror ? -1 : 1
  const face = (points, u0, v0, u1, v1, n) => ({
    points, n, coords: [[u1, v0], [u0, v0], [u0, v1], [u1, v1]].map(([a, b]) => [a / tw, b / th])
  })
  const [a, b, c, e] = [u + d, u + d + w, v + d, v + d + h]
  return quads([
    face([[x1, y0, z1], [x0, y0, z1], [x0, y0, z0], [x1, y0, z0]], a, v, b, c, [0, -1, 0]),
    face([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], b, c, b + w, v, [0, 1, 0]),
    face([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], u, c, a, e, [-s, 0, 0]),
    face([[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], a, c, b, e, [0, 0, -1]),
    face([[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], b, c, b + d, e, [s, 0, 0]),
    face([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], b + d, c, b + d + w, e, [0, 0, 1])
  ])
}

const mesh = (geometry, surface) => {
  const result = new THREE.Mesh(geometry, surface)
  result.castShadow = result.receiveShadow = true
  return result
}

function part (parent, x, y, z) {
  const group = new THREE.Group()
  group.position.set(x, y, z)
  group.rotation.order = 'ZYX'
  parent.add(group)
  return group
}

// root stands on the ground in world units; model holds vanilla pixel coordinates.
function skeleton (scale = 1) {
  const root = new THREE.Group()
  root.rotation.order = 'YXZ'
  const model = new THREE.Group()
  model.scale.set(-scale / 16, -scale / 16, scale / 16)
  model.position.y = 1.501 * scale
  root.add(model)
  return { root, model }
}

// Extrude a 16x16 item sprite into a one-pixel-thick shape centered on the origin.
async function sprite (name) {
  const map = await texture(`item/${name}`)
  const canvas = new OffscreenCanvas(16, 16)
  const context = canvas.getContext('2d')
  context.drawImage(map.image, 0, 0)
  const { data } = context.getImageData(0, 0, 16, 16)
  const solid = (x, y) => x >= 0 && y >= 0 && x < 16 && y < 16 && data[(y * 16 + x) * 4 + 3] > 25
  const faces = []
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      if (!solid(x, y)) continue
      const [x0, x1, y0, y1, z] = [x - 8, x - 7, 8 - y, 7 - y, 0.5]
      const coords = Array(4).fill([(x + 0.5) / 16, (y + 0.5) / 16])
      const add = (n, ...points) => faces.push({ points, coords, n })
      add([0, 0, 1], [x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z])
      add([0, 0, -1], [x0, y0, -z], [x1, y0, -z], [x1, y1, -z], [x0, y1, -z])
      if (!solid(x - 1, y)) add([-1, 0, 0], [x0, y0, z], [x0, y0, -z], [x0, y1, -z], [x0, y1, z])
      if (!solid(x + 1, y)) add([1, 0, 0], [x1, y0, z], [x1, y0, -z], [x1, y1, -z], [x1, y1, z])
      if (!solid(x, y - 1)) add([0, 1, 0], [x0, y0, z], [x1, y0, z], [x1, y0, -z], [x0, y0, -z])
      if (!solid(x, y + 1)) add([0, -1, 0], [x0, y1, z], [x1, y1, z], [x1, y1, -z], [x0, y1, -z])
    }
  }
  return mesh(quads(faces), await material(`item/${name}`))
}

// Attach an item to an arm with the display transform from the game's item model files.
function hold (arm, item, { rotation, translation, scale }, left = false) {
  const hand = new THREE.Group()
  hand.rotation.set(-Math.PI / 2, Math.PI, 0)
  arm.add(hand)
  const side = left ? -1 : 1
  const display = new THREE.Group()
  display.position.set(side * (1 + translation[0]), 2 + translation[1], -10 + translation[2])
  display.rotation.set(...rotation.map((angle, axis) => THREE.MathUtils.degToRad(angle) * (axis ? side : 1)))
  display.scale.setScalar(scale)
  display.add(item)
  hand.add(display)
  hand.visible = false
  return hand
}

const HANDHELD = { rotation: [0, -90, 55], translation: [0, 4, 0.5], scale: 0.85 }
const BOW = { rotation: [-80, 260, -40], translation: [-1, -2, 2.5], scale: 0.9 }
const SHIELD = { rotation: [0, 90, 0], translation: [10, 6, 12], scale: 1 }
const SHIELD_UP = { rotation: [45, 155, 0], translation: [11.51, 7, 2.5], scale: 1 }

async function shield () {
  const surface = await material('entity/shield_base_nopattern')
  const group = new THREE.Group()
  // Item models are anchored at a corner, and the shield is flipped when drawn.
  const inner = new THREE.Group()
  inner.position.set(-8, -8, -8)
  inner.rotation.x = Math.PI
  inner.add(mesh(box([0, 0], [-6, -11, -2], [12, 22, 1], [64, 64]), surface))
  inner.add(mesh(box([26, 0], [-1, -3, -1], [2, 6, 6], [64, 64]), surface))
  group.add(inner)
  return group
}

const { cos, sin, sqrt, PI, min, max, abs } = Math

export async function createPlayer (skin) {
  const { root, model } = skeleton(0.9375)
  const surface = await material(`entity/player/wide/${skin}`)
  const armor = await material('entity/equipment/humanoid/iron')
  const leggings = await material('entity/equipment/humanoid_leggings/iron')
  const size = [64, 64]
  const half = [64, 32]
  const head = part(model, 0, 0, 0)
  const body = part(model, 0, 0, 0)
  const arms = [part(model, -5, 2, 0), part(model, 5, 2, 0)]
  const legs = [part(model, -1.9, 12, 0), part(model, 1.9, 12, 0)]
  const add = (to, surface, ...args) => to.add(mesh(box(...args), surface))
  add(head, surface, [0, 0], [-4, -8, -4], [8, 8, 8], size)
  add(head, surface, [32, 0], [-4, -8, -4], [8, 8, 8], size, { grow: 0.5 })
  add(head, armor, [0, 0], [-4, -8, -4], [8, 8, 8], half, { grow: 1 })
  add(body, surface, [16, 16], [-4, 0, -2], [8, 12, 4], size)
  add(body, armor, [16, 16], [-4, 0, -2], [8, 12, 4], half, { grow: 1 })
  add(body, leggings, [16, 16], [-4, 0, -2], [8, 12, 4], half, { grow: 0.5 })
  for (const [i, arm] of arms.entries()) {
    const corner = [i ? -1 : -3, -2, -2]
    add(arm, surface, i ? [32, 48] : [40, 16], corner, [4, 12, 4], size)
    add(arm, armor, [40, 16], corner, [4, 12, 4], half, { grow: 1, mirror: i === 1 })
  }
  for (const [i, leg] of legs.entries()) {
    add(leg, surface, i ? [16, 48] : [0, 16], [-2, 0, -2], [4, 12, 4], size)
    add(leg, leggings, [0, 16], [-2, 0, -2], [4, 12, 4], half, { grow: 0.5, mirror: i === 1 })
    add(leg, armor, [0, 16], [-2, 0, -2], [4, 12, 4], half, { grow: 1, mirror: i === 1 })
  }
  const items = { sword: hold(arms[0], await sprite('iron_sword'), HANDHELD), axe: hold(arms[0], await sprite('iron_axe'), HANDHELD) }
  for (const name of ['bow', 'bow_pulling_0', 'bow_pulling_1', 'bow_pulling_2']) items[name] = hold(arms[0], await sprite(name), BOW)
  const shields = [hold(arms[1], await shield(), SHIELD, true), hold(arms[1], await shield(), SHIELD_UP, true)]

  // swing runs from 0 to 1 during an attack; walk and stride describe leg movement.
  function pose ({ pitch, turn, walk, stride, swing, held, using, drawn, sneak, age }) {
    const blocking = using === 'shield'
    const drawing = using === 'bow'
    head.rotation.set(-pitch, -turn, 0)
    body.rotation.set(0, 0, 0)
    arms[0].position.set(-5, 2, 0)
    arms[1].position.set(5, 2, 0)
    const swingArm = [cos(walk * 0.6662 + PI) * stride, cos(walk * 0.6662) * stride]
    for (const [i, arm] of arms.entries()) arm.rotation.set(swingArm[i] * 0.5 - PI / 10, 0, 0)
    for (const [i, leg] of legs.entries()) {
      leg.rotation.set(cos(walk * 0.6662 + i * PI) * 1.4 * stride, 0, 0)
      leg.position.set(i ? 1.9 : -1.9, sneak ? 12.2 : 12, sneak ? 4 : 0)
    }
    if (blocking) arms[1].rotation.set(swingArm[1] * 0.5 - 0.9425, PI / 6, 0)
    if (swing > 0) {
      const twist = sin(sqrt(swing) * PI * 2) * 0.2
      body.rotation.y = twist
      arms[0].position.set(-cos(twist) * 5, 2, sin(twist) * 5)
      arms[1].position.set(cos(twist) * 5, 2, -sin(twist) * 5)
      const ease = sin((1 - (1 - swing) ** 4) * PI)
      arms[0].rotation.x -= ease * 1.2 + sin(swing * PI) * (0.7 - head.rotation.x) * 0.75
      arms[0].rotation.y += twist * 3
      arms[0].rotation.z += sin(swing * PI) * -0.4
      arms[1].rotation.y += twist
    }
    if (sneak) {
      body.rotation.x = 0.5
      for (const arm of arms) { arm.rotation.x += 0.4; arm.position.y = 5.2 }
    }
    head.position.y = sneak ? 4.2 : 0
    body.position.y = sneak ? 3.2 : 0
    if (drawing) {
      arms[0].rotation.set(-PI / 2 + head.rotation.x, -0.1 + head.rotation.y, 0)
      arms[1].rotation.set(-PI / 2 + head.rotation.x, 0.5 + head.rotation.y, 0)
    } else {
      arms[0].rotation.z += cos(age * 0.09) * 0.05 + 0.05
      if (!blocking) arms[1].rotation.z -= cos(age * 0.09) * 0.05 + 0.05
    }
    const shown = drawing ? `bow_pulling_${drawn >= 18 ? 2 : drawn >= 13 ? 1 : 0}` : held
    for (const [name, item] of Object.entries(items)) item.visible = name === shown
    shields[0].visible = !blocking
    shields[1].visible = blocking
  }
  return { root, pose, materials: collect(root), height: 1.8 }
}

const triangle = (value, period) => (abs(value % period - period / 2) - period / 4) / (period / 4)

export async function createGolem () {
  const { root, model } = skeleton()
  const surface = await material('entity/iron_golem/iron_golem')
  const cracks = {}
  const size = [128, 128]
  const head = part(model, 0, -7, -2)
  const body = part(model, 0, -7, 0)
  const arms = [part(model, 0, -7, 0), part(model, 0, -7, 0)]
  const legs = [part(model, -4, 11, 0), part(model, 5, 11, 0)]
  const boxes = [
    [head, [0, 0], [-4, -12, -5.5], [8, 10, 8]], [head, [24, 0], [-1, -5, -7.5], [2, 4, 2]],
    [body, [0, 40], [-9, -2, -6], [18, 12, 11]], [body, [0, 70], [-4.5, 10, -3], [9, 5, 6], { grow: 0.5 }],
    [arms[0], [60, 21], [-13, -2.5, -3], [4, 30, 6]], [arms[1], [60, 58], [9, -2.5, -3], [4, 30, 6]],
    [legs[0], [37, 0], [-3.5, -3, -3], [6, 16, 5]], [legs[1], [60, 0], [-3.5, -3, -3], [6, 16, 5], { mirror: true }]
  ]
  for (const level of ['low', 'medium', 'high']) {
    cracks[level] = await material(`entity/iron_golem/iron_golem_crackiness_${level}`, { transparent: true, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 })
    cracks[level].visible = false
  }
  for (const [to, uv, corner, dimensions, options] of boxes) {
    const geometry = box(uv, corner, dimensions, size, options)
    to.add(mesh(geometry, surface))
    for (const layer of Object.values(cracks)) {
      const overlay = new THREE.Mesh(geometry, layer)
      to.add(overlay)
    }
  }
  function pose ({ pitch, turn, walk, stride, attack, health }) {
    head.rotation.set(-pitch, -turn, 0)
    legs[0].rotation.x = -1.5 * triangle(walk, 13) * stride
    legs[1].rotation.x = 1.5 * triangle(walk, 13) * stride
    // attack counts down from 10 ticks.
    arms[0].rotation.x = attack > 0 ? -2 + 1.5 * triangle(attack, 10) : (-0.2 + 1.5 * triangle(walk, 13)) * stride
    arms[1].rotation.x = attack > 0 ? -2 + 1.5 * triangle(attack, 10) : (-0.2 - 1.5 * triangle(walk, 13)) * stride
    const level = health < 25 ? 'high' : health < 50 ? 'medium' : health < 75 ? 'low' : null
    for (const [name, layer] of Object.entries(cracks)) layer.visible = name === level
  }
  return { root, pose, materials: collect(root), height: 2.7 }
}

export async function createPig () {
  const { root, model } = skeleton()
  const surface = await material('entity/pig/pig')
  const size = [64, 32]
  const head = part(model, 0, 12, -6)
  head.add(mesh(box([0, 0], [-4, -4, -8], [8, 8, 8], size), surface), mesh(box([16, 16], [-2, 0, -9], [4, 3, 1], size), surface))
  const body = part(model, 0, 11, 2)
  body.rotation.x = PI / 2
  body.add(mesh(box([28, 8], [-5, -10, -7], [10, 16, 8], size), surface))
  const legs = [[-3, 7], [3, 7], [-3, -5], [3, -5]].map(([x, z]) => {
    const leg = part(model, x, 18, z)
    leg.add(mesh(box([0, 16], [-2, 0, -2], [4, 6, 4], size), surface))
    return leg
  })
  function pose ({ pitch, turn, walk, stride }) {
    head.rotation.set(-pitch, -turn, 0)
    for (const [i, leg] of legs.entries()) leg.rotation.x = cos(walk * 0.6662 + (i === 1 || i === 2 ? PI : 0)) * 1.4 * stride
  }
  return { root, pose, materials: collect(root), height: 0.9 }
}

export async function createArrow () {
  const root = new THREE.Group()
  root.rotation.order = 'YXZ'
  const surface = await material('entity/projectiles/arrow')
  const coords = [[0, 0], [16, 0], [16, 5], [0, 5]].map(([u, v]) => [u / 32, v / 32])
  for (const angle of [PI / 4, -PI / 4]) {
    // The tip is at the right of the texture and points along -z.
    const blade = mesh(quads([{ points: [[0, 2.5, 8], [0, 2.5, -8], [0, -2.5, -8], [0, -2.5, 8]], coords, n: [1, 0, 0] }]), surface)
    blade.scale.setScalar(0.05625)
    blade.rotation.z = angle
    root.add(blade)
  }
  return { root, pose: ({ pitch }) => { root.rotation.x = pitch }, materials: [], height: 0.3 }
}

function collect (root) {
  const found = new Set()
  root.traverse(node => { if (node.material) found.add(node.material) })
  return [...found]
}

// Tint a model red while it is hurt, like the game does.
export function tint (entity, amount) {
  for (const surface of entity.materials) {
    surface.color.setRGB(1, 1 - 0.45 * amount, 1 - 0.45 * amount)
    surface.emissive.setRGB(0.12 * amount, 0, 0)
  }
}

export const clamp = (value, low, high) => max(low, min(high, value))
