// Verify combat mechanics against the real server with scripted players.
import assert from 'node:assert/strict'
import { Arena } from './arena.js'
import { startServer } from './server.js'
import { chase, isBlocking, isDrawing, shoot } from './tactics.js'

const server = await startServer({ port: 25666 })
const arena = new Arena(server, 0, 'pvp')
const idle = () => body => body.move()
const near = (actual, expected, tolerance, what) => {
  console.log(`${what}: ${actual.toFixed(2)} (expected ${expected})`)
  assert.ok(Math.abs(actual - expected) <= tolerance, what)
}
const play = (a, b, limit = 200) => arena.play({
  strategies: ['a', 'b'], seed: 0, swap: false, flip: false, controllers: [() => a, b], limit
})

// Walk up, then attack once when ready.
const once = (tool, ready = () => true) => {
  let hit = false
  return (body, foe) => {
    body.select(tool)
    if (hit) return body.move()
    chase(body, foe)
    if (body.charge >= 1 && ready(body)) hit = body.hit(foe)
  }
}

let failed = false
try {
  await arena.open()
  // Damage after 15 armor points: d * (1 - (15 - d / 2) / 25).
  const armored = d => d * (1 - (15 - d / 2) / 25)
  near((await play(once('sword'), idle)).damage[0], armored(6).toFixed(2), 0.05, 'sword hit')
  near((await play(once('axe'), idle)).damage[0], armored(9).toFixed(2), 0.05, 'axe hit')

  let landed = false
  const crit = (body, foe) => {
    body.select('sword')
    body.face(foe)
    if (body.distanceTo(foe) > 2.5) return body.go(foe.position.x - body.position.x, foe.position.z - body.position.z, { sprint: false })
    body.move({ jump: !landed })
    if (!landed && body.falling && body.charge >= 1) landed = body.hit(foe)
  }
  near((await play(crit, idle)).damage[0], armored(9).toFixed(2), 0.05, 'critical sword hit')

  const block = () => (body, foe) => { body.face(foe); body.use('shield'); body.move() }
  let sawBlock = false
  const attack = once('sword')
  near((await play((body, foe) => { sawBlock ||= isBlocking(foe); attack(body, foe) }, block)).damage[0], 0, 0, 'sword hit on a raised shield')
  assert.ok(sawBlock, 'blocking is visible to the opponent')

  // An axe hit disables the shield for 5 seconds, so a following sword hit lands.
  let disabled = false
  const axe = once('axe')
  const follow = once('sword')
  let axed = 0
  const breaker = (body, foe) => {
    if (!axed) { axe(body, foe); if (body.swings) axed = body.tick } else follow(body, foe)
  }
  const result = await play(breaker, () => (body, foe) => { body.face(foe); body.use('shield'); body.move(); disabled ||= !body.shieldReady })
  assert.ok(disabled, 'axe disables the shield')
  near(result.damage[0], armored(6).toFixed(2), 0.05, 'sword hit after an axe disabled the shield')

  let sawDraw = false
  const archer = (body, foe) => {
    body.move()
    if (body.shots < 4) shoot(body, foe, { x: 0, z: 0 })
  }
  const arrows = await play(archer, () => (body, foe) => { sawDraw ||= isDrawing(foe); body.move() }, 160)
  assert.ok(sawDraw, 'drawing is visible to the opponent')
  console.log(`4 arrows at 16 blocks: ${arrows.damage[0].toFixed(2)} damage`)
  assert.ok(arrows.damage[0] > 12, 'arrows hit a standing target')
  near((await play(archer, block, 160)).damage[0], 0, 0, 'arrows at a raised shield')

  const speed = async control => {
    const track = []
    await play((body) => {
      control(body)
      track.push(body.position.x)
    }, idle, 45)
    return Math.abs(track[40] - track[20]) // blocks in one second
  }
  near(await speed(body => body.go(1, 0)), 5.61, 0.15, 'sprint speed')
  near(await speed(body => body.go(1, 0, { sprint: false })), 4.32, 0.15, 'walk speed')
  console.log(`speed while blocking: ${(await speed(body => { body.use('shield'); body.go(1, 0) })).toFixed(2)} (vanilla 0.86; sneaking 1.30)`)
} catch (error) {
  failed = true
  console.error(error)
} finally {
  arena.close()
  await server.stop()
}
console.log(failed ? 'FAILED' : 'all mechanics checks passed')
process.exit(failed ? 1 : 0)
