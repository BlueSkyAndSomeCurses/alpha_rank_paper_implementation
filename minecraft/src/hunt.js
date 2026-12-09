// Cooperative hunt: an iron golem (stag) or pigs (hares). Only raw events are
// recorded; the analysis assigns rewards.
import {
  Tracker, arrows, chase, chaseAndHit, retreat, shoot
} from './tactics.js'

export const KIT = [
  ['hotbar.0', 'iron_sword'], ['hotbar.2', 'bow'], ['inventory.0', 'arrow', 8], ['weapon.offhand', 'shield'],
  ['armor.head', 'iron_helmet'], ['armor.chest', 'iron_chestplate'], ['armor.legs', 'iron_leggings'],
  ['armor.feet', 'iron_boots']
]
export const RADIUS = 16
export const LIMIT_TICKS = 45 * 20
export const PIGS = 6
// Vanilla golems deal 7.5 to 21.5 damage on normal difficulty, which kills a player in
// iron armor in about two hits (base value 15). Pilots at 8, 10, and 12 chose the first
// value at which lone hunters seemed to win rarely but some pairs still did. In the full
// tournaments the tank still killed it alone in 21 of 80 matches (with a forager).
export const GOLEM_ATTACK = 12

const nearest = (body, entities) => entities.reduce((best, entity) =>
  !best || body.distanceTo(entity) < body.distanceTo(best) ? entity : best, null)

function forage (body, world) {
  const pig = nearest(body, world.pigs())
  if (pig) return chaseAndHit(body, pig)
  body.use(null)
  body.move()
}

const brawl = (body, golem) => chaseAndHit(body, golem)

// Block the golem's swings and strike between them.
function tank (body, golem) {
  body.select('sword')
  chase(body, golem)
  if (body.charge >= 1 && body.reachTo(golem) < 3) {
    body.use(null)
    body.hit(golem)
  } else if (body.distanceTo(golem) < 5) {
    body.use('shield')
  } else {
    body.use(null)
  }
}

const orForage = attack => () => (body, world) => world.golem() ? attack(body, world.golem(), world) : forage(body, world)

export const STRATEGIES = {
  // Never touch the golem.
  forager: () => forage,
  // Attack the golem head-on until it or the player dies.
  brawler: orForage(brawl),
  // Attack the golem from behind a shield.
  tank: orForage(tank),
  // Shoot the golem from a distance, then forage once out of arrows.
  sniper: () => {
    const tracker = new Tracker()
    return (body, world) => {
      const golem = world.golem()
      if (!golem || (arrows(body) === 0 && body.using !== 'bow')) return forage(body, world)
      const velocity = tracker.update(golem)
      if (body.distanceTo(golem) < 6 && body.using !== 'bow') return retreat(body, golem, world.arena)
      shoot(body, golem, velocity)
      retreat(body, golem, world.arena, { look: false })
    }
  },
  // Attack the golem, but retreat to foraging when badly hurt.
  careful: () => {
    let fled = false
    return (body, world) => {
      const golem = world.golem()
      if (body.health <= 9) fled = true
      if (!golem || fled) {
        if (golem && body.distanceTo(golem) < 6) {
          body.use(null)
          return retreat(body, golem, world.arena)
        }
        return forage(body, world)
      }
      brawl(body, golem)
    }
  },
  // Forage until the partner attacks the golem, then help.
  follower: () => (body, world) => {
    const golem = world.golem()
    return golem && world.partnerEngaged(body) ? brawl(body, golem) : forage(body, world)
  },
  // Forage and join only to finish off a weakened golem.
  opportunist: () => (body, world) => {
    const golem = world.golem()
    return golem && world.golemHealth() <= 35 ? brawl(body, golem) : forage(body, world)
  }
}
