// Play a round-robin and append one JSON line per match. Rerunning resumes.
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import { parseArgs } from 'node:util'
import { Arena, MODES } from './arena.js'
import { VERSION, startServer } from './server.js'
import { mulberry32 } from './tactics.js'

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    matches: { type: 'string', default: '40' }, // per unordered pair, including self-play
    arenas: { type: 'string', default: '16' },
    out: { type: 'string' },
    only: { type: 'string' }, // comma-separated strategy subset
    port: { type: 'string', default: '25665' }
  }
})
const mode = positionals[0]
if (!MODES[mode]) throw new Error(`Usage: run.js ${Object.keys(MODES).join('|')} [--matches N] [--arenas N] [--out FILE]`)
const out = values.out ?? `results/${mode}.jsonl`
mkdirSync(path.dirname(out), { recursive: true })

const names = values.only?.split(',') ?? Object.keys(MODES[mode].STRATEGIES)
const done = new Set(existsSync(out) ? readFileSync(out, 'utf8').trim().split('\n').filter(Boolean).map(line => JSON.parse(line).id) : [])
const queue = []
for (const [i, a] of names.entries()) {
  for (const b of names.slice(i)) {
    for (let rep = 0; rep < Number(values.matches); rep++) {
      const id = `${a}|${b}|${rep}`
      // Balance which connection and which side each strategy gets.
      if (!done.has(id)) queue.push({ id, strategies: [a, b], seed: rep, swap: rep % 2 === 1, flip: rep % 4 > 1 })
    }
  }
}
const rng = mulberry32(1)
for (let i = queue.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  [queue[i], queue[j]] = [queue[j], queue[i]]
}
console.log(`${mode}: ${queue.length} matches to play, ${done.size} already recorded`)

const server = await startServer({ port: Number(values.port) })
let stopping = false
for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => { stopping = true }) // finish current matches
let completed = 0
let failures = 0
let mspt = null

async function worker (index) {
  let arena = null
  while (queue.length && !stopping) {
    const spec = queue.pop()
    try {
      if (!arena) {
        arena = new Arena(server, index, mode)
        await arena.open()
      }
      const result = await arena.play(spec)
      appendFileSync(out, JSON.stringify({ id: spec.id, version: VERSION, mspt, ...result }) + '\n')
      completed++
    } catch (error) {
      console.error(`arena ${index}, ${spec.id}: ${error.message}`)
      arena?.close()
      arena = null
      queue.unshift(spec)
      if (++failures > 50) throw new Error('Too many failed matches')
      await new Promise(resolve => setTimeout(resolve, 3000))
    }
  }
  arena?.close()
}

const monitor = setInterval(async () => {
  try {
    mspt = Number((await server.query('tick query', /Average time per tick: ([\d.]+)/))[1])
    console.log(`${completed} done, ${queue.length} queued, ${failures} failures, ${mspt} ms per server tick`)
  } catch (error) { console.error(error.message) }
}, 15000)

try {
  const workers = []
  for (let i = 0; i < Number(values.arenas); i++) {
    workers.push(worker(i))
    await new Promise(resolve => setTimeout(resolve, 400))
  }
  await Promise.all(workers)
} finally {
  clearInterval(monitor)
  await server.stop()
}
console.log(`finished: ${completed} matches in ${out}`)
process.exit(0)
