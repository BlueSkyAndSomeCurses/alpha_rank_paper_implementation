// Turn recorded matches into MP4 files.
// Usage: node demo/render.js [--still SECONDS] [clip id ...]
import { execFileSync, spawn } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { chromium } from 'playwright-core'
import { LIMIT_TICKS as HUNT_LIMIT } from '../src/hunt.js'
import { LIMIT_TICKS as PVP_LIMIT } from '../src/pvp.js'
import { CLIPS, TACTICS } from './clips.js'

const ROOT = fileURLToPath(new URL('../', import.meta.url))
const FPS = 60
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png' }

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { still: { type: 'string', multiple: true }, out: { type: 'string', default: path.join(ROOT, '../experiments/outputs/minecraft/videos') } }
})
mkdirSync(values.out, { recursive: true })

// Describe the result of this match, and how the tournament's 40 matches went.
function captions ({ mode, strategies: [a, b], match }) {
  const games = readFileSync(path.join(ROOT, `results/${mode}.jsonl`), 'utf8').trim().split('\n').map(line => JSON.parse(line))
    .filter(game => String([...game.strategies].sort()) === String([a, b].sort()))
  const n = games.length
  if (mode === 'pvp') {
    const score = game => game.strategies[0] === a ? game.score : 1 - game.score
    const count = value => games.filter(game => score(game) === value).length
    const draws = count(0.5)
    return {
      title: `${a} vs ${b}`,
      subtitle: 'Same gear, different tactics',
      result: match.score === 0.5 ? 'Time runs out: a draw' : `${match.score ? a : b} wins`,
      tournament: draws > n / 2 ? `In the tournament, ${draws} of ${n} duels were draws` : `In the tournament, ${a} won ${count(1)} of ${n} duels`
    }
  }
  const killed = games.filter(game => game.golemKilled).length
  // The same rewards as experiments/minecraft.py.
  const reward = (game, i) => game.pigs[i] + 6 * (game.golemKilled && game.golemDamage[i] >= 10) - 3 * (game.deaths[i] !== null)
  const average = name => {
    const rewards = games.flatMap(game => [0, 1].filter(i => game.strategies[i] === name).map(i => reward(game, i)))
    return (rewards.reduce((sum, value) => sum + value, 0) / rewards.length).toFixed(1).replace('-', '\u2212')
  }
  return {
    title: `${a} + ${b}`,
    subtitle: 'Golem shared: +6 each  ·  Pig: +1  ·  Death: −3',
    result: match.golemKilled ? 'They kill the golem' : match.deaths.every(tick => tick !== null) ? 'Both hunters die' : 'The golem survives',
    tournament: `In the tournament: ${killed} of ${n} golems killed, average reward ${a === b ? `${average(a)} each` : `${average(a)} and ${average(b)}`}`
  }
}

async function encode (file, duration, draw) {
  const ffmpeg = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-',
    '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709', '-c:v', 'libx264', '-preset', 'slow', '-crf', '26', '-pix_fmt', 'yuv420p',
    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', file], { stdio: ['pipe', 'inherit', 'inherit'] })
  const done = new Promise((resolve, reject) => ffmpeg.once('exit', code => code ? reject(new Error(`ffmpeg exited with ${code}`)) : resolve()))
  for (let i = 0; i < duration * FPS; i++) {
    const frame = await draw(i / FPS)
    if (!ffmpeg.stdin.write(frame)) await Promise.race([done, new Promise(resolve => ffmpeg.stdin.once('drain', resolve))])
  }
  ffmpeg.stdin.end()
  await done
}

const browser = await chromium.launch({ args: process.platform === 'darwin' ? ['--use-angle=metal', '--ignore-gpu-blocklist'] : [] })
try {
  for (const clip of CLIPS.filter(({ id }) => !positionals.length || positionals.includes(id))) {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } })
    page.on('pageerror', error => console.error(error))
    page.on('console', message => { if (message.type() === 'error') console.error(message.text()) })
    // Serve project files to the page without opening a port.
    await page.route('http://demo.local/**', route => {
      const file = path.join(ROOT, decodeURIComponent(new URL(route.request().url()).pathname))
      return file.startsWith(ROOT) ? route.fulfill({ path: file, contentType: TYPES[path.extname(file)] }) : route.abort()
    })
    await page.goto('http://demo.local/demo/index.html')
    await page.waitForFunction(() => window.openFilm)
    const trace = JSON.parse(readFileSync(path.join(ROOT, `runtime/demo/${clip.id}.json`), 'utf8'))
    const info = {
      ...captions(structuredClone(trace)), speed: clip.speed, tactics: clip.strategies.map(name => TACTICS[name]),
      limit: clip.mode === 'pvp' ? PVP_LIMIT : HUNT_LIMIT
    }
    const duration = await page.evaluate(([trace, info]) => window.openFilm(trace, info), [trace, info])
    const draw = async seconds => Buffer.from(await page.evaluate(s => window.drawFrame(s), seconds), 'base64')
    const started = Date.now()
    if (values.still) {
      for (const second of values.still) writeFileSync(path.join(values.out, `${clip.id}-${second}.jpg`), await draw(Number(second)))
    } else {
      await encode(path.join(values.out, `${clip.id}.mp4`), duration, draw)
    }
    console.log(`${clip.id}: ${duration.toFixed(1)} s of video in ${((Date.now() - started) / 1000).toFixed(0)} s`)
    await page.close()
  }
} finally {
  await browser.close()
}
if (!values.still && !positionals.length) {
  // Join the clips; they share one encoding, so nothing is compressed twice.
  const list = path.join(ROOT, 'runtime/demo/all.txt')
  writeFileSync(list, CLIPS.map(({ id }) => `file '${path.resolve(values.out, id)}.mp4'\n`).join(''))
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', list, '-c', 'copy', '-movflags', '+faststart', path.join(values.out, 'all-clips.mp4')])
}
