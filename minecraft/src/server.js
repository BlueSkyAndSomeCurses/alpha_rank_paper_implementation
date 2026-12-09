// Run a private Minecraft server on localhost, controlled through its console.
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

export const VERSION = '1.21.4'
const ROOT = fileURLToPath(new URL('../runtime/', import.meta.url))

const PROPERTIES = {
  'online-mode': false, // bots have no Mojang accounts, so never expose this server
  'server-ip': '127.0.0.1',
  'enable-rcon': false,
  'enable-query': false,
  'enforce-secure-profile': false,
  'level-type': 'minecraft\\:flat',
  'generate-structures': false,
  'spawn-protection': 0,
  'spawn-monsters': false,
  'spawn-animals': false,
  difficulty: 'normal',
  'view-distance': 3,
  'simulation-distance': 3,
  'max-players': 100,
  'sync-chunk-writes': false
}

const GAMERULES = {
  doMobSpawning: false, doDaylightCycle: false, doWeatherCycle: false, doImmediateRespawn: true,
  keepInventory: true, naturalRegeneration: false, announceAdvancements: false,
  showDeathMessages: false, sendCommandFeedback: false, doMobLoot: false, spawnRadius: 0
}

export async function startServer ({ port = 25665 } = {}) {
  const cwd = path.join(ROOT, 'server')
  const java = ['java/Contents/Home/bin/java', 'java/bin/java'].map(p => path.join(ROOT, p)).find(existsSync)
  if (!java || !existsSync(path.join(cwd, 'server.jar'))) throw new Error('Run setup.sh first')
  rmSync(path.join(cwd, 'world'), { recursive: true, force: true })
  mkdirSync(cwd, { recursive: true })
  writeFileSync(path.join(cwd, 'server.properties'),
    Object.entries({ ...PROPERTIES, 'server-port': port }).map(([k, v]) => `${k}=${v}`).join('\n') + '\n')

  const child = spawn(java, ['-Xms2G', '-Xmx4G', '-jar', 'server.jar', 'nogui'], { cwd, stdio: ['pipe', 'pipe', 'inherit'] })
  const listeners = new Set()
  const recent = []
  createInterface({ input: child.stdout }).on('line', line => {
    recent.push(line)
    if (recent.length > 40) recent.shift()
    for (const listener of listeners) listener(line)
  })
  const exited = new Promise(resolve => child.once('exit', resolve))
  process.once('exit', () => child.kill('SIGKILL'))

  const waitFor = (pattern, timeout = 120000) => new Promise((resolve, reject) => {
    const finish = (fn, value) => { clearTimeout(timer); listeners.delete(check); fn(value) }
    const check = line => { const match = line.match(pattern); if (match) finish(resolve, match) }
    const timer = setTimeout(() => finish(reject, new Error(`No server output matching ${pattern}:\n${recent.join('\n')}`)), timeout)
    listeners.add(check)
    exited.then(() => finish(reject, new Error(`Server exited:\n${recent.join('\n')}`)))
  })
  const command = text => child.stdin.write(text + '\n')
  await waitFor(/Done \(/)
  for (const [rule, value] of Object.entries(GAMERULES)) command(`gamerule ${rule} ${value}`)
  command('time set noon')

  return {
    port,
    command,
    waitFor,
    async query (text, pattern, timeout = 10000) {
      const reply = waitFor(pattern, timeout)
      command(text)
      return reply
    },
    async stop () {
      command('stop')
      const timer = setTimeout(() => child.kill('SIGKILL'), 20000)
      await exited
      clearTimeout(timer)
    }
  }
}
