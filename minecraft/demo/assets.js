// Extract textures from the official Minecraft client into the git-ignored ./runtime.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { VERSION } from '../src/server.js'

if (!existsSync('runtime/server/eula.txt')) throw new Error('Run setup.sh first; it asks you to accept the Minecraft EULA')
const json = async url => (await fetch(url)).json()
const manifest = await json('https://piston-meta.mojang.com/mc/game/version_manifest_v2.json')
const { downloads } = await json(manifest.versions.find(({ id }) => id === VERSION).url)
const jar = Buffer.from(await (await fetch(downloads.client.url)).arrayBuffer())
if (createHash('sha1').update(jar).digest('hex') !== downloads.client.sha1) throw new Error('Checksum mismatch')
mkdirSync('runtime/client', { recursive: true })
writeFileSync('runtime/client/client.jar', jar)
execFileSync('unzip', ['-oq', 'runtime/client/client.jar', 'assets/minecraft/textures/*', '-d', 'runtime/client'])
console.log(`Minecraft ${VERSION} textures ready`)
