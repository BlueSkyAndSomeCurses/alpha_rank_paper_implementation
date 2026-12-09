#!/bin/sh
# Download a pinned Minecraft server and Java runtime into ./runtime.
# Usage: ACCEPT_MINECRAFT_EULA=true ./setup.sh   (https://aka.ms/MinecraftEULA)
set -eu
cd "$(dirname "$0")"
VERSION=1.21.4
if [ "${ACCEPT_MINECRAFT_EULA:-}" != true ]; then
  echo "Read https://aka.ms/MinecraftEULA, then set ACCEPT_MINECRAFT_EULA=true to accept it." >&2
  exit 1
fi
case "$(uname -s)" in Darwin) os=mac ;; Linux) os=linux ;; *) echo "unsupported OS" >&2; exit 1 ;; esac
case "$(uname -m)" in arm64|aarch64) arch=aarch64 ;; x86_64) arch=x64 ;; *) echo "unsupported CPU" >&2; exit 1 ;; esac
mkdir -p runtime/java runtime/server

json() { node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>console.log(eval("(j)=>"+process.argv[1])(JSON.parse(s))))' "$1"; }
check() { # algorithm, expected, file
  actual=$(shasum -a "$1" "$3" | cut -d' ' -f1)
  [ "$actual" = "$2" ] || { echo "checksum mismatch: $3" >&2; rm -f "$3"; exit 1; }
}

if [ ! -f runtime/server/server.jar ]; then
  url=$(curl -fsSL https://piston-meta.mojang.com/mc/game/version_manifest_v2.json | json "j.versions.find(v=>v.id==='$VERSION').url")
  meta=$(curl -fsSL "$url")
  curl -fsSL -o runtime/server/server.jar.part "$(echo "$meta" | json j.downloads.server.url)"
  check 1 "$(echo "$meta" | json j.downloads.server.sha1)" runtime/server/server.jar.part
  mv runtime/server/server.jar.part runtime/server/server.jar
fi
if [ ! -f runtime/java/release.json ]; then
  curl -fsSL "https://api.adoptium.net/v3/assets/latest/21/hotspot?os=$os&architecture=$arch&image_type=jre" -o runtime/java.json
  curl -fsSL -o runtime/jre.tar.gz "$(json 'j[0].binary.package.link' < runtime/java.json)"
  check 256 "$(json 'j[0].binary.package.checksum' < runtime/java.json)" runtime/jre.tar.gz
  tar -xzf runtime/jre.tar.gz -C runtime/java --strip-components=1
  mv runtime/java.json runtime/java/release.json
  rm runtime/jre.tar.gz
fi
echo "eula=true" > runtime/server/eula.txt
echo "ready: Minecraft $VERSION"
