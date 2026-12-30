#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
root=$PWD
cd .local/current
export SteamAppId=553310 SteamGameId=553310
exec ./LLBlaze.x86_64 -screen-fullscreen 0 -screen-width 1280 -screen-height 720 -logFile "$root/.local/player.log"
