#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
refresh=false
if [[ ${1:-} == --refresh ]]; then refresh=true; shift; fi
game=${1:-"$HOME/.local/share/Steam/steamapps/common/LLBlaze"}
src="$game/LLBlaze_Data/Managed"
dll=Assembly-CSharp.dll
echo "a78320db6a7c45f03984bb5658d67c4ac0a1155bfc254fabd3a4135b80464c62  $src/$dll" | sha256sum -c -
mkdir -p .local
out=$(mktemp -d .local/game.XXXXXX)
dest="$out/LLBlaze_Data/Managed"
if $refresh; then
    # Share unchanged files only with our previous private build.
    [[ $(readlink .local/current) =~ ^game\.[a-zA-Z0-9]{6}$ ]]
    cp -al .local/current/. "$out/"
    cp --remove-destination "$src/$dll" "$dest/$dll"
    unlink "$dest/Bridge.dll"
else
    cp -a --reflink=auto "$game/." "$out/"
fi
mcs -sdk:2 -target:library -out:"$dest/Bridge.dll" -r:"$src/$dll" -r:"$src/UnityEngine.CoreModule.dll" bridge/Bridge.cs
mcs -r:"$(find /usr/lib/mono/gac/Mono.Cecil -path '*/0.11*/Mono.Cecil.dll' -print -quit)" -out:.local/Build.exe bridge/Build.cs
mono .local/Build.exe "$dest"
ln -sfn "$(basename "$out")" .local/current
