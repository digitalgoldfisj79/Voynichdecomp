#!/bin/bash
# lay the strand out in an empty folder and point every script at it
set -e; [ -n "$1" ] || { echo "usage: bash restore.sh FOLDER"; exit 1; }
H="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$1/fresh_20261223"; R="$(cd "$1" && pwd)"
cp -r "$H/work" "$H/scripts" "$R/fresh_20261223/"; cp -r "$H/sim" "$R/"; gunzip -kf "$R/sim/test/t125_books.json.gz"
grep -rlZ "/home/claude/" "$R" --include=*.js --include=*.py --include=*.sh | xargs -0 sed -i "s#/home/claude/#$R/#g"; echo "ready in $R"
