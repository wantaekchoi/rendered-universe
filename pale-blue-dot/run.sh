#!/bin/sh
# 네 갈래로 나눠 그린다. usage: run.sh <폴더> [가로] [세로]
cd "$(dirname "$0")" && for k in 0 1 2 3; do python film.py "$1" "${2:-1920}" "${3:-1080}" 4 $k & done; wait
