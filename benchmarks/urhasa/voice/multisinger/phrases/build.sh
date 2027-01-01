#!/usr/bin/env bash
set -euo pipefail
src=${WORLD_SRC:?path to the src directory of WORLD}
g++ -std=c++17 -fPIC -shared -O3 -I"$src" "$(dirname "$0")"/voice.cpp "$src"/{common,fft,matlabfunctions,cheaptrick,d4c,dio,stonemask,synthesis}.cpp -o "${1:?destination shared object}"
