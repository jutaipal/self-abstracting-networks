#!/usr/bin/env bash
set -euo pipefail
cache=${1:-.cache/injection}
mkdir -p "$cache/upstream"
cd "$cache/upstream"
ref=742df137a20bb0c209518a265008110540259ee6
if [[ ! -f unified_ir.py ]]; then
    curl -fsSL --retry 2 "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/$ref/san/lang/ir.py" -o unified_ir.py.tmp
    mv unified_ir.py.tmp unified_ir.py
fi
echo "14806980afb60be2ea801d19af3ae70c4c5eb124dd9d3258adaf1de49cf342d6  unified_ir.py" | sha256sum -c -
