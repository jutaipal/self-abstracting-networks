#!/usr/bin/env bash
# Pinned dependency for the repeated-eigenvalue audit.
set -euo pipefail
cache=${1:-.cache/injection}
mkdir -p "$cache/upstream"
cd "$cache/upstream"
ref=c8cb37c4cbb6d3bb5f9810707295436e27e0ce82
if [[ ! -f spectral.py ]]; then
    curl -fsSL --retry 2 "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/$ref/san/lang/spectral.py" -o spectral.py.tmp
    mv spectral.py.tmp spectral.py
fi
echo "29815014222048879fda425cc86f4f1c40fab5c434d2e34194a44f05aefc8468  spectral.py" | sha256sum -c -
