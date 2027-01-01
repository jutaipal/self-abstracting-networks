#!/usr/bin/env bash
set -euo pipefail
cache=${1:-.cache/injection}
mkdir -p "$cache"/upstream/{san/lang,benchmarks/unified_language}
cd "$cache/upstream"
ref=0b7a194eb8fcb4f48926eaafa1933165780c72cd
for f in san/lang/multitask_eb.py benchmarks/unified_language/run_pillar7_robust_fhs_vc_eb.py; do
    if [[ ! -f $f ]]; then
        curl -fsSL --retry 2 "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/$ref/$f" -o "$f.tmp"
        mv "$f.tmp" "$f"
    fi
done
sha256sum -c - <<'SUM'
10296375fac7d5eeb9a59d0e31a101a0fc197ebae44e4f18551827f86555f5b4  san/lang/multitask_eb.py
99be4a3dc4b6ca3a60a0d3caf3dd82efa402a8d938e347a9c791439dda0db06d  benchmarks/unified_language/run_pillar7_robust_fhs_vc_eb.py
SUM
# Make this pinned import take precedence over a different san package in the checkout.
if [[ ! -e san/__init__.py ]]; then touch san/__init__.py; fi
