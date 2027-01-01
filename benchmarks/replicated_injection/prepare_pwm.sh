#!/usr/bin/env bash
# Run from the repository root. Isolate pinned upstream sources under the cache.
set -euo pipefail
cache=${1:-.cache/injection}
mkdir -p "$cache"/{upstream/{pwm500,motifteach},data}
cd "$cache"
pwm=0f199658c02a44c2a135f702a1a972b6b2ae68e2
mt=d4dc9fd383b280e982201e0a812b8587a4ba0515
get() {
    local url=$1 dst=$2
    if [[ ! -f "$dst" ]]; then
        curl -fsSL --retry 2 "$url" -o "$dst.tmp"
        mv "$dst.tmp" "$dst"
    fi
}
get "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/$pwm/benchmarks/pwm500/data.py" upstream/pwm500/data.py
for f in __init__ filters formats teach; do
    get "https://raw.githubusercontent.com/jutaipal/motifteach/$mt/motifteach/$f.py" "upstream/motifteach/$f.py"
done
get https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt data/jaspar.txt
sha256sum -c - <<'DIGESTS'
2a6c7c24afb0614ed418c9f02b68845adebf38f80f6cebabbcd5de804eaacb59  data/jaspar.txt
94c82c5853082027a0edacf568018e4ff3a3a98a30228cd4218897926bf2f3e1  upstream/pwm500/data.py
64a9a28413684f8b73d682233bfb546db04cd1be874eaa62ca0e63090db71fb0  upstream/motifteach/__init__.py
91be118bcd1293c1fbbccfc21eca2745e8ac7fef732018e6a41ace718f4a98e9  upstream/motifteach/filters.py
8d75c1df16d6cf2560f197a168c102d02d198195fb419b811c56370bd663d85b  upstream/motifteach/formats.py
ec1042f60df1f273b9364d9736a19ba44e3c21499361b9236c83a49a153b16b9  upstream/motifteach/teach.py
DIGESTS
