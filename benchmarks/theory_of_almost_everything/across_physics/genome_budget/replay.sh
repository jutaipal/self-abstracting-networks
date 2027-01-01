#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
python3 "$here/budget.py"
cmp "$here/scale.tsv" scale.tsv
cmp "$here/checks.json" checks.json
lean --version
lean -DwarningAsError=true "$here/Capacity.lean" >verification.txt
if grep -Ev "^'Capacity[.[:alnum:]_]*' (does not depend on any axioms|depends on axioms: \\[propext\\])$" verification.txt; then
    echo 'Unexpected axiom dependency' >&2
    exit 1
fi
test "$(grep -c '^theorem ' "$here/Capacity.lean")" -eq "$(wc -l <verification.txt)"
cmp "$here/verification.txt" verification.txt
echo "All totals and seven Lean statements verified."
