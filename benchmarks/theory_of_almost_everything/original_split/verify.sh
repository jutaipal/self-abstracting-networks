#!/usr/bin/env bash
# Check in an isolated directory. Do not rely on prebuilt project modules.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
modules=(Split Covers Binary Economy)
for f in "${modules[@]}" Audit; do cp "$f.lean" "$tmp"; done
cd "$tmp"
export LEAN_PATH=.
lean --version
if grep -nE '(^|[^[:alnum:]_])(sorry|admit|axiom|unsafe|native_decide)([^[:alnum:]_]|$)' *.lean; then
    echo 'Unexpected proof escape or declaration' >&2
    exit 1
fi
for name in "${modules[@]}"; do
    lean -DwarningAsError=true -o "$name.olean" "$name.lean"
done
lean -DwarningAsError=true Audit.lean >audit.txt
cat audit.txt
expected=$(grep -h '^theorem ' *.lean | wc -l)
test "$(grep -c "^'OriginalSplit" audit.txt)" -eq "$expected"
if grep -Ev "^'OriginalSplit[.[:alnum:]_]*' (does not depend on any axioms|depends on axioms: \[(propext|Quot.sound|propext, Quot.sound)\])$" audit.txt; then
    echo 'Unexpected axiom dependencies' >&2
    exit 1
fi
echo "Checked $expected Lean theorems"
python3 "$here/check.py"
for file in prices.tsv plans.tsv;do cmp "$here/$file" "$file";done
echo 'Numerical tables match'
