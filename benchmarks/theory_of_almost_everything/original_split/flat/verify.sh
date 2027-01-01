#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=$PWD
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp ../Split.lean ../Economy.lean "$work/"
new=(Flat Channel Budget Caps Previous)
for f in "${new[@]}" Audit; do cp "$f.lean" "$work/";done
cd "$work"
export LEAN_PATH=.
lean --version
if grep -nE '(^|[^[:alnum:]_])(sorry|admit|axiom|unsafe|native_decide)([^[:alnum:]_]|$)' *.lean;then
  echo 'Unexpected proof escape or declaration' >&2
  exit 1
fi
for f in Split Economy "${new[@]}"; do
  lean -DwarningAsError=true -o "$f.olean" "$f.lean"
done
lean -DwarningAsError=true Audit.lean >audit.txt
cat audit.txt
if grep -Ev "^'NonNested[.[:alnum:]_]*' (does not depend on any axioms|depends on axioms: \[(propext|Quot.sound|propext, Quot.sound)\])$" audit.txt;then
  echo 'Unexpected axiom dependencies' >&2
  exit 1
fi
grep -h '^theorem ' Flat.lean Channel.lean Budget.lean Caps.lean Previous.lean | cut -d' ' -f2 | sort > expected
sed -E "s/^'[^']+\.([A-Za-z0-9_]+)'.*/\1/" audit.txt | sort > actual
diff -u expected actual
echo "Checked $(wc -l < expected) Lean theorems"
python3 "$src/check.py"
for file in caps.tsv relation.tsv counts.tsv exact.tsv;do cmp "$src/$file" "$file";done
echo "All tables matched"
