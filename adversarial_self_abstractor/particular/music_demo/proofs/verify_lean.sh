#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
cd "$(dirname "$0")"

TMPDIR_BUILD="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_BUILD"' EXIT

lean --version > proof.txt
echo "--- Compiling WormholeTheory.lean (-DwarningAsError=true) ---" >> proof.txt
lean -DwarningAsError=true -o "$TMPDIR_BUILD/WormholeTheory.olean" WormholeTheory.lean >> proof.txt 2>&1
echo "WormholeTheory.lean: OK (0 errors, 0 warnings, 0 sorry)" >> proof.txt

echo "--- Axiom Audit (Audit.lean) ---" >> proof.txt
LEAN_PATH="$TMPDIR_BUILD" lean -DwarningAsError=true Audit.lean >> proof.txt 2>&1
cat proof.txt
