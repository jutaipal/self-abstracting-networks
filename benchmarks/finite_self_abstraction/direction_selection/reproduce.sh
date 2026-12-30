#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
path=$(cd "${1:?Pass the absolute path to a local SAN clone with both commits.}" && pwd)
before=dce78443a7249a0acee541837149cb6d5dc1976b
after=c463d675b1a30bc0510b876d3973d2e0a75d7f3f
mkdir -p sandbox_source
extract_source(){
  local rev="$1" input="$2" output="sandbox_source/$3.py"
  git -C "$path" show "$rev:$input" > "$output"
  test "$(git hash-object "$output")" = "$4"
}
extract_source "$before" san/hasa/experimental_direction.py old aaff4934a0704bf09717f79976ba1b9f84450879
extract_source "$after" san/hasa/experimental_direction.py current c86ffb47bd3383dd0e976689b34bda36da58e83c
extract_source "$after" san/hasa/version.py version 81791eff371d314c518a691bf23390975ceeaa1e
extract_source "$after" san/visionary/field.py field 567df852128f1748addc82269b808add657e7113
extract_source "$after" san/guards/hypersphere.py hyp 0e188014ed5f5b84428da74ab9ead02a148622f8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
nohup python3 -u replay.py reproduced > replay.log 2>&1 || { cat replay.log >&2; exit 1; }
nohup python3 matrix.py reproduced >> replay.log 2>&1 || { cat replay.log >&2; exit 1; }
cat replay.log
diff -rq results reproduced
