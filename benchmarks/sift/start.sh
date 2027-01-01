#!/usr/bin/env bash
# Invoke from a checkout. This detaches immediately and prints the report path.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
dir="${SIFT_RUN:-$HOME/sift-runs/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$dir"
dir="$(cd "$dir" && pwd)"
cd "$repo"
export PYTHONPATH="$repo"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
unset OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY
command -v taskset >/dev/null
nohup python3 -c 'import sys
if sys.version_info < (3,10): raise SystemExit("SIFT needs Python 3.10+")
import numpy
from san.visionary.semantic_composer import SemanticComposer
from san.hasa.certified_injector import CertifiedResidualInjector' </dev/null > "$dir/check.log" 2>&1 || {
  cat "$dir/check.log" >&2
  exit 1
}
nohup nice -n 10 python3 -u "$here/watch.py" --root "$dir" "$@" </dev/null >>"$dir/log" 2>&1 &
monitor=$!
echo "$monitor" > "$dir/watch.pid"
printf 'Supervisor %s\nLog %s/log\nReport %s/REPORT.md\nReview packet %s/review.zip\n' "$monitor" "$dir" "$dir" "$dir"
printf 'Stop with touch %q/STOP\n' "$dir"
