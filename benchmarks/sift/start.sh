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
advisory=0
for arg in "$@"; do
  if [[ "$arg" == --openai ]]; then advisory=1; fi
done
credential=""
if (( advisory )); then
  credential="${OPENAI_API_KEY:-}"
  if [[ -z "$credential" && -t 0 ]]; then
    read -r -s -t 30 -p "OpenAI API key (hidden, Enter or 30s skips): " credential || credential=""
    printf '\n'
  fi
  if [[ -z "$credential" ]]; then
    echo 'No API key supplied. Continuing the local search without OpenAI.' >&2
    advisory=0
  fi
fi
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
OPENAI_API_KEY="$credential" nohup nice -n 10 python3 -u "$here/watch.py" --root "$dir" "$@" </dev/null >>"$dir/log" 2>&1 &
monitor=$!
unset credential
echo "$monitor" > "$dir/watch.pid"
printf 'Supervisor %s\nLog %s/log\nReport %s/REPORT.md\nReview packet %s/review.zip\n' "$monitor" "$dir" "$dir" "$dir"
if (( advisory )); then
  printf 'Advisory packet %s/morning.zip (after the local report)\n' "$dir"
fi
printf 'Stop with touch %q/STOP\n' "$dir"
