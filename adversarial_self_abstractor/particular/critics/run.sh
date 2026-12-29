#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
rev=80e9eff14cd094f3c84531201a34a902ba720426
if [[ ! -f pinned/discriminator_arena.py || ! -f pinned/generative_model.py ]]; then
  git cat-file -e "$rev^{commit}" || { echo "Fetch the pinned adversarial-self-abstractor revision first." >&2; exit 1; }
  mkdir -p pinned
  for file in discriminator_arena.py generative_model.py; do
    git show "$rev:adversarial_self_abstractor/discovery_engine/$file" > "pinned/$file"
  done
fi
mkdir -p "${1:-replay}"
cd "${1:-replay}"
python3 -u "$here/neural.py"
python3 -u "$here/probes.py"
python3 -u "$here/report.py"
sha256sum -c "$here/raw.sha256"
python3 -u "$here/routes.py" >route_results.txt
python3 -u "$here/selector.py" >selection.txt
sha256sum -c "$here/extra.sha256"
