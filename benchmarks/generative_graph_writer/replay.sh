#!/usr/bin/env bash
set -euo pipefail
# Run via nohup bash replay.sh <autoseed_graph checkout> [SAN checkout]
src=$(cd "$(dirname "$0")" && pwd)
ag=${1:?supply the path to an autoseed_graph checkout}
san=${2:-"$src/../.."}
work=$(mktemp -d)
echo "Replay directory (retained) $work"
cp "$src"/{arena,learn,evaluate,summary,walk_probe}.py "$work/"
if [[ "$ag" == "--prepared" ]]; then
    # For an offline replay with the three exact dependencies staged in a folder.
    cp "$san"/{layer_cake,go_task,graph_primitives}.py "$work/"
else
    git -C "$ag" show 7db2bc2d343d1e9cc6278d79dd4c2a565ad669ec:autoseed_graph/layer_cake.py >"$work/layer_cake.py"
    git -C "$san" show 019edf7c3ec66e305dc2c0943a692dccd1de7d5e:experiments/cross_domain_pilot/go_task.py >"$work/go_task.py"
    git -C "$san" show 019edf7c3ec66e305dc2c0943a692dccd1de7d5e:san/hasa/graph_primitives.py >"$work/graph_primitives.py"
fi
cd "$work"
echo "df0f2f386feb9e3c3ac8de08d8b4c61ca22095b8433d068af51211a62e1731b1  layer_cake.py" | sha256sum -c -
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python learn.py
python evaluate.py
python summary.py
python walk_probe.py
sha256sum -c "$src/checksums"
