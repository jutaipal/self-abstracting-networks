#!/usr/bin/env bash
# Run in benchmarks/urhasa/grammar_one. Reproduce the fixed-panel study only.
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c intervene/REPLAY.sha256
python -m boundary.calibrate
python -m boundary.identify
python -m boundary.old
# These two design outputs precede the separate variable-setting scalar
# search. That draft and the optional record replay are outside this run.
python - <<'PY'
from fit import save
from boundary.identify import earlier,pulse_space,origins,OUT
from boundary.design import archive,panels
codes=earlier('model')['tables']
edges=[(x,y) for y in codes for x in origins(codes,y)[1:]]
save(OUT/'history.json',archive(edges))
save(OUT/'panels.json',panels(codes,pulse_space(codes),edges))
PY
python -m boundary.instrument
python -m boundary.live
python -m boundary.budget
python -m boundary.robust
sha256sum -c boundary/REPLAY.sha256
python -m unittest -q boundary.tests
