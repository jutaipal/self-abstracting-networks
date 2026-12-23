#!/bin/bash
# Usage: nohup /path/to/run.sh > run.log 2>&1 &   (about 18 min on 2 CPU cores; overwrites results/)
set -e
cd "$(dirname "$0")"; mkdir -p results
python3 pilot_hebb.py shared 1100 16 1500 0.001 0.3 results/shared_a03.tsv
python3 pilot_hebb.py shared 1100 16 1500 0.001 0.9 results/shared_a09.tsv
python3 pilot_hebb.py private 2100 8 1500 0.001 0.3 results/private_a03.tsv
python3 pilot_hebb.py private 2100 8 1500 0.001 0.9 results/private_a09.tsv
python3 pilot_hebb.py perm 3100 8 1500 0.001 0.3 results/perm_a03.tsv
python3 analyze_hebb.py results > results/analysis.txt
rm -f hebbian_results.zip; python3 -m zipfile -c hebbian_results.zip results
echo ALLDONE
