#!/bin/bash
cd "$(dirname "$0")"
python3 pilot.py shared 900 3 1500 0.0002 0.3 dev_0.0002.tsv none,learned
python3 pilot.py shared 900 3 1500 0.001 0.3 dev_0.001.tsv none,learned
python3 pilot.py shared 1000 16 1500 0.001 0.3 res_shared.tsv
python3 pilot.py private 2000 8 1500 0.001 0.3 res_private.tsv
python3 pilot.py perm 3000 8 1500 0.001 0.3 res_perm.tsv
python3 pilot.py shared 1000 16 1500 0.001 0.1 res_a01.tsv inhibit,excite,learned
python3 pilot.py shared 1000 16 1500 0.001 0.9 res_a09.tsv inhibit,excite,learned
python3 pilot.py shared 900 3 1500 0.001 0.3 repeat.tsv none,learned
cmp repeat.tsv dev_0.001.tsv && echo REPEAT_IDENTICAL
python3 pilot_fine.py shared 1000 16 500 0.001 0.3 fine_shared.tsv
python3 pilot_fine.py private 2000 8 200 0.001 0.3 fine_private.tsv
python3 analyze.py > analysis.txt 2>&1
python3 fine.py > fine.txt
zip -q latency_lateral_pilot.zip *.py *.sh *.tsv *.txt *.md
echo ALLDONE
