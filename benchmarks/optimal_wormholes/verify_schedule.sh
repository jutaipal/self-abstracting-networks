#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-schedule_replay}
mkdir -p "$out"
out=$(cd "$out" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
log="$out/verification.txt"
nohup lean --version > "$log" 2>&1
nohup bash build_schedule.sh "$build" >> "$log" 2>&1
export LEAN_PATH="$build"
nohup lean -DwarningAsError=true -o "$build/ScheduleEconomic.olean" ScheduleEconomic.lean >> "$log" 2>&1
nohup lean -DwarningAsError=true ScheduleAudit.lean > "$out/axioms.txt" 2>&1
nohup python3 check_schedule_audit.py "$out/axioms.txt" >> "$log" 2>&1
for name in examples partitions grid; do
  nohup "$build/schedule" "$name" > "$out/$name.tsv" 2>> "$log"
  nohup "$build/schedule" "$name" > "$build/$name.tsv" 2>> "$log"
  cmp "$build/$name.tsv" "$out/$name.tsv"
done
echo "All compiled runs identical" >> "$log"
nohup python3 check_schedule.py "$out" >> "$log" 2>&1
nohup lean -DwarningAsError=true --run ScheduleEconomicGrid.lean > "$out/economic.tsv" 2>> "$log"
nohup lean -DwarningAsError=true --run ScheduleEconomicGrid.lean > "$build/economic.tsv" 2>> "$log"
cmp "$out/economic.tsv" "$build/economic.tsv"
nohup python3 check_economic.py "$out" >> "$log" 2>&1
cat "$log"
