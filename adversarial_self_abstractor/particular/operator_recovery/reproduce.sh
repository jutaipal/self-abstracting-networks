#!/usr/bin/env bash
# Run as nohup bash reproduce.sh > verification.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
dst=$(mktemp -d)
echo "Comparing tracked artifacts with a fresh build in $dst"
for item in pilot:raw noisy:noisy repair:repairs closure:closure; do
    src=${item%:*}
    data=${item#*:}
    nohup g++ -std=c++17 -Wall -Wextra -Wpedantic -O2 "$src.cpp" -o "$dst/$src"
    nohup "$dst/$src" > "$dst/$data.csv"
    cmp "$dst/$data.csv" "$data.csv"
    echo "$data.csv matches"
done
for report in summary noise_report repair_report closure_report; do
    nohup python3 "$report.py"
done
