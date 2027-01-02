#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?supply a new destination directory}
mkdir "$out"
gcc -std=c11 -Wall -Wextra -Werror -O2 -fopenmp "$here/timing.c" -o "$out/timing"
for seed in 852013 852041
do
    "$out/timing" "$seed" 20 > "$out/$seed.csv"
done
