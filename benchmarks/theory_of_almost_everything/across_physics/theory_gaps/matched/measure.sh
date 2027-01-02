#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?supply a new destination directory}
mkdir "$out"
gcc -std=c11 -Wall -Wextra -Werror -O2 "$here/controller.c" -o "$out/controller"
for run in first repeat
do
    for seed in 862013 862041
    do
        "$out/controller" "$seed" > "$out/${run}_$seed.csv"
    done
done
