#!/usr/bin/env bash
set -euo pipefail
# Run here. No Ritz wavelengths, energy fields, or fitted constants downloaded.
mkdir -p raw deps/san/{guards,hasa}
for s in H Li Na K Rb Cs Be Mg Ca Sr Ba; do
    case "$s" in
        H|Li|Na|K|Rb|Cs) ion=I;;
        *) ion=II;;
    esac
    if [[ ! -f "raw/$s.tsv" ]]; then
        curl -fsSL --retry 2 "https://physics.nist.gov/cgi-bin/ASD/lines1.pl?spectra=$s+$ion&output_type=0&unit=1&de=0&format=3&line_out=3&en_unit=0&output=0&page_size=15&show_obs_wl=1&unc_out=1&bibrefs=1&conf_out=on&term_out=on&J_out=on&allowed_out=1&forbid_out=1&show_av=3" -o "raw/$s.tsv.tmp"
        mv "raw/$s.tsv.tmp" "raw/$s.tsv"
    fi
done
for path in san/hasa/director.py san/guards/kraft.py; do
    if [[ ! -f "deps/$path" ]]; then
        curl -fsSL --retry 2 "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/193c2b07de6fbcbedda903d23b53f975a0735b89/$path" -o "deps/$path.tmp"
        mv "deps/$path.tmp" "deps/$path"
    fi
done
sha256sum -c INPUTS.sha256
touch deps/san/__init__.py deps/san/hasa/__init__.py deps/san/guards/__init__.py
