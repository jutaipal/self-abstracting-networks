#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
(cd .. && bash prepare.sh)
mkdir -p raw
while read -r name url; do
    if [[ ! -f "raw/$name" ]]; then
        curl --retry 2 -fsSL "$url" -o "raw/$name.tmp"
        mv "raw/$name.tmp" "raw/$name"
    fi
done <<'SOURCES'
pantheon.dat https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat
sparc.zip https://astroweb.case.edu/SPARC/Rotmod_LTG.zip
Chwirut1.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Chwirut1.dat
Misra1a.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat
Thurber.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Thurber.dat
Bennett5.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Bennett5.dat
Nelson.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Nelson.dat
Roszman1.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Roszman1.dat
Kirby2.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Kirby2.dat
Hahn1.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Hahn1.dat
Eckerle4.dat https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Eckerle4.dat
sunspots.csv https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/sunspot.year.csv
mauna.txt https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt
ame.txt https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt
cmb.txt https://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID=COM_PowerSpect_CMB-TT-binned_R3.01.txt
cmsd.csv https://opendata.cern.ch/record/303/files/dimuon.csv
SOURCES
sha256sum -c INPUTS.sha256
