"""Optional provenance audit against the original PDF, page 203 (printed 182)."""
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from decimal import Decimal

URL="https://pure.tudelft.nl/ws/portalfiles/portal/121753588/Spin_Qubits_in_Silicon_and_Germanium.pdf"
SHA="3e39b8dacdc95fc694b6e47ec696cfdda9ec6aa0dbc021b5e65e1bd3248d81a1"


def main():
    assert __debug__
    pdf = (Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else
           subprocess.check_output(["curl","-fsSL","--retry","2",URL]))
    assert hashlib.sha256(pdf).hexdigest()==SHA
    raw = subprocess.check_output(["pdftotext","-layout","-f","203","-l","203","-","-"],
                                  input=pdf).decode()
    assert "Table 10.5:" in raw
    rows=[]
    for line in raw.splitlines():
        if line.strip().startswith("1-F") and "±" in line:
            rows.append([(int(Decimal(x)*10000),int(Decimal(y)*10000))
                         for x,y in re.findall(r"(\d+\.\d+)\s*±\s*(\d+\.\d+)",line)])
    assert list(map(len,rows))==[4,3,3,3,3,2]
    with Path(__file__).with_name("table105.csv").open() as f:
        data = {(r["type"],int(r["target"]),int(r["partner"])):
                (int(r["error_ppm"]),int(r["fit_ppm"])) for r in csv.DictReader(f)}
    for i in range(1,5):
        assert rows[0][i-1]==data["single",i,0]
        for target,entry in zip([k for k in range(1,5) if k!=i],rows[i]):
            if {target,i} in ({1,2},{3,4}):
                assert data["combined",12 if i<=2 else 34,0]==entry
            else:
                assert data["pair",target,i]==entry
    assert rows[-1]==[data["four",12,34],data["four",34,12]]
    print("PDF SHA256 and all 18 infidelity and fit-error pairs verified, 16 distinct entries.")


if __name__=="__main__":
    main()
