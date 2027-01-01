"""Literature arithmetic. Base counts only, no sequence data or model fitting."""
from pathlib import Path
from decimal import Decimal as D
import csv
import json
import math

ROOT=Path(__file__).resolve().parent


def write(name,rows):
    with Path(name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def record(name,n):
    assert isinstance(n,int) and n>=0
    return dict(target=name,bp=n,bits=2*n,bytes_rounded_up=(n+3)//4,
                decimal_PB=str(D(n)/4/10**15))


def run():
    with (ROOT/"inputs.tsv").open() as f:
        groups=list(csv.DictReader(f,delimiter="\t"))
    assert 36400+27500==int(groups[-1]["count"])
    total=sum(int(r["count"]) for r in groups)
    assert total==8742900
    nuclear=3054815472
    mito=16569
    rows=[record("CHM13_nuclear",nuclear),record("CHM13_nuclear_plus_mt",nuclear+mito),
          record("two_nuclear_copies_at_CHM13_length",2*nuclear)]
    scenarios={}
    for col in ("assembly_mean_Mbp","matched_estimate_Mbp","broader_mean_Mbp"):
        vals=[]
        for row in groups:
            size=row[col] if row[col]!="NA" else row["matched_estimate_Mbp"]
            bp=int(D(size)*10**6)*int(row["count"])
            vals.append(bp)
            rows.append(record(col+"_"+row["group"],bp))
        rows.append(record(col+"_eukaryotes",sum(vals)))
        scenarios[col]=sum(vals)
    euk=scenarios["assembly_mean_Mbp"]
    # The published cellular counts are uncertain and depend on the unit.
    # Use a common round size for comparison, including extremes as stress tests.
    cell=3000000
    for count in (2200000,4300000,10**8,10**9,10**12):
        rows.append(record("additional_microbes_"+str(count),cell*count))
        rows.append(record("euk_plus_microbes_"+str(count),cell*count+euk))
    rows.append(record("biomass_based_physical_copies",53*10**36))
    write("scale.tsv",rows)
    # A code with known lengths and fixed four-letter alphabet has 4^n messages.
    # N distinct binary functions on all inputs require log2(N) lookup bits.
    for n in range(1,7):
        assert math.log2(4**n)==2*n
        assert (2**(4**n)).bit_length()-1==4**n
    assert 2**23 < total <= 2**24
    assert rows[0]["bits"]==6109630944 and rows[0]["bytes_rounded_up"]==763703868
    assert rows[-1]["bits"]==106*10**36
    assert euk==sum(int(r["bits"]) for r in rows if r["target"].startswith("assembly_mean_Mbp_")
                        and not r["target"].endswith("eukaryotes"))//2
    # Published AGC data are measured byte sizes, not base counts. No reuse of
    # within-human ratios for distinct species.
    data=dict(
        eukaryote_count=total,uniform_id_bits=(total-1).bit_length(),
        prokaryote_size_assumption_bp=cell,
        prokaryote_count_matching_assembly_total=math.ceil(euk/cell),
        AGC_published=dict(human_assemblies=96,input_GB=293.2,archive_GB=1.45,
                           incremental_MB_block_one=[20,25],incremental_MB_block_fifty=[5,8]),
        AGC_decimal_bits=1450000000*8,
        AGC_incremental_bits_block_fifty=[5000000*8,8000000*8],
        one_percent_of_assembly_total_TB=str(D(euk)/4/100/10**12),
        illustrative_extra_saving_at_0_001_bit_per_bp_TB=str(D(euk)/8000/10**12))
    Path("checks.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data))


if __name__=="__main__":run()
