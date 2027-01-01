"""Instantiate an SC composition on finite update tables and check it independently."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import csv
import json
import sys

from san.visionary import SemanticComposer, StructuralConcept
from san.hasa.urhasa import Language, Op

MAPS = tuple(p for p in product(range(2),repeat=4) if sum(p)==2)
FINE = tuple(product(range(4),repeat=4))
COARSE = tuple(product(range(2),repeat=2))
GATE = 'P(F(x)) = G(P(x)) for every state x'


def blueprint():
    fine = StructuralConcept("micro","science","discrete_atomic","fast_micro",
        "branched_tree",0.5,0.5,0.5,injectable_motifs=("within-fibre state choice",))
    coarse = StructuralConcept("macro","science","hierarchical","slow_macro",
        "branched_tree",0.5,0.5,0.5,macro_invariants=("preserve the large-scale update",))
    return SemanticComposer().compose(base=coarse, inject=[fine], mode="nested_inject",
                                      context_gate=GATE, target_medium="science")


def executable(table):
    language = Language.finite("law", range(len(table)), [Op("step",1,table.__getitem__)])
    return tuple(language.evaluate(("step",0),x) for x in range(len(table)))


@dataclass(frozen=True)
class Binding:
    # SC selects the roles. This adapter supplies table semantics and checks
    # the proposed equality. It is deliberately separate from SC's heuristics.
    base: str
    injection: str

    @classmethod
    def compile(cls, plan):
        if (plan.mode!="nested_inject" or len(plan.injected_concepts)!=1 or
                plan.context_gates!=['Active gate: '+GATE]):
            raise ValueError("unsupported composition")
        return cls(plan.base_concept.name,plan.injected_concepts[0].name)

    def valid(self, registry):
        f,g = registry[self.injection],registry[self.base]
        if (len(f),len(g))!=(4,2):
            raise ValueError("wrong carrier for a role")
        return tuple(i for i,p in enumerate(MAPS) if all(p[f[x]]==g[p[x]] for x in range(4)))


def direct_test(f,g):
    """Independent oracle. Build each induced law from equivalence classes."""
    result=[]
    for i,p in enumerate(MAPS):
        next_sets = [{p[f[x]] for x in range(4) if p[x]==y} for y in (0,1)]
        if next_sets==[{g[0]},{g[1]}]:
            result.append(i)
    return tuple(result)


def literal(f,g):
    return ''.join(f'{x:02b}' for x in f)+''.join(map(str,g))


def nested(f,g,i):
    # 1 tag + 3 map + 2 coarse-law + 4 within-fibre choices.
    p=MAPS[i]
    bits='1'+f'{i:03b}'+''.join(map(str,g))
    for x in range(4):
        permitted=[a for a in range(4) if p[a]==g[p[x]]]
        bits+=str(permitted.index(f[x]))
    return bits


def unpack(bits):
    if bits[0]=='0':
        assert len(bits)==11
        return tuple(int(bits[j:j+2],2) for j in (1,3,5,7)),tuple(map(int,bits[9:]))
    assert len(bits)==10
    p=MAPS[int(bits[1:4],2)]
    g=tuple(map(int,bits[4:6]))
    f=tuple([a for a in range(4) if p[a]==g[p[x]]][int(bits[6+x])] for x in range(4))
    return f,g


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    plan=blueprint()
    binding=Binding.compile(plan)
    assert not plan.has_formal_guarantee
    (out/'blueprint.json').write_text(json.dumps(plan.to_dict(),indent=2,sort_keys=True)+'\n')
    rows=[]
    fine=[executable(f) for f in FINE]
    coarse=[executable(g) for g in COARSE]
    assert fine==list(FINE) and coarse==list(COARSE)
    valid=[]
    mismatches=mergers=0
    for f,g in product(fine,coarse):
        ids=binding.valid({'micro':f,'macro':g})
        mismatches+=int(ids!=direct_test(f,g))
        assert mismatches==0
        if ids:
            valid.append((f,g))
        reversible=len(set(f))==4
        if reversible and ids:
            mergers+=int(g[0]==g[1])
            assert mergers==0
        raw='0'+literal(f,g)
        assert unpack(raw)==(f,g)
        packets=[nested(f,g,i) for i in ids]
        assert all(unpack(t)==(f,g) for t in packets)
        packet=packets[0] if ids else raw
        rows.append(dict(fine=''.join(map(str,f)),coarse=''.join(map(str,g)),
            reversible=int(reversible),bridges=len(ids),valid_ids=','.join(map(str,ids)),
            literal_bits=len(raw)-1,tagged_raw_bits=len(raw),chosen_bits=len(packet),packet=packet))

    # A single codebook for exactly the same set of admissible pairs.
    # Its decoder can enumerate the pairs from the shared finite specification.
    width=(len(valid)-1).bit_length()
    for r,(f,g) in zip(rows,product(fine,coarse)):
        if r['bridges']:
            joint='1'+format(valid.index((f,g)),f'0{width}b')
            assert valid[int(joint[1:],2)]==(f,g)
        else:
            joint='0'+literal(f,g)
            assert unpack(joint)==(f,g)
        r.update(joint_bits=len(joint),joint_packet=joint)

    with (out/'tables.tsv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    # Fine state = two bits (a,b). Step swaps the bits. Keep only a.
    swap=(0,2,1,3)
    p=MAPS.index((0,0,1,1))
    def available(f):
        return [list(g) for g in COARSE if p in binding.valid(dict(micro=f,macro=g))]
    strides=[available(swap),available(tuple(swap[x] for x in swap))]
    assert strides==[[],[[0,1]]]
    report=dict(all_pairs=len(rows),possible_maps=MAPS,consistent_pairs=len(valid),
        incompatible_pairs=len(rows)-len(valid),consistent_triples=sum(r['bridges'] for r in rows),
        multiple_valid_maps=sum(r['bridges']>1 for r in rows),
        reversible_pairs=sum(r['reversible'] for r in rows),
        reversible_consistent=sum(r['reversible'] and r['bridges']>0 for r in rows),
        reversible_to_merging=mergers,swap_coarse_laws_by_stride=strides,
        consistent_nested_bits=10,consistent_joint_rank_bits=1+width,
        mean_nested_bits=sum(r['chosen_bits'] for r in rows)/len(rows),
        mean_joint_bits=sum(r['joint_bits'] for r in rows)/len(rows),
        mean_untagged_literal_bits=10,mean_tagged_literal_bits=11,
        blueprint_count=1,independent_oracle_mismatches=mismatches)
    (out/'scales.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,sort_keys=True))


if __name__=='__main__':
    main(Path(sys.argv[1]))
