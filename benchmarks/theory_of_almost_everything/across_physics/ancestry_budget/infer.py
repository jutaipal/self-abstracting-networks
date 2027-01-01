"""Budget arithmetic. Ratios, not population estimators. No sequencing of extra taxa."""
import csv, json
from decimal import Decimal as D, getcontext
from pathlib import Path
from direct import OUT,write

getcontext().prec=100
def read(f):
    with f.open() as fp:
        return list(csv.DictReader(fp,delimiter='\t'))

def run():
    summary=read(OUT/'summary.tsv')
    cols=read(OUT/'columns.tsv')
    def get(name,kind='observed',data=summary):
        a,=[r for r in data if r['panel']==name and r['condition']==kind]
        return a
    def select(name,kind='observed'):
        return get(name,kind,cols if name in ['insect','genera','plant','yeast'] else summary)
    strategies=['packed','standalone','base','fixed_phase','fixed_local','fixed_joint','unguarded','hasa','oracle']
    merged=[]
    for kind in ['observed','shuffle']:
        panels=[select(p,kind) for p in ('insect','plant','yeast','mammals')]
        n=sum(int(r['bp']) for r in panels)
        assert n==int(get('core',kind)['bp'])
        for a in strategies+['phase_markers_local_regions']:
            def cost(r):
                mode=a
                if a=='phase_markers_local_regions':
                    mode='fixed_local' if r['panel']=='mammals' else 'fixed_phase'
                return int(r[mode+'_bytes'])
            size=sum(map(cost,panels))
            merged.append(dict(condition=kind,method=a,bp=n,bytes=size,bits_per_base=round(8*size/n,8)))
    write(OUT/'combined.tsv',merged)
    # Check stream reconstruction against hashes of targets before column encoding.
    digest={r['panel']:r['target_sha256'] for r in read(OUT/'checks.tsv') if r['condition']=='observed'}
    total=length=0
    with (OUT/'streams.tsv').open() as stream:
        for name,count,bases,size,arc,decoded in csv.reader(stream,delimiter='\t'):
            assert digest[name]==decoded
            total+=int(size)
            length+=int(bases)
    assert total==next(r['bytes'] for r in merged if r['condition']=='observed' and r['method']=='hasa')
    assert length==n
    assert all(int(select(p,'shuffle')['adopted'])==0 for p in ('insect','plant','yeast','mammals'))
    def ratio(panel,mode='hasa'):
        if panel=='raw': return D(1)
        r=select(panel)
        return 4*D(r[mode+'_bytes'])/D(r['bp'])
    def year(yrs):
        return D(yrs)*D('365.25')*86400
    ticks=int(year('13.8e9')/D('5.391247e-44'))
    b=ticks.bit_length()
    delta=b+2*(b.bit_length()-1)
    assert b==203 and delta==217
    # Exhaustively check a small reversible clock. On the full state it is a permutation,
    # on the observation it loses the top bit. Replacing +1 by identity further limits reach.
    for bits in range(1,8):
        for T in [0,1,3,7,15]:
            clock=range(T+1)
            for seeds in [1,2,4,8]:
                targets={(s+t)%(1<<bits) for s in range(seeds) for t in clock}
                assert len(targets)<=seeds*(T+1)
    sizes={q['target']:q for q in read(Path(__file__).resolve().parent.parent/'genome_budget/scale.tsv')}
    scenarios=[]
    for lens in ['assembly_mean_Mbp','matched_estimate_Mbp','broader_mean_Mbp']:
        raw={g:D(sizes[lens+'_'+g]['decimal_PB']) for g in ['animals','plants','fungi','other_protists']}
        assert sum(raw.values())==D(sizes[lens+'_eukaryotes']['decimal_PB'])
        for scenario,animal,plant,fungus in [
            ('all_literal','raw','raw','raw'),
            ('animal_mammal_only','mammals','raw','raw'),
            ('cross_taxon','mammals','plant','yeast'),
            ('cross_taxon_close_pairs','close_pairs','plant','yeast'),
            ('marker_transfer','insect','plant','yeast'),
            ('marker_one_per_genus','genera','plant','yeast'),
            ('close_ape_pairs','human_chimp','plant','yeast')]:
            def pb(mode):
                return round(sum(raw[g]*ratio(p,mode) for g,p in
                    zip(raw,[animal,plant,fungus,'raw'])),6)
            scenarios.append(dict(lengths=lens,scenario=scenario,animal_proxy=animal,
                plant_proxy=plant,fungus_proxy=fungus,protist_proxy='raw',
                literal_PB=sum(raw.values()),base_PB=pb('base'),hasa_PB=pb('hasa'),oracle_PB=pb('oracle')))
    write(OUT/'scenarios.tsv',scenarios)
    human=read(OUT/'human.tsv')[0]
    h=int(sizes['CHM13_nuclear']['bp'])
    results=dict(seed=20270101,planck_intervals_at_nominal_age=str(ticks),tick_bits=b,delta_bits=delta,
        illustrative_law_bits=2929,law_plus_clock_fixed=2929+b,law_plus_clock_delta=2929+delta,
        human_bp=h,human_sample_fraction=float(human['bp'])/h,
        human_literal_MB=h/4e6,human_standalone_MB=h*int(human['standalone_bytes'])/int(human['bp'])/1e6,
        human_given_chimp_MB=h*int(human['hasa_bytes'])/int(human['bp'])/1e6,
        human_worst_case_seed_lower_bits=2*h-b,
        observed_block=float(get('block')['hasa_bpb']),
        rewire_19_better_or_tied=sum(int(get('block','rewire'+str(i))['hasa_bytes'])<=
                                     int(get('block')['hasa_bytes']) for i in range(1,20)),
        additional_PB_per_billion_3Mbp_at_literal=.75)
    (OUT/'arithmetic.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
if __name__=='__main__': run()
