"""Make a review queue after the freeze. Scores never feed back into the learner."""
import statistics
from inputs import dump,load,save,sha
from papers import screen


def triage(r):
    # Exploratory screen only, no discovery threshold or priority claim.
    return (r['gain']>0 and r['saved_bits']>0 and r['wins']>len(r['block_sums'])/2
            and r['rmse']['sift']<r['rmse']['rotated'] and len(r['block_sums'])>=8)


def finish(root,cache,sources,offline):
    scores=load(root/'scores.json')
    lock=load(root/'seal.json')
    if scores['seal']!=sha(dump(lock)):
        raise ValueError('invalid freeze')
    data=scores['rows']
    costs={}
    priors={}
    for a in ['off','on']:
        used=[load(p) for p in sorted((root/a).glob('*.cost'))]
        costs[a]=dict(n=len(used),cpu_s=round(sum(c['cpu_seconds'] for c in used),3),
                      peak_worker_mib=round(max(c['peak_kib'] for c in used)/1024,1))
    for k in sources:
        q=load(root/'prior'/(k+'.json'))
        priors[k]=dict(titles=len(q['items']),error=q.get('error'),source=q['source'])
    # Separate predictive wins, net code savings, and bibliographic proximity.
    # Keep a negative or inconclusive result for every task.
    shortlist=sorted((r for r in data if r['gain']>0 and r['model']['lags']),
        key=lambda r:(not triage(r),r['adjusted'],-r['saved_bits'],-r['gain'],r['id'],r['h'],r['arm']))
    matched={}
    for r in shortlist:
        key=r['id'],r['family']
        if key not in matched and len(matched)<16:
            matched[key]=screen(root,key[0],sources[key[0]],key[1],offline)
    for r in data:
        r['screen']=triage(r)
        r['literature']=matched.get((r['id'],r['family']),dict(status='not searched',matches=[]))
    # Prioritise evidence, then plausible gaps over close precedents.
    # Insufficient coverage never increases a finding's rank.
    rank={'manual review':0,'possible precedent':1,'unresolved':2,'not searched':3}
    shortlist.sort(key=lambda r:(not r['screen'],r['adjusted']>.05,rank[r['literature']['status']],
                                -r['saved_bits'],-r['gain'],r['id'],r['h'],r['arm']))
    both={(r['id'],r['h'],r['arm']):r for r in data}
    comparisons=[]
    for r in data:
        if r['arm']!='off':
            continue
        on=both[r['id'],r['h'],'on']
        a,b=r['rmse']['sift'],on['rmse']['sift']
        comparisons.append(dict(id=r['id'],h=r['h'],off=a,on=b,change_pct=100*(a-b)/max(a,1e-12),
            hints=on['prior'],changed=on['model']!=r['model']))
    effects=[r['change_pct'] for r in comparisons]
    stats={}
    for a in ['off','on']:
        rows=[r for r in data if r['arm']==a]
        stats[a]=dict(tasks=len(rows),beat_reference=sum(r['gain']>0 for r in rows),
            shorter=sum(r['saved_bits']>0 for r in rows),screen=sum(r['screen'] for r in rows),
            adjusted_screen=sum(r['screen'] and r['adjusted']<=.05 for r in rows),
            nonlinear=sum(r['sc_installed'] for r in rows),
            sc_improves=sum(r['rmse']['sift']<r['rmse']['linear'] for r in rows),
            memory_improves=sum(r['rmse']['linear']<r['rmse']['solo'] for r in rows),
            memory_hurts=sum(r['rmse']['linear']>r['rmse']['solo'] for r in rows))
    summary=dict(sources=len(sources),backend=scores['backend'],costs=costs,prior=priors,
        stats=stats,pairs=len(effects),on_wins=sum(x>0 for x in effects),
        off_wins=sum(x<0 for x in effects),ties=effects.count(0),
        median_improvement_pct=statistics.median(effects),with_hints=sum(bool(r['hints']) for r in comparisons),
        review_queries=len(matched),review_failures=sum(bool(x['error']) for x in matched.values()))
    save(root/'summary.json',summary)
    save(root/'paired.json',comparisons)
    save(root/'corpus.json',dict(sources=sources,entries=data,seal=scores['seal']))
    # The scheduling file proposes follow-up work. It cannot order new experiments.
    save(root/'review_queue.json',[dict(id=r['id'],arm=r['arm'],h=r['h'],method=r['family'],
        status=r['literature']['status'],screen=r['screen'],gain=r['gain'],
        saved_bits=r['saved_bits'],matches=r['literature']['matches']) for r in shortlist])
    lines=['# SIFT morning report','',
        f"{len(sources)} series, {len(effects)} paired forecasts. EKI-on had lower future RMSE in "
        f"{summary['on_wins']} pairs, EKI-off in {summary['off_wins']}, with {summary['ties']} ties.",
        f"Median relative improvement with EKI was {summary['median_improvement_pct']:.2f}%. "
        f"{summary['with_hints']} pairs received nonempty literature hints.",
        '', '## Evidence and controls','',
        '| Arm | Tests | Beat best baseline | Net compression | Passed screen | Adjusted screen | SC terms retained |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a,s in stats.items():
        lines.append(f"| {a} | {s['tasks']} | {s['beat_reference']} | {s['shorter']} | {s['screen']} | "
                     f"{s['adjusted_screen']} | {s['nonlinear']} |")
    lines+=['','Each target is predicted from earlier observations. Horizons within a series overlap. '
        'The screen requires lower error than persistence, dense ridge and any seasonal comparator, '
        'a shorter residual code after model charge, lower error than the rotated control and '
        'a majority of winning blocks among at least eight. The adjusted column also requires '
        'a sign-flip score after Bonferroni correction of at most 0.05. Dependence can still invalidate it.',
        '', '## Reading queue','',
        f"{len(matched)} title searches with {summary['review_failures']} incomplete. "
        'These are predictive leads. Title overlap cannot establish novelty or causality. '
        'Prior exposure includes all papers in the EKI input. Check independent data and full papers.','']
    if not any(r['screen'] for r in data):
        lines+=['**No result passed the full screen.** The entries below are diagnostics.','']
    seen=set()
    for r in shortlist:
        k,h,a=r['id'],r['h'],r['arm']
        if (k,a) in seen or len(seen)>=10:
            continue
        seen.add((k,a))
        info=r['literature']
        lines+=[f"### {k} · horizon {h} · EKI {a}",'',
            f"{'Screened lead' if r['screen'] else 'Diagnostic'}. {r['family'].capitalize()} candidate "
            f"using lags {r['model']['lags']}. RMSE improved {r['gain']:.2f}% over {r['reference']}. "
            f"Net savings {r['saved_bits']} bits. Adjusted score {r['adjusted']:.3g}. "
            f"Literature status **{info['status']}**.",'']
        for item in info['matches'][:2]:
            title=item['title'].replace('[','(').replace(']',')').replace('\n',' ').replace('<','&lt;')
            lines+=['* ['+title+']('+item['url'].replace(')','%29')+')'+
                    (' (also supplied to EKI)' if item['used_by_eki'] else '')]
        lines.append('')
    if data and 'field' in data[0]:
        from field import leaderboard,display
        board=leaderboard(data)
        save(root/'three_way.json',board)
        lines+=display(board)
    lines+=['## Reproducibility','',f"Observation and residue directory `{cache}`. "
        'All source series were reconstructed exactly, including the missingness masks. '
        'The residue is what this model left unexplained. Other models may compress it.',
        '', 'See `corpus.json`, `paired.json`, `summary.json`, `evidence.json`, '
        '`review_queue.json` and the arm-specific fits. Rejected proposals remain in those fits.','']
    from packet import bundle
    bundle(root,cache,'\n'.join(lines))
    print('Report ready',root/'REPORT.md',flush=True)
