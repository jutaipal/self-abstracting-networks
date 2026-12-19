import pandas as pd, numpy as np, math
from pathlib import Path
r=pd.read_csv('comparison.tsv',sep='\t')
r=r.set_index(['animal','level','control','threshold','motif'])
stages=[('fly','early'),('fly','higher'),('worm','early'),('worm','higher')]
labels={'bifan':'Bi-fans','share2':'Pairs sharing ≥2 targets','share1':'Pairs sharing ≥1 target','mutual':'Reciprocal pairs','shortcut':'Feedforward shortcuts','021C':'Open chains','030C':'Pure three-cycles','cycle':'All three-cycles','021D':'Open divergence','021U':'Open convergence','030T':'Pure feedforward triangles','share3':'Pairs sharing ≥3 targets','share5':'Pairs sharing ≥5 targets','111D':'Mutual dyad + incoming edge','111U':'Mutual dyad + outgoing edge','201':'Two linked mutual dyads','120D':'Common input to mutual pair','120U':'Common output of mutual pair','120C':'Cycle with one mutual dyad','210':'Five directed edges','300':'All six directed edges'}
def cell(v,weak=False):
    if not np.isfinite(v):return '<td>–</td>'
    val=np.clip(np.log2(max(.01,v))/2,-1,1)
    c='6,121,121' if val>0 else '214,109,43'
    return f'<td style="background:rgba({c},{.04+.34*abs(val):.3f})">{v:.2f}{"*" if weak else ""}</td>'
def grid(keys,control='degree',threshold=1,model='trained',compare=True):
    o='<div class="scroll"><table><thead><tr><th>Motif</th>'
    for a,l in stages:o+=f'<th colspan="{2 if compare else 1}">{a.title()} · {l}</th>'
    if compare:o+='<tr><th>Fold over baseline</th>'+('<th>Animal</th><th>'+{'init':'Initial','trained':'RNN','delta':'Δ weight'}[model]+'</th>')*4
    o+='</tr></thead><tbody>'
    for k in keys:
        o+=f'<tr><th>{labels[k]}'+(' <small>'+k+'</small>' if k[0].isdigit() else '')+'</th>'
        for a,l in stages:
            row=r.loc[(a,l,control,threshold,k)]
            o+=cell(row.fold,row.expected<5)
            if compare:o+=cell(row[model+'_fold'],row[model+'_avg_exp']*6<5)
        o+='</tr>'
    return o+'</tbody></table></div>'
def fold(a):
    return a.observed.sum()/a.expected.sum()
b=pd.read_csv('projections.tsv',sep='\t').query('metric=="bifan" and cut==1')
m=pd.read_csv('mlp.tsv',sep='\t').query('metric=="bifan"')
bridge=''
for name in ['fly','worm']:
    z=b[(b.animal==name)&(b['from']=='early')]
    bridge+='<tr><th>'+name.title()+'</th>'+''.join(cell(fold(y)) for y in [z[z.seed==0],z[z.seed>0],m[m.animal==name]])+'</tr>'
main=list(labels)[:8]
html="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shared targets in fly, worm and trained networks</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1060px;padding:4vw 3vw 80px;color:#192a36;font:17px/1.55 system-ui,sans-serif}h1,h2{font-family:Georgia,serif;line-height:1.12;font-weight:500;letter-spacing:-.025em}h1{font-size:clamp(36px,5vw,60px);margin:20px 0}h2{font-size:31px;margin:42px 0 15px}p{max-width:850px}header{border-top:5px solid #0a7370;padding-top:15px;color:#006962;font-size:13px;font-weight:700;letter-spacing:1.2px}.lead{font:22px/1.45 Georgia;color:#354859}.scroll{overflow:auto}table{border-spacing:3px;width:100%;font-size:14px;line-height:1.35;font-variant-numeric:tabular-nums}th,td{padding:9px 7px;text-align:center;white-space:nowrap}th{text-align:left;font-weight:600}thead th{text-align:center;color:#33495c;background:#edf2f4}thead th:first-child{text-align:left}tbody th{background:#f6f7f7}small,.note{color:#526574;font-size:14px}small{font-size:11px}summary{cursor:pointer;font-weight:600;color:#105b65}details{padding:12px 0;border-bottom:1px solid #dce3e7}a{color:#006962}strong{font-weight:650}.key{display:flex;flex-wrap:wrap;gap:15px;font-size:14px;margin-bottom:12px}.box{padding:3px 9px;border-radius:3px}aside{padding:13px 20px;background:#f2f6f7;border-left:4px solid #096f70;margin:20px 0}.two{display:grid;grid-template-columns:1fr 1fr;gap:24px}.two p{margin-top:5px}footer{margin-top:38px;padding-top:16px;border-top:2px solid #0a7370;font-size:14px}@media(max-width:680px){.two{grid-template-columns:1fr;gap:4px}th,td{padding:7px 5px}tbody th{position:sticky;left:0}}@media print{body{font-size:12px}table{font-size:10px}th,td{padding:4px}details{break-inside:avoid}*{print-color-adjust:exact}}
</style></head><body>
<header>CONNECTOME ANALYSIS &nbsp; / &nbsp; 19 DECEMBER 2026</header>
<h1>Who shares targets, and how often?</h1>
<p class="lead">In both animals, early circuits have more reciprocal connections and shared-target motifs than expected from neuron degrees. In the higher circuits, the number of distinct neuron pairs sharing two or more targets falls below expectation, even as the number of shared-target motifs rises above it.</p>
<aside><strong>One pair can make many bi-fans.</strong> If two neurons both contact ten of the same targets, they count as one pair and form 45 bi-fans. Each distinct choice of two common targets makes a bi-fan. This distinction explains the opposite directions in the first two rows.</aside>
<h2>Within each circuit</h2>
<p>Each number divides the observed count by the mean for rewired graphs with the same in-degree and out-degree at every node. Each RNN column pools six independently trained networks matched to that circuit’s size and edge count.</p>
<div class="key"><span class="box" style="background:#f3cfb5">Below 1 · depleted</span><span class="box" style="background:#eef2f3">1 · expected</span><span class="box" style="background:#a7d1d0">Above 1 · enriched</span></div>"""
html+=grid(main)+"""<p class="note">An asterisk marks fewer than five expected occurrences in the animal or across the six networks combined. A dash means the rewires gave zero expectation. Colour saturates at 0.25× and 4×. Open chains and pure cycles forbid additional edges among the three neurons. Shortcuts and all cycles allow additional edges.</p>
<div class="two"><div><strong>Higher fly circuits</strong><p>29,517 pairs shared at least two targets, compared with 46,486 expected. They formed 910,354 bi-fans against 292,509 expected. That gives 30.8 bi-fans per qualifying pair versus 6.3 in pooled rewires.</p></div>
<div><strong>Worm interneurons</strong><p>723 pairs shared at least two targets, compared with 769 expected. They formed 2,914 bi-fans against 1,910 expected. This gives 4.0 bi-fans per qualifying pair versus 2.5 in pooled rewires.</p></div></div>
<details><summary>All connected three-neuron patterns and shared-target counts</summary>"""+grid(list(labels))+"""</details>
<details><summary>Keep each neuron’s number of reciprocal partners</summary>"""+grid(main,'recip')+"""<p>The identities of reciprocal partners may change. Bi-fans remain enriched in all four circuits.</p></details>
<details><summary>Keep connections with at least three synapses and rematch ANN density</summary>"""+grid(main,threshold=3)+"""<p>The fly retains the contrast between shared-target pairs and bi-fans. The worm interneuron pair ratio reverses to 1.95× and its pure-cycle deficit disappears. Only one bi-fan remains in the worm sensory graph.</p></details>
<details><summary>Rank RNN connections by absolute change during training</summary>"""+grid(main,model='delta')+"""<p>About 83% of selected fly-sized RNN weights also ranked in the top set at initialisation. Ranking by weight change checks whether the main comparison obscures learned organisation. These graphs describe updates, not active synapses.</p></details>
<details><summary>Compare with RNNs at initialisation</summary>"""+grid(main,model='init')+"""</details>
<h2>How anatomy changes the comparison</h2>
<p>In the fly, 75.3% of higher-circuit bi-fans have two Kenyon cells as senders. Early circuits show a different concentration, with two local neurons supplying 62.0%. Keeping each neuron’s connections to and from each cell class and hemisphere explains much of the higher-circuit excess.</p>
<div class="scroll"><table><thead><tr><th>Fly bi-fans</th><th>Degree</th><th>+ side</th><th>+ class</th><th>+ class and side</th></tr></thead><tbody>"""
for l in ['early','higher']:
    html+='<tr><th>'+l.title()+'</th>'+''.join(cell(r.loc[('fly',l,c,1,'bifan')].fold) for c in ['degree','side','class','both'])+'</tr>'
html+="""</tbody></table></div>
<p>Under the combined control, early reciprocity remains 2.12× and higher reciprocity becomes 1.01×. The residual higher bi-fan ratio of 1.10× is smaller than the early 1.86×. Anatomical proximity and developmental lineage can still contribute. At the whole-graph scale, degree-only bi-fan ratios were 8.35× for fly and 2.09× for worm. These also reflect connections between circuits.</p>
<h2>Between early and higher circuits</h2>
<p>For connections going from the early population to the higher one, bi-fans are enriched in both animals. The matching in artificial networks uses the strongest weights between hidden layers. We included both stacked recurrent networks and feedforward ReLU classifiers.</p>
<div class="scroll"><table><thead><tr><th>Bi-fans</th><th>Animal</th><th>RNN</th><th>Feedforward</th></tr></thead><tbody>"""+bridge+"""</tbody></table></div>
<p>Fly primary sensory neurons projecting to early relays give 3.42×. Primary sensory neurons have no incoming axon-to-dendrite connections here, so their internal recurrence cannot be estimated.</p>
<h2>Patterns selected by autoseed_graph</h2>
<p>The cell-labelled search counted the minimum number of distinct neurons observed in any motif role, grouping equivalent roles. This limits the effect of repeatedly counting a single hub. Each example is a candidate selected after searching the data.</p>
<ul>
<li><strong>Worm.</strong> Two reciprocally connected sensory neurons converge on one interneuron. Support was 27 against 1.49 expected. Extending this motif to a reciprocally connected pair of interneurons gave 21 against 0.90.</li>
<li><strong>Fly sensory circuit.</strong> Two sensory neurons both contact two projection neurons, with one projection neuron also contacting the other. Support was 10 against 0.71 expected.</li>
<li><strong>Fly higher circuit.</strong> One convergence neuron contacts another both directly and through a mushroom-body feedback neuron. Support was 10 against 4.24 expected. A mushroom-body feedforward neuron contacting the sender extends this pattern to four neurons, with support 5 against 1.06.</li>
</ul>
<p class="note">The search used 49 degree-preserving rewires within source and target classes, one synapse for worm and three for fly. Growth from three to four nodes used support ≥5 and the package’s screening score ≥2. The search scores do not provide corrected significance tests.</p>
<h2>Scope and limits</h2>
<p><strong>Animals.</strong> Winding et al. larval fly axon-to-dendrite matrix, 2,952 indexed neurons and 63,518 directed edges after removing loops. Early relays contain 468 local and projection neurons, including somatosensory projection neurons. The 482 higher neurons comprise Kenyon cells, mushroom-body input, output, feedback and feedforward cells, and convergence neurons. Varshney et al. worm chemical graph, 279 neurons and 2,194 edges. The two primary groups contain 76 exclusively sensory neurons and 82 exclusively interneurons. The sum of common targets over all sender pairs is fixed by target in-degrees, so the sharing statistics are mathematically related. The selected populations serve as functional proxies for stages. The populations are not homologous.</p>
<p><strong>Artificial networks.</strong> Six two-layer tanh RNNs and six two-hidden-layer ReLU networks per size learned the same handwritten digits. RNNs read one row per time step. We retained the largest off-diagonal absolute recurrent weights per layer, then refitted all parameters for ten epochs at fixed recurrent support. Mean held-out accuracy after refitting was 93.7% for fly sizes and 95.4% for worm sizes. Immediately after pruning it was 20.7% and 26.0%. Dense between-layer weights remained trainable. Dense ReLU classifiers averaged 98.4% for fly sizes and 97.3% for worm sizes. Between-layer results describe thresholded weights, with no retraining after that separate cut.</p>
<p><strong>Uncertainty.</strong> Primary biological comparisons use 199 independent restarts of directed edge swaps, with 15 proposals per edge. Each trained RNN has 39 reference graphs. Pooling sums observations and sums expected counts before dividing. Reference graphs estimate sensitivity to a wiring model. They do not replicate animals, and finite swaps cannot guarantee mixing. Motifs overlap and the contrasts are exploratory. A graph alone cannot identify a learned abstraction, functional sign, or a causal effect of training.</p>
<footer>Sources &nbsp; <a href="https://doi.org/10.1126/science.add9330">Winding et al. (2023)</a> · <a href="https://github.com/brain-networks/larval-drosophila-connectome/tree/15e065f5c29f08c96ccd64ea8fe0f51510629009">Fly matrices</a> · <a href="https://doi.org/10.1371/journal.pcbi.1001066">Varshney et al. (2011)</a> · <a href="https://github.com/openworm/VarshneyEtAl2011/tree/3c684013b636d356b133a9bda09fbe27b79b7cbb">Worm matrices</a> · <a href="https://github.com/jutaipal/autoseed_graph/tree/08460c38b4cc6fc7565bd2eaf9342581ef7e904d">autoseed_graph 0.1.3</a></footer></body></html>"""
Path('../connectome-motifs.html').write_text(html)
