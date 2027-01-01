"""Vector plates and text for the collaborator brief. Run in the pathways directory."""
import json,sys,hashlib,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as color
from reportlab.lib.utils import simpleSplit
for f,n in [('R','Regular'),('B','Bold')]:
    fm.registerFont(TTFont(f,'/usr/share/fonts/truetype/liberation/LiberationSans-'+n+'.ttf'))
for ch in 'Σ−Δ²×→≤τ':
    assert ord(ch) in fm.getFont('R').face.charWidths
c=Canvas(sys.argv[1],pagesize=(612,792),invariant=1)
c.setTitle('From the fly eye to a motor neuron | Equations and tests')
c.setAuthor('Self-abstracting networks research • generated with OpenAI Codex')
c.setSubject('Research question in the original request — “but also i mean the whole brain, input from eye and action at muscle type thing?”')
root=Path('results')
A,Lv,S,F,W=[json.loads((root/(v+'.json')).read_text()) for v in ['adult','larva','stress','states','worm_states']]
D=A['domains'];M=D['ml'];L,R=54,558
K,T,B,O,G,Q,WHT='#222222','#006E67','#405F90','#966313','#42545A','#CFD9D9','#FFFFFF'
def box(x,y,w,h,col=WHT,stroke=None,th=.9):
    c.setFillColor(color(col));c.setLineWidth(th);c.setStrokeColor(color(stroke or col))
    c.rect(x,792-y-h,w,h,fill=1,stroke=int(stroke!=None))
def text(x,y,s,b=False,col=K,n=10,a=0):
    s=str(s);font='B' if b else 'R'
    w=fm.stringWidth(s,font,n)
    x-=a*w
    assert x>36 and x+w<577,(x,y,s)
    c.setFont(font,n);c.setFillColor(color(col));c.drawString(x,792-y,s)
def line(x,y,u,v,col=Q,th=.8,dash=False):
    c.setStrokeColor(color(col));c.setLineWidth(th)
    if dash:c.setDash(3,3)
    c.line(x,792-y,u,792-v)
    if dash:c.setDash()
def arr(path,col=K,th=1.2,dash=False):
    for (x,y),(u,v) in zip(path,path[1:]):line(x,y,u,v,col,th,dash)
    d=math.atan2(v-y,u-x);p=c.beginPath();p.moveTo(u,792-v)
    for t in (d+.49,d-.49):p.lineTo(u-6*math.cos(t),792-v+6*math.sin(t))
    p.close();c.setFillColor(color(col));c.drawPath(p,fill=1,stroke=0)
def circ(x,y,r,col=T,fill=WHT,th=1.25):
    c.setFillColor(color(fill));c.setStrokeColor(color(col));c.setLineWidth(th);c.circle(x,792-y,r,stroke=1,fill=1)
def op(x,y,s,col=T,r=14):
    circ(x,y,r,col);text(x,y+4,s,True,col,12,.5)
def para(y,s,to=None,x=L,w=504,step=13.7,n=10,col=K):
    for a in simpleSplit(s,'R',n,w):
        text(x,y,a,col=col,n=n);y+=step
    if to and y-step>to:print('check flow',page,s[:23],y-step,to)
    return y
def panel(y,s):text(L,y,s,True,T,13)
def start(p,tag,title,deck):
    global page
    page=p
    c.bookmarkPage(str(p));c.addOutlineEntry(title,str(p))
    text(L,42,'SELF-ABSTRACTING NETWORKS    /    '+tag.upper(),True,T)
    text(R,42,'1 January 2027',col=G,a=1);line(L,54,R,54,T,1.2)
    text(L,88,title,True,K,20)
    para(112,deck,145,n=11,step=15)
def end():
    line(L,741,R,741);text(L,760,'Visual pathways in Drosophila    /    Computational study',col=G)
    text(R,760,f'{page}   /   5',True,T,a=1);c.showPage()
def cell(x,y,w,h,title,sub,col=T):
    box(x,y,w,h,WHT,col,1.2);text(x+w/2,y+h/2-3,title,True,col,10,.5)
    text(x+w/2,y+h/2+11,sub,col=K,a=.5)
def table(y,cols,labels,rows,step=21):
    for i,row in enumerate([labels]+rows):
        for j,(x,s) in enumerate(zip(cols,row)):
            text(x,y+i*step,s,not i,B if not i else K,10,int(j>0))
        if i==0:line(L,y+6,R,y+6)
    line(L,y+len(rows)*step+7,R,y+len(rows)*step+7)
def link(x,y,s,url):
    text(x,y,s,col=B,n=9.6);c.linkURL(url,(x,792-y-3,x+fm.stringWidth(s,'R',9.6),792-y+10))
def ref(y,s,doi):link(L,y,s+'   •   '+doi,'https://doi.org/'+doi)
start(1,'Adult male fly','From the fly eye to a motor neuron',
 'We turned published fly wiring routes into equations that predict how each visual input contributes to motor drive. Simplifying the equations revealed a pair of eye inputs that could put the model to a test.')
box(L,155,504,53,'#F2F5F5')
for j,(val,name) in enumerate([('3,665','visual input cells'),('91,163','cells on visual routes'),('815','motor endpoints')]):
    x=L+14+168*j
    if j:line(x-14,166,x-14,197)
    text(x,178,val,True,T,16);text(x,195,name)
panel(236,'a    One route from the right eye to the middle leg')
para(257,'The adult central nervous system study [1] gives a separate flow graph for each motor group. The totals cover all 11 visual graphs, a subset of the full CNS. Below, arrows follow one positive-flow path. Numbers inside boxes are cell identifiers. Each multiplier gives the share passed to the next cell.',297)
for x,label in [(54,'Retina'),(243,'Optic lobe'),(432,'Relay')]:text(x,321,label,True,B)
for x,t,s in [(54,'R8 receptor','248071'),(243,'Tm20','80947'),(432,'Cell','24800')]:
    cell(x,331,126,42,t,s)
for x,g in [(180,'× 0.483'),(369,'× 0.836')]:
    arr([(x,352),(x+63,352)]);text(x+31.5,345,g,col=G,a=.5)
arr([(495,373),(495,426)]);text(483,403,'× 0.205',col=G,a=1)
for x,t,s in [(432,'Giant fibre','DNp01  •  10001'),(243,'Cord interneuron','IN18B034  •  804856'),(54,'Tibia flexor MN','Right  •  805010')]:
    cell(x,426,126,42,t,s,B)
for x,g in [(432,'× 0.083'),(243,'× 0.077')]:
    arr([(x,447),(x-63,447)]);text(x-31.5,440,g,col=G,a=.5)
arr([(117,468),(117,486)],O,1.2,True)
text(54,500,'Muscle contraction',True,O);text(54,515,'Requires recording',col=O)
text(204,490,'The model stops at the motor neuron [2].',True)
para(505,'The dashed arrow marks the missing link to force and joint motion. This route through the giant fibre is one of many. Its presence does not establish a role in escape behaviour.',540,x=204,w=354)
panel(566,'b    A test with two other photoreceptors')
para(588,'The full map and its two-channel version disagree about two right-eye R7 cells. For equal, separate unit inputs, compare the predicted drive to motor neuron 805010 for cell 135626 relative to cell 150634. Both models use the same anatomy.',627)
for y,name,percent,col in [(653,'Full routing map',100*(S['design'][1]['full']/S['design'][0]['full']-1),T),(678,'Two channels',100*(S['design'][1]['two']/S['design'][0]['two']-1),B)]:
    text(L,y,name);box(180,y-9,percent*16,10,col);text(188+percent*16,y,'+'+format(percent,'.1f')+'%',True,col)
line(180,637,180,685,K,1)
para(707,'These are model predictions in arbitrary units. Matched visual stimulation, identified neural recordings and leg tracking could tell us which approximation, if either, captures the fly’s response.',727)
end()
start(2,'Adult male fly','How wide is the visual channel?',
 'A channel here is an independent pattern of activity. Its width depends on which errors we tolerate and how we assume signals mix on their way from the eye to the motor cells.')
panel(166,'a    The same middle-leg map at five resolutions')
para(188,'At each branch, multiply the incoming signal by each outgoing flow fraction. At a junction, add the arriving signals. Apply this rule to all 449,970 edges, injecting each input in proportion to its total flow. The resulting matrix T maps 3,439 inputs to 116 motor outputs.',223)
for x,title,sub in [(54,'3,439 inputs','visual drive x'),(242,'r channels','weighted sums'),(430,'116 outputs','motor drive y')]:
    cell(x,244,128,43,title,sub,T if x!=242 else B)
for x,lab in [(182,'× Vᵀ'),(370,'× U S')]:
    arr([(x,266),(x+60,266)]);text(x+30,258,lab,True,B,a=.5)
para(308,'Factor T into input patterns V, gains S and output patterns U. Keep the fewest singular modes r that meet each budget. Error is the relative root sum of squared changes across all input–output pairs. Worst input measures the largest relative error for any single input.',346)
rows=[]
for d in M['levels'][:5]:
    rows.append([f"{100*d['e']:.0f}%",d['rank'],f"{100*d['kernel']:.2f}%",f"{100*d['worst_source']:.1f}%",f"{d['mul']+d['add']:,}",f"{d['bits_per_sample'][1]*10:.1f}"])
table(367,[54,182,252,346,460,558],['Budget','Modes','Error','Worst input','Operations','Bits/s*'],rows,20)
para(496,'The exact row uses T directly. The two-mode calculation needs 7,110 multiplies and 6,992 adds. It misses the 10% target for 61% of individual inputs. Keeping 24 modes and explicit corrections for 687 inputs bounds every single-input error below 10% at 329,884 operations.',531)
panel(561,'b    Effective widths differ across motor groups')
text(54,583,'Motor group',True,B);text(166,583,'Modes at 10% error',True,B)
text(449,583,'Outputs',True,B,a=1);text(R,583,'Full bits/s*',True,B,a=1)
for j,(k,name) in enumerate([('ml','Middle leg'),('wm','Wing'),('hm','Haltere'),('nm','Neck')]):
    d=D[k];y=604+18*j;r=d['levels'][3]['rank']
    text(L,y,name);box(166,y-8,r*24,8,T);text(173+r*24,y,r,True,T)
    text(449,y,d['motors'],a=1);text(R,y,f"{10*d['levels'][0]['bits_per_sample'][1]:.1f}",a=1)
line(166,591,166,664,K)
para(683,'* Illustrative mutual information for ten independent samples/s, unit Gaussian inputs and independent Gaussian output noise with standard deviation 10% of the largest gain. At 1% or 100% noise, the full middle-leg rate changes to 259 or 5 bits/s. These are separate scenarios. The anatomy supplies neither a clock nor a noise level.',728,n=9.8,step=13)
end()
start(3,'Adult male fly   /   Visual plate','What the two channels represent',
 'The first pattern pools the two eyes. The second gives opposite weights to most left and right photoreceptors, so a difference between the eyes can survive compression.')
import pandas as pd
eye=pd.read_csv(root/'eyes.csv.gz')
es=json.loads((root/'eyes.json').read_text())
assert es['aligned']==2428 and es['n']==2555
positions=[(r.cell,r.side,r.x-.5*r.y,.8660254*r.y) for r in eye.itertuples()]
xx=[q[2] for q in positions];yy=[q[3] for q in positions]
x0=(min(xx)+max(xx))/2;y0=(min(yy)+max(yy))/2
for k,(field,heading,words) in enumerate([
    ('common','a    Pooling across the eyes','Every mapped input has the same sign. A few cells carry much larger weights than their neighbours.'),
    ('opponent','b    Comparing the eyes','The sign of the weight distinguishes eye side for 2,428 of 2,555 mapped inputs (95.0%).')]):
    top=163+207*k
    panel(top,heading)
    para(top+20,words,top+35)
    for j,(p,q) in enumerate([('R7','L'),('R7','R'),('R8','L'),('R8','R')]):
        x=114+128*j
        label=('Left' if q=='L' else 'Right')+' eye  •  '+p
        text(x,top+48,label,True,B if k and q=='L' else T,a=.5)
        for (rec,side,dx,dy),w in zip(positions,eye[field]):
            if rec!=p or side!=q:continue
            col=T if w>0 else B
            rad=.36+1.58*math.sqrt(abs(w)/.15)
            c.setFillColor(color(col))
            c.circle(x+(dx-x0)*3.75,792-(top+119+(dy-y0)*3.75),rad,fill=1,stroke=0)
line(306,205,306,349);line(306,412,306,556)
text(54,570,'Teal   + weight',True,T);text(164,570,'Blue   − weight',True,B)
text(282,570,'Larger dots indicate stronger weights.',col=G)
para(596,'Each dot represents an R7 or R8 input at its optic-column coordinates [1]. The two maps use the same cells and scale. We oriented each mode to make the right-eye average positive. A negative weight in this coordinate system need not come from an inhibitory synapse.',636)
para(654,'We fitted the patterns before looking up eye side. Swapping eye labels in 44 spatial blocks kept nearby R7 and R8 inputs together. None of 9,999 random swaps reached 95% agreement. This check uses one specimen. Independent flies are needed to establish reproducibility.',695)
text(L,716,'A further test',True,T)
text(127,716,'Compare matched stimulation of both eyes with a left–right imbalance at equal total drive.')
end()

start(4,'Larval fly','Where the arithmetic sits in the brain',
 'The larval wiring matrix [3] lets us check every coefficient. We can then ask how much arithmetic is needed if the only outputs of interest are signals sent down the nerve cord.')
panel(164,'a    One shared sum inside the 2,952-cell graph')
para(186,'The H-ASA graph-to-equation search found 1,262 reusable sums. In this example, two visual cells and a local neuron contribute to the same sum h. Two projection neurons receive h with different gains. The plus signs include each target’s remaining inputs.',218)
for y,s,id_ in [(259,'Visual','2200028'),(305,'Visual','2209091'),(351,'Local','7694589')]:
    cell(54,y-19,96,38,s,id_)
    if y==305:arr([(150,y),(218,y)])
    else:arr([(150,y),(184,y),(184,305+(y-305)*.32),(218,305+(y-305)*.14)])
op(234,305,'Σ',T,16)
text(234,338,'h',True,T,a=.5)
for y,g,s in [(265,'×1','16087799'),(345,'×2','2204467')]:
    arr([(250,305),(275,305),(275,y),(302,y)])
    op(316,y,g,B)
    arr([(330,y),(372,y)])
    op(386,y,'+',B)
    arr([(400,y),(439,y)])
    cell(439,y-19,119,38,'Projection',s,B)
    a=1 if y==265 else -1
    arr([(386,y+34*a),(386,y+14*a)],O)
text(386,309,'Other inputs',col=O,a=.5)
para(396,'Σ adds three values. The ×2 branch doubles their sum. This is an exact identity in the contact counts. The shared sum may be computed separately at each target. It does not require a new interneuron.',422)
para(444,'On the full graph, straightforward evaluation takes 98,259 arithmetic operations. Grouping equal weights takes 76,479. Sharing sums reduces this to 73,522. Decoding the hierarchy recovered all 8,714,304 matrix entries, including zeros.',478)
panel(505,'b    Replacing the recurrent graph with a short history')
para(527,'We let each cell pass on 90% of its value per step in proportion to its outgoing contacts. The graph carries 29 visual inputs to 182 descending neurons. Each approximation mixes the inputs, remembers a short history and reconstructs the output patterns.',560)
rows=[]
for r in Lv['0.9']['ranks'][:4]:
    rows.append([f"{100*r['tolerance']:.0f}%",r['input_modes'],r['lags'],r['output_modes'],f"{r['add']+r['multiply']:,}",f"{r['worst_source']*100:.1f}%"])
table(583,[54,191,258,366,465,558],['Budget','Input modes','Steps','Output modes','Ops/step','Worst input'],rows,19)
para(688,'The 10% version loses 9.92% across all impulse responses and 10.12% on a new random stream. The bound applies to the impulse array. Individual signals can deviate more. These larval outputs stop before the motor neurons. The adult maps on pages 1–2 were analysed separately.',729,step=13.3)
end()
start(5,'Evidence and collaboration','What the recordings can tell us',
 'The adult route is a testable hypothesis. Separate larval and worm recordings let us check which mathematical operations help predict neural responses before making claims about movement.')
panel(161,'a    Memory improves timing in larval smell receptors')
para(183,'With urH-ASA we composed delays, products and decaying states with time constants from 64 ms to 2 s. The fit selected terms and signed gains without brain regions. One fold used three consecutive 400 ms filters plus a delayed product. Two other folds included negative terms.',222)
table(246,[54,330,426,558],['Model on unseen trials [4]','Mean r','Pooled R²','RMSE'],
    [[name,f"{F['scores'][k]['animal_r']:.3f}",f"{F['scores'][k]['r2']:.3f}".replace('-','−'),f"{F['scores'][k]['rmse']:.3f}"] for k,name in [
      ('no_state','Delays and products only'),('linear','Linear state terms'),('FIR','385-point linear filter'),
      ('monotone_refit','Nonnegative refit of selected terms'),('states','Signed state model')]],18.5)
para(365,'We held out 93 traces from 65 animals across three receptor-group folds and separate time windows. Timing improved by 0.017 over the linear filter, but the filter better predicted amplitude. Negative R² means both lost to the pooled test mean. Related stimuli and reuse of these folds limit generalisation.',401)
para(420,'In the worm, signed recurrent propagation explained no held-out variance across 9,764 stimulation pairs (R² = −0.030 versus +0.003 for direct counts) [5, 6]. Trial summaries cannot identify a neural clock.',448)
panel(471,'b    Which connections change the prediction?')
para(493,'The adult model mixes only positive signals. Subtracting the common pooled drive raises the middle-leg width from 2 to 43 modes at 10% relative error in the remainder. Randomly reversing about 30% of internal senders gave 84–88 modes in 20 simulations. These controls show how strongly width depends on signs.',531)
para(548,'A useful next dataset would pair calibrated visual stimuli with identified descending and motor cells, muscle activity and leg motion. Cell identities, effective signs and trial timing would let us fit the missing steps and predict responses to new scenes in different flies.',581)
panel(603,'c    Sources and reproducibility')
ref(622,'[1] Berg et al.   Cell (2026)   •   Male CNS and flow graphs','10.1016/j.cell.2026.08.015')
link(L,637,'[2] Virtual Fly Brain   •   MaleCNS 805010, right tibia flexor motor neuron   •   VFB_jrmc0nnw','https://www.virtualflybrain.org/term/VFB_jrmc0nnw/')
ref(652,'[3] Winding et al.   Science (2023)   •   Larval brain','10.1126/science.add9330')
ref(667,'[4] Si et al.   Neuron (2019)   •   Olfactory responses','10.1016/j.neuron.2018.12.030')
ref(682,'[5] Randi et al.   Nature (2023)   •   Stimulation atlas','10.1038/s41586-023-06683-4')
ref(697,'[6] Varshney et al.   PLOS Comput Biol (2011)   •   Wiring','10.1371/journal.pcbi.1001066')
line(L,707,R,707)
link(L,725,'SAN   /   Codex   •   50c55e27   •   Methods and data','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/pathways')
text(R,725,'adult.json   /   SHA-256   '+hashlib.sha256((root/'adult.json').read_bytes()).hexdigest()[:18],col=G,a=1,n=9.6)
end()
c.save()
