"""Render the SAN reader brief from helper_repair.json. Run from the repo root."""
from pathlib import Path
import json,hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here=Path(__file__).resolve().parent
data=(here/'helper_repair.json').read_bytes()
stats=json.loads(data)
checksum=hashlib.sha256(data).hexdigest()
width,height=612,792
c=canvas.Canvas(str(here/'RH_repair.pdf'),pagesize=(width,height),invariant=1,pageCompression=1)
c.setTitle('Repairing the SAN reasoning helper')
c.setAuthor('OpenAI Codex | SAN attribution study')
ink='#222222'
teal='#116F6D'
navy='#465E89'
ochre='#966615'
gray='#42505D'
line='#D7E0E5'
x0,x1=54,558
base='https://github.com/jutaipal/self-abstracting-networks/'
link=base+'tree/49def91288b5ddccd752a9b35c031584aff09d79/benchmarks/attribution'
def box(x,y,w,h,tint):
    c.setFillColor(HexColor(tint))
    c.rect(x,height-y-h,w,h,stroke=0,fill=1)
def txt(x,y,t,sz=10,b=False,color=ink,end=False,url=None):
    f='Helvetica-Bold' if b else 'Helvetica'
    z=c.stringWidth(t,f,sz)
    if end:x-=z
    assert x+z < 560 and x>=52,(x,t,z)
    c.setFillColor(HexColor(color))
    c.setFont(f,sz)
    c.drawString(x,height-y,t)
    if url:c.linkURL(url,(x,height-y-3,x+z,height-y+sz),relative=0,thickness=0)
def paragraph(y,t,x=x0,w=504,sz=10,lead=14,color=ink):
    for ln in simpleSplit(t,'Helvetica',sz,w):
        txt(x,y,ln,sz,False,color)
        y+=lead
    return y
def head(no,title,deck):
    txt(x0,52,'SELF-ABSTRACTING NETWORKS     /     METHOD EVALUATION',9,True,teal)
    txt(x1,52,'2 JANUARY 2027',9,True,gray,True)
    box(x0,62,504,1.2,teal)
    txt(x0,94,title,21,True)
    assert paragraph(117,deck,color=gray)<=161
    box(x0,733,504,.7,line)
    txt(x0,753,'SAN   /   Protocol, software and trial results',9,True,teal,url=link)
    txt(x1,753,str(no)+'   /   3',9,True,gray,True)
def title(y,t):
    txt(x0,y,t,13,True)
def item(y,label,body):
    txt(x0,y,label,11,True,navy)
    return paragraph(y+16,body)
def note(y,h,label,body):
    box(x0,y,504,h,'#F0F6F7')
    box(x0,y,3,h,teal)
    txt(x0+13,y+18,label,9,True,teal)
    assert paragraph(y+35,body,x0+13,475,9.5,13)<=y+h+3

def axis(x,y,w,h,hi,mid,suffix=''):
    c.setStrokeColor(HexColor(ink))
    c.setLineWidth(.8)
    c.line(x,height-y,x+w,height-y)
    c.line(x,height-y,x,height-y+h)
    for a in (0,mid,hi):
        xx=x+a*w/hi
        c.line(xx,height-y,xx,height-y-3)
        label=str(a)+suffix
        txt(xx-c.stringWidth(label,'Helvetica',10)/2,y+15,label)
def bar(x,y,w,lab,n,hi,tint,fmt):
    txt(x-8,y+3,lab,end=True)
    span=w*n/hi
    if span:box(x+.5,y-5,span,10,tint)
    txt(x+span+6,y+3,fmt(n))

def percent(x):return f'{x:.2f}%'
def pagestrip(cells):
    box(54,151,504,69,'#F4F7FA')
    for j,(val,one,two) in enumerate(cells):
        x=67+168*j
        if j:box(x-13,160,.7,51,line)
        txt(x,176,val,17,True,teal)
        txt(x,193,one,9.5)
        txt(x,206,two,9.5)

def figure(tbl, keys, labels, y, maxima, arms):
    for i,(key,label,limit) in enumerate(zip(keys,labels,maxima)):
        x=54+i*260
        txt(x,y,('a   ' if i==0 else 'b   ')+label,11,True)
        for j,(m,n,tint) in enumerate(arms):
            val=100*tbl[m][key]
            assert val<=limit
            bar(x+58,y+27+26*j,130,n,val,limit,tint,percent)
        axis(x+58,y+96,130,85,limit,limit//2,'%')

def results(y,rows):
    cols=[54,303,377,462,558]
    for j,h in enumerate(['Panel and method','Weak','Rare','Errors','Rare errors']):
        txt(cols[j],y,h,10,True,navy,bool(j))
    for i,(label,d) in enumerate(rows):
        y+=25
        box(54,y-16,504,.6,line)
        txt(54,y,label)
        for j,key in enumerate(('weak','rare','cat_rate','rare_cat_rate')):
            txt(cols[j+1],y,percent(100*d[key]),end=True)
    return y
assert checksum=='948c50a0333ef5109390549d517cd18e20505050ccc07468ed65184547de5305'
t=stats['panels']
m=t['masked']['320']
f=t['fresh_masked']['320']
noise=t['noise']['terminal']
pct=lambda d,key: percent(100*d[key])
methods=[('archived','Before',ochre),('helper','Repaired',teal),('native','SAN',navy)]
head(1,'Finding interactions hidden by a strong effect',
     'A large predictor made the model look almost complete while rare cases still failed. The repaired helper checks whether pairs of inputs can explain the remaining error when learning stalls.')
pagestrip([('320 ms','CPU allowance per fit','including search and advice'),
           (str(m['helper']['both_pairs'])+' of 32','original masked trials','recovering both interactions'),
           (pct(m['helper'],'rare_cat_rate'),'large errors on rare rows','with the repaired helper')])
title(249,'What changed on the original problems?')
paragraph(269,'Each simulated problem contained two weak effects and two rare effects alongside the dominant predictor. In the earlier run, the helper missed both interactions in all 32 trials despite a mean test R² of 0.9935.')
figure(m,['weak','rare_cat_rate'],['Weak effects recovered','Large errors on rare rows'],326,[100,50],methods)
paragraph(461,'Before uses the archived helper. Repaired and standard SAN ran together on exactly the same inputs. Higher recovery and fewer large errors are better. The CPU allowance was identical, but execution times vary.')
y=item(532,'1   Look for structure after progress stops',
       'The session already tests training residuals against interactions. A candidate from this search can override the high-fit stopping rule. No rare-event labels enter the decision.')
y=item(y+19,'2   Keep confirmation separate',
       'The helper requests a wider search. A proposed term must still earn its place on the reserved confirmation data, after accounting for the cost of the search.')
note(650,64,'FOR SPECIALISTS',
     'A hit requires the correct input set, sign and 50 to 150% of the true effect. Large errors exceed 1.5 response units in absolute value. Outcomes are simulated throughout.')
c.showPage()
head(2,'What happens on fresh problems?',
     'Thirty-two new seeds test whether the repair generalises within this simulation. We also compare the repair with simply raising the fit threshold to 1.0.')
title(179,'Recovery and error at the same CPU allowance')
results(210,[(label,t[k]['320'][a]) for label,k,a in [
    ('Ordinary, standard SAN','fresh_regular','native'),('Ordinary, repaired','fresh_regular','helper'),
    ('Masked, standard SAN','fresh_masked','native'),('Masked, repaired','fresh_masked','helper'),
    ('Masked, threshold 1.0','fresh_masked','open')]])
paragraph(365,'Weak and rare columns give the fractions of planted effects recovered. The last two columns show large errors across all test observations and among rare observations alone.')
y=item(436,'When the remaining error really is noise',
       f"A separate control contains just one predictable term and independent noise. The repaired helper widened the search in {round(noise['helper']['widened']*32)} of 32 runs. With the threshold at 1.0, it widened in {round(noise['open']['widened']*32)}. The repaired helper retained an additional input in {round(noise['helper']['false_extra']*32)} runs.")
y=item(y+20,'One reply now costs one call',
       'The earlier helper and session both recorded the same reply. In a separate replay of 600 fits, the repaired helper returned 432 replies and recorded 432 charges. All 80 eligible warnings fired and the 600 prediction vectors stayed unchanged.')
note(633,79,'INTERPRETATION',
     'With strong masking, both methods recovered both interactions in 31 of 32 fresh fits. The same seed failed for both methods. None of the four primary comparisons showed an advantage over standard SAN.')
c.showPage()
head(3,'The search can only use the inputs it receives',
     'Real motif profiles supplied correlated inputs on random sequences. Simulated outcomes give a known answer, making it possible to locate losses before and after filtering.')
title(177,'When all seven relevant inputs are available')
paragraph(198,'In this diagnostic the model receives the seven relevant inputs and five distractors in random order. The identities and roles of the inputs are hidden. The main effect is strong enough to mask the two interactions.')
figure(t['access_masked']['320'],['rare','rare_cat_rate'],['Rare effects recovered','Large errors on rare rows'],264,[100,50],methods)
y=item(417,'Where filtering limits recovery',
       'Of 32 trials, the ordinary filter retained both weak inputs in none. A separate filter that tested products kept both in two masked trials. The repaired helper recovered both of those weak interactions and all 23 accessible rare interactions.')
y=item(y+18,'What this cannot establish',
       'Rare examples are defined only for evaluation. Recurrent motif families and artificial outcomes limit the interpretation. Independent expression measurements would be required to judge biological performance.')
box(54,562,504,.6,line)
txt(54,581,'Sources and reproducibility',11,True)
txt(54,601,'Castro-Mondragon et al. (2022), JASPAR',10,False,teal,url='https://doi.org/10.1093/nar/gkab1113')
txt(320,601,'Original data and fixed-compute report',10,False,teal,url=link.replace('/tree/','/blob/')+'/RH_COMPUTE.md')
txt(54,630,'Research request, verbatim',10,True)
txt(54,647,'can you fix the helper?')
box(54,665,504,.6,line)
txt(54,683,'Analysis and report',9.5,True,teal)
txt(54,698,'OpenAI Codex (GPT-6)   /   2 January 2027',9.5)
txt(54,713,'Repair 8a9edf75   /   Results 49def912',9.5)
txt(310,683,'SHA-256 of helper_repair.json',9.5,True,teal)
txt(310,698,checksum[:32],9.5)
txt(310,713,checksum[32:],9.5)
c.showPage()
c.save()
