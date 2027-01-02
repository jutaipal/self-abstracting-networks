"""Render the SAN reader brief from helper_results.json. Run from the repo root."""
from pathlib import Path
import json,hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here=Path(__file__).resolve().parent
data=(here/'helper_results.json').read_bytes()
stats=json.loads(data)
checksum=hashlib.sha256(data).hexdigest()
width,height=612,792
c=canvas.Canvas(str(here/'RH_compute.pdf'),pagesize=(width,height),invariant=1,pageCompression=1)
c.setTitle('Reasoning helper under a fixed compute budget')
c.setAuthor('OpenAI Codex | SAN attribution study')
ink='#222222'
teal='#116F6D'
navy='#465E89'
ochre='#966615'
gray='#42505D'
line='#D7E0E5'
x0,x1=54,558
base='https://github.com/jutaipal/self-abstracting-networks/'
link=base+'tree/ce577042b10ff9a42726888c8652612152abed80/benchmarks/attribution'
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
    txt(x0,753,'SAN   /   Trial protocol and archived results',9,True,teal,url=link)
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

main=stats['panel']
pair=json.loads((here/'helper_pairs.json').read_bytes())
access=json.loads((here/'helper_access.json').read_bytes())
a=main['masked']['320']
assert a['helper']['hits_per_class'][2::2]==[0,0] and a['native']['hits_per_class'][2::2]==[32,32]
assert a['no_f45']['same_helper']==32 and a['open']['hits_per_class'][2::2]==[32,32]
assert checksum=='6398fc70b1ce47755283c63952c97a03c4dae5f13f886b7d46f7a747201da2b2'
def percent(x):return f'{x:.2f}%'
def pagestrip(cells):
    box(54,151,504,69,'#F4F7FA')
    for j,(val,one,two) in enumerate(cells):
        x=67+168*j
        if j:box(x-13,160,.7,51,line)
        txt(x,176,val,17,True,teal)
        txt(x,193,one,9.5)
        txt(x,206,two,9.5)
def comparison(tbl,keys,labels,top,maxima,amount=100):
    for i,(key,title_,limit) in enumerate(zip(keys,labels,maxima)):
        x=54+i*260
        txt(x,top,('a   ' if i==0 else 'b   ')+title_,11,True)
        for j,(m,n,tint) in enumerate([('native','SAN',teal),('helper','Helper',ochre),('open','At 1.0',navy)]):
            val=amount*tbl[m][key]
            bar(x+48,top+27+26*j,144,n,val,limit,tint,percent)
        axis(x+48,top+96,144,85,limit,limit//2,'%')

head(1,'High accuracy can hide missed interactions',
     'The repaired reasoning adviser detected the warning. When a strong predictor dominated the data, its stopping rule still left many rare examples badly predicted.')
pagestrip([('320 ms','CPU allowance per fit','including advice and search'),('32 of 32','masked trials where the','helper missed both pairs'),(percent(a['helper']['rare_cat_rate']*100),'large errors on rare rows','with the default helper')])
title(249,'The same problem with one stronger effect')
paragraph(269,'One common effect competed with two weak and two rare effects. Increasing only the common effect raised the helper’s average test R² to 0.9935. It still missed both the weak interaction and the rare conjunction.')
comparison(a,['weak','rare_cat_rate'],['Weak effects recovered','Large errors on rare rows'],324,[100,50])
paragraph(459,'SAN is the standard session. Helper adds the repaired adviser. At 1.0 uses the same adviser with its saturation threshold raised from 0.96 to 1.0. The first comparison favours higher recovery. The second favours fewer errors.')
item(523,'More time did not solve the missed interactions',
    'The default helper finished in 136 ms on average, compared with 189 ms for standard SAN. Both finished within budget on every masked seed. Raising the threshold restored both interactions across all 32 seeds.')
item(592,'With ordinary masking there was no clear gain',
    'Rare recovery was 96.88% either way. The weak recovery difference was one effect out of 64. Both methods made large errors on about 0.19% of all test rows.')
note(649,67,'FOR SPECIALISTS',
    'A large error exceeds 1.5 units. On masked rare rows the increase was 46.21 percentage points (95% paired bootstrap interval 44.16 to 48.25). All outcomes here are simulated.')
c.showPage()

head(2,'Why the warning was insufficient',
     'The adviser used the same fit statistic for two different decisions. One decision raised an alarm about errors. The other blocked the search for additional interactions.')
y=item(159,'1   The repair connected the two measurements',
    'RH-01 made the adviser read fit and large-error rates from the screening data. It now detects all 80 eligible warnings on the archived screens. In the live rerun it detected all 60 eligible warnings. All 600 fits reproduced the earlier test predictions.')
y=item(y+18,'2   A strong effect can dominate the variance',
    'In the new experiment, all other terms and noise together had variance 0.796. A dominant term with standard deviation 2 explains 83.4% of the total. Raising it to 9 explains 99.0% without reducing the absolute errors from omitted effects.')
y=item(y+18,'3   The saturation decision interrupted the search',
    'Above 96% explained variance, the adviser can treat the fit as saturated. It then stops recommending a wider search. The session automatically tests pairs after a stall only when no adviser is attached.')
assert y<393
title(406,'Which decision changed the outcome?')
txt(54,433,'Strong masking, 320 ms',10,True,navy)
for x,lab in [(302,'Weak'),(386,'Rare'),(478,'Large errors'),(558,'Rare rows')]:
    txt(x,433,lab,10,True,navy,True)
for j,(key,name) in enumerate([('native','Standard SAN'),('helper','Default helper'),('no_f45','Suppress only the F45 warning'),('open','Raise the saturation threshold'),('algorithmic','Algorithmic adviser')]):
    m=a[key]
    y=457+j*24
    box(54,y-15,504,.6,line)
    txt(54,y,name,10,False,ochre if j==1 else ink)
    for x,metric in zip([302,386,478,558],['weak','rare','cat_rate','rare_cat_rate']):
        txt(x,y,percent(m[metric]*100),10,False,ink,True)
paragraph(582,'Weak and rare columns report recovery. The last two columns report error frequencies overall and on rare examples. Suppressing F45 left predictions unchanged. Changing the saturation threshold allowed another search.')
note(649,67,'RESOURCE CHECK',
    'The historical six-call cap can count a reply twice (RH-02). New trials used a nonbinding call allowance and directly timed CPU use. RH-03 tracks the saturation limitation.')
c.showPage()

head(3,'Where the rare effects were lost',
    'A second experiment used 500 real JASPAR profiles, random DNA and simulated outcomes. It distinguished losses during initial filtering from those during model fitting.')
y=item(160,'The first filter could remove a pair before testing',
    'A training-only filter retained 12 of 500 inputs. Both members of the weak pair survived in 0 of 32 trials. A second filter that examined products kept them in 2 of 32 new trials. The rare pair survived in 23 of those trials.')
y=item(y+17,'A separate experiment gave every method the same candidates',
    'Every model received the seven relevant inputs and five distractors in random order. Their identities and roles were hidden. On 32 new masked panels, the helper again missed both interactions in every fit.')
assert y<313
b=access['pwm_masked']['320']
assert b['helper']['hits_per_class'][2::2]==[0,0] and b['native']['hits_per_class'][2::2]==[32,30]
comparison(b,['rare','rare_cat_rate'],['Rare effects recovered','Large errors on rare rows'],324,[100,50])
paragraph(462,'This is a test with supplied candidates. It cannot establish discovery from raw DNA. No method retained a feature in the shuffled controls. The simulations give no reason to make the current adviser a default.')
txt(54,526,'Sources and reproducibility',11,True)
txt(54,545,'Castro-Mondragon et al. (2022), JASPAR',10,False,teal,url='https://doi.org/10.1093/nar/gkab1113')
txt(307,545,'Original adviser comparison and methods',10,False,teal,url=link.replace('/tree/','/blob/')+'/INFLUENCES.md')
paragraph(568,'Each new condition used 800 training, 416 screening, 224 confirmation and 2,048 test observations per seed. Timing varies by machine. The archived trajectories preserve all measured deadlines.')
box(54,596,504,.7,line)
txt(54,614,'Research question, verbatim',10,True)
assert paragraph(632,"OK, fix RH-01 and rerun. Can you test whether the reasoning helper improves recovery of weak and rare features and resistance to catastrophic errors at fixed compute? Commit on the same branch.",sz=9.5,lead=13,color=gray)<676
box(54,678,504,.7,line)
txt(54,694,'Analysis and report',9.5,True,teal)
txt(306,694,'SHA-256 of helper_results.json',9.5,True,teal)
txt(54,708,'OpenAI Codex (GPT-6)   /   2 January 2027',9.5)
txt(54,721,'Repair 5e3fd7b3   /   Follow-ups ce577042',9.5)
txt(306,708,checksum[:32],9.5)
txt(306,721,checksum[32:],9.5)
c.showPage()
c.save()
