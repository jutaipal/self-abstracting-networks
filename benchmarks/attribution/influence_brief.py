"""Render the SAN reader brief from influences.json. Run from the repo root."""
from pathlib import Path
import json,hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here=Path(__file__).resolve().parent
data=(here/'influences.json').read_bytes()
stats=json.loads(data)
checksum=hashlib.sha256(data).hexdigest()
width,height=612,792
c=canvas.Canvas(str(here/'SAN_influences.pdf'),pagesize=(width,height),invariant=1,pageCompression=1)
c.setTitle('Where SAN drew its ideas')
c.setAuthor('OpenAI Codex | SAN attribution study')
ink='#222222'
teal='#116F6D'
navy='#465E89'
ochre='#966615'
gray='#42505D'
line='#D7E0E5'
x0,x1=54,558
base='https://github.com/jutaipal/self-abstracting-networks/'
link=base+'tree/c21b205cdd34fd019118fe170cbaaf0f30806158/benchmarks/attribution'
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
    txt(x0,52,'SELF-ABSTRACTING NETWORKS     /     RESEARCH HISTORY',9,True,teal)
    txt(x1,52,'1 JANUARY 2027',9,True,gray,True)
    box(x0,62,504,1.2,teal)
    txt(x0,94,title,21,True)
    assert paragraph(117,deck,color=gray)<=161
    box(x0,733,504,.7,line)
    txt(x0,753,'SAN   /   Source index and attribution records',9,True,teal,url=link)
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
r=stats['recovery']['counts']
t=stats['adviser']['tasks']
p=stats['prompt_comparison']
weights=stats['labels']
same=sum(a['native']['identical'] for a in t.values())
assert same==120 and r['independent_both']==197
assert r['shuffled_any']==7 and r['invalid_reuse_any']==26
assert stats['adviser']['f45_eligible']==80 and 'F45' not in stats['adviser']['flags']
assert p['Haiku']['target']['long']==31 and p['Opus']['target']['long']==38
assert stats['total']==3251 and weights['helper']['bits']==122
head(1,'What did the reasoning helper change?',
     'The strongest evidence concerns a rule for scientific search. Keep promising alternatives available, then check them on fresh observations before accepting them.')
box(54,151,504,69,'#F4F7FA')
for j,(val,one,two) in enumerate([('197 of 200','runs recovered both','hidden effects'),('7 of 200','shuffled runs accepted','a false lead on fresh data'),('120 of 120','predictions matched across','paired test problems')]):
    x=67+168*j
    if j:box(x-13,160,.7,51,line)
    txt(x,176,val,17,True,teal)
    txt(x,193,one,9.5)
    txt(x,206,two,9.5)
title(250,'Two ways a search can go wrong')
paragraph(270,'A variable may look useless by itself and still matter in a pair. Keeping such candidates in reserve helps. But if the same evidence both selects and confirms candidates, more noise survives.')
txt(54,325,'a   Recovery in 200 trials',11,True)
txt(318,325,'b   False alarms in 200 null trials',11,True)
for j,(label,key) in enumerate([('Product','independent_pair'),('Linear','independent_single'),('Both','independent_both')]):
    bar(111,350+24*j,136,label,r[key],200,teal,str)
axis(111,415,136,80,200,100)
for j,(label,key) in enumerate([('Fresh data','shuffled_any'),('Reused data','invalid_reuse_any')]):
    bar(388,359+31*j,132,label,r[key],30,teal if j==0 else ochre,str)
axis(388,415,132,80,30,15)
paragraph(454,'With shuffled outcomes, reusing the screening sample increased false alarms from 3.5% to 13.0% (paired p = 0.0013). With real signal, a correlated substitute also passed in 199 trials. A successful screen can leave several explanations alive.')
y=item(518,'The optional adviser added work without improving predictions',
     'In 600 sessions across six simulated problems and five strategies, the adviser and standard SAN predicted identically. The adviser examined 8.6% more candidates. Neither recovered three-way parity. The algorithmic adviser recovered it on every seed.')
y=item(589,'A warning that never arrived',
     'The session supplied fit and error measurements under field names the adviser did not read. Its F45 warning missed 80 eligible checks in 20 sessions. Issue RH-01 remains open. Its influence on prediction is unknown.')
note(648,68,'FOR SPECIALISTS',
     'Up to eight terms passed from 240 training and 160 screening rows to 160 fresh rows. With shuffled labels, the exact 95% interval for any false acceptance was 1.42% to 7.08%.')
c.showPage()

head(2,'Which sources carried the most weight?',
     'Autoseed was the strongest directly documented research method. Minimum description length led when two additional technical similarities were admitted.')
title(166,'How much of the recorded design can we trace?')
paragraph(186,'The earlier reconstruction used 88 combinations to describe 15 areas of SAN research. I linked 38 combinations to earlier methods, examples or problems. Their share of the 3,251-bit dictionary was 46.8%. The remaining 53.2% has no specific upstream attribution here.')
txt(54,253,'Selected sources',11,True)
txt(244,253,'a   Documented links',11,True)
txt(411,253,'b   Broader reading',11,True)
pairs=[('autoseed','Autoseed and string algorithms'),('cognition','Human learning and dreaming'),
       ('lab','Measurements versus CNNs'),('helper','Reasoning helper'),('mdl','Minimum description length'),
       ('nesting','Guitar nesting'),('sequence','Genint, motifscan and motifteach'),('deep','DeepLIFT')]
pairs.sort(key=lambda q:-weights[q[0]]['direct'])
for j,(key,name) in enumerate(pairs):
    y=279+j*24
    txt(54,y+3,name)
    for x,col in [(244,'direct'),(411,'bits')]:
        v=weights[key][col]
        bar(x,y,114,'',v,200,teal if col=='direct' else navy,lambda n:f'{n:.1f}')
for x in (244,411):
    axis(x,466,114,200,200,100)
    txt(x+49,501,'Bits')
paragraph(526,'The broader reading assigns 75 bits for polynomial dictionaries to minimum description length and 22 for wake–sleep to the learning analogy. Counting each linked sequence of design decisions only once also puts minimum description length first.')
item(588,'Where the helper’s 122 bits came from',
    'A review and the resulting implementation of the reversible peeler account for 51 bits each. The helper shares a 40-bit controller design with mission command. Together these account for 3.75% of the dictionary.')
note(648,68,'HOW TO READ THE WEIGHTS',
    'Each combination shares its cost among its sources. All four tied dictionaries agreed. The weights depend on how I assigned the links. They measure use and cannot establish priority.')
c.showPage()

head(3,'From gene regulation to music and back',
     'Jussi Taipale wanted to combine what the laboratory measured with what a network could learn. Experiences in other fields supplied ways to express and test that goal.')
y=item(160,'The objective came from practice',
    'The group’s research on the gene regulatory code dates to 2003. Learned models could refine a dominant feature and lose a weaker one. Composition was the goal. Adversarial self-abstraction was the proposed means. The mathematical interpretation came later.')
y=item(y+18,'String algorithms suggested how to find alternatives',
    'Taipale credits his work with Esko Ukkonen. Nitta, Jolma, Yin and colleagues documented Autoseed in 2015. In December 2026, Taipale also asked whether a dreaming network could rewire its own circuits. He proposed minimum description length to choose between them. ChatGPT built the early pilot.')
y=item(y+18,'Music made the composition rule concrete',
    'Taipale used variant effects and total expression as an analogy for local and whole-piece judgements. DeepLIFT then travelled back into SAN. Nesting Malmsteen’s style inside Moore’s led to a general interface. Spufford’s Red Plenty prompted a further question about learning from very few examples.')
y=item(y+18,'The reasoning helper was both a source and a recipient',
    'Its early design drew on signal detection, mental models and hypothesis testing. A review attributed to Astra applied it to decisions about discarding features. In the other direction, Taipale’s concerns about aggregate scores, background noise and expert feedback entered the helper as F45, F46 and F47.')
y=item(y+18,'When did a longer reasoning prompt help?',
    'I rescored 39 paired examples. Haiku scored 31 with the full prompt and 25 with the short one (paired p = 0.070). Opus scored 38 with either. The examples were written from the full checklist. A general benefit on independent research tasks remains unproven.')
assert y<555,y
txt(54,560,'Selected sources',11,True)
for x,tit,url in [(54,'Nitta et al. (2015)','https://doi.org/10.7554/eLife.04837'),
                  (153,'Rissanen (1978)','https://www.sciencedirect.com/science/article/pii/0005109878900055'),
                  (250,'Shrikumar et al. (2017)','https://proceedings.mlr.press/v70/shrikumar17a.html'),
                  (385,'All 68 entries and evidence',link.replace('/tree/', '/blob/')+'/REFERENCE_MAP.md')]:
    txt(x,578,tit,10,False,teal,url=url)
box(54,594,504,.7,line)
txt(54,611,'Research question, verbatim',10,True)
assert paragraph(628,"OK, can you now review if the reasoning helper was helpful? and can you assign weights for the references themselves by some metric? what was most influential? where did the ideas come from? I am standing in the shoulder of giants like all scientists, even the first ones",sz=9.5,lead=13,color=gray)<679
box(54,678,504,.7,line)
txt(54,694,'Analysis and report',9.5,True,teal)
txt(306,694,'SHA-256 of influences.json',9.5,True,teal)
txt(54,708,'OpenAI Codex (GPT-6)   /   1 January 2027',9.5)
txt(54,721,'SAN 4fee2568   /   Measurements c21b205c',9.5)
txt(306,708,checksum[:32],9.5)
txt(306,721,checksum[32:],9.5)
c.showPage()
c.save()
