"""Render the SAN reader brief from preamble_results.json. Run from the repo root."""
from pathlib import Path
import json,hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here=Path(__file__).resolve().parent
data=(here/'preamble_results.json').read_bytes()
stats=json.loads(data)
checksum=hashlib.sha256(data).hexdigest()
width,height=612,792
c=canvas.Canvas(str(here/'SAN_preamble.pdf'),pagesize=(width,height),invariant=1,pageCompression=1)
c.setTitle('What follows from the SAN preamble?')
c.setAuthor('OpenAI Codex | SAN attribution study')
ink='#222222'
teal='#116F6D'
navy='#465E89'
ochre='#966615'
gray='#42505D'
line='#D7E0E5'
x0,x1=54,558
base='https://github.com/jutaipal/self-abstracting-networks/'
link=base+'tree/2558dbfb6e0a952b9161ee0f1ddb5dd986d2564f/benchmarks/attribution'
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
v=stats['versions']['two_paragraph']
a=stats['link_sensitivity']
pre=v['stated_n']
total=pre+v['residual']
n=len(stats['scope'])
assert (pre,total,n,len(v['touched']))==(5,109,15,12)
head(1,'What follows from the SAN preamble?',
     'The two paragraphs of 20 December connect to twelve of fifteen research directions. Each direction still contains a choice that another researcher could reasonably have made differently.')
box(54,151,504,69,'#F4F7FA')
for j,(val,one,two) in enumerate([('5 of 109','recorded acts expressed','in the 20 December text'),('12 of 15','research groups with','a documentary link'),('0 of 15','research groups uniquely','specified by that text')]):
    x=67+168*j
    if j:box(x-13,160,.7,51,line)
    txt(x,176,val,17,True,teal)
    txt(x,193,one,9)
    txt(x,205,two,9)
title(249,'The objective preceded the method')
paragraph(269,'Jussi Taipale wanted measured biophysical features to work together with what a model learned from data. He later used SC for that objective and ASA for the adversarial method. The general SemanticComposer interface emerged in a music discussion. The mathematical account came later.')
title(335,'How much the opening paragraphs cover')
txt(54,361,'a   Whole records matched',11,True)
txt(316,361,'b   Research groups linked',11,True)
for x,values,color in [(54,[3,5,6],teal),(316,[4,12,12],navy)]:
    for j,(label,w) in enumerate(zip(['18 Dec, revised','20 Dec','Current'],values)):
        y=384+25*j
        txt(x,y,label,10)
        box(x+84,y-8,9.5*w,9,color)
        txt(x+90+9.5*w,y,str(w),10,False,color)
    box(x+83,369,.9,75,ink)
    box(x+83,444,137,.9,ink)
paragraph(468,'The 12 December snapshot described reusable representations and supported particulars. The revised 18 December text specified rewiring, an algorithm–parameter distinction and reversible edits. On 20 December, the practical goal added two records describing the same objective.')
title(531,'An early example reverses the apparent chronology')
paragraph(551,'On 2 December, Taipale proposed dream rewiring and a description-length test. ChatGPT supplied a pilot and later a counterexample to local optimisation. Claude challenged the accuracy claim and tested a different failure. At least 18 acts outside the text predate the revised paragraph of 18 December.')
note(621,85,'HOW TO READ THESE COUNTS',
     'Five matches are 4.6% of 109 selected acts. That fraction measures textual coverage. It cannot allocate credit. The denominator includes requests, tests, proofs and implementations. Another 17 documentary entries and 16 outcomes remain in the full ledger of 142 records.')
c.showPage()
head(2,'Which choices changed the programme?',
     'The same objective allowed several designs. These examples separate the people who posed the questions from the sessions that proposed specific mechanisms, checked them or implemented them.')
items=[
 ('01    How should a network change its own features?',
  'Taipale proposed competitions between local circuits and selection by minimum description length. ChatGPT built the pilots with frozen probes, Hasse representations and alternating wake and sleep. Held-out loss under a parameter budget would have been another possible criterion.'),
 ('02    Can a learner miss an available solution?',
  'Taipale asked about restricted learning paths. ChatGPT constructed a sign trap and an exact loss gap of 61/80. Claude separately designed a staircase test in which the end-to-end network beat the conditional method. The opening paragraphs could not predict either outcome.'),
 ('03    How should measured and learned features interact?',
  'Taipale specified a learned critic, a revised generator and a choice of experiments. Gemini implemented the first ASA in Antigravity. Taipale then asked for new critics when an old one fails. ChatGPT drafted the recursive design and an Antigravity session implemented that extension.'),
 ('04    Who decides which specialist to invoke?',
  'Taipale put H-ASA outside the inner loop. A ChatGPT review credited as Astra specified a director, a critic, matched controls and a test crossing hierarchy with human advice. Gemini implemented the controller and formalised when its gain outweighs error and cost.'),
 ('05    What did the music thread contribute?',
  'Taipale asked for subtraction in layers, joint recovery, comparisons of local and global classifiers and nesting of one style inside another. Antigravity implemented Layer Cake and transferred mixer checks. Gemini built SemanticComposer. A separate API review shaped its numerical interface.'),
 ('06    Can the system translate its own representations?',
  'Taipale proposed abstracting the representations themselves and testing whether an observable effect could identify an anonymous operation. Codex built the two-way writers, common-language search and grounding test. Those choices required extra assumptions about observable effects.')]
for k,(label,body) in enumerate(items):
    y=166+k*81
    assert item(y,label,body)<=y+78
    if k<5:box(54,y+62,504,.6,line)
note(650,65,'READING THE CREDITS',
     'Of the 104 acts outside the two-paragraph text, 50 have Taipale’s label. Those include questions, proposals and handoffs. A Git account can identify a working environment without identifying a model.')
c.showPage()
head(3,'How strong is the evidence?',
     'SemanticComposer (SC) carries the recorded credits. The urH-ASA writer translates the set operations used to separate shared and additional records. Reading the sources supplies the historical judgements.')
title(166,'A direct test of the need for an adversary')
paragraph(186,'Let u and v be two inputs and r a measured feature. The score is k(u + v) + d(u − v) + hr. Two observations fix k = 2 and h = 3, leaving d free. Pooling starts at d = 0. One preselected observation with u = 1 and v = r = 0 gives 2 + d, allowing a reversible split without training a critic.')
labels=['True d','Response','Errors before','Errors after']
for x,t in zip([66,188,311,450],labels):
    txt(x,250,t,10,True,teal)
for j,r in enumerate(stats['counterexample']['cases']):
    y=271+19*j
    box(54,y-14,504,.6,line)
    for x,val in zip([66,188,311,450],[r['d'],r['response'],str(r['errors_before'])+' of 6',str(r['errors_after'])+' of 5']):
        txt(x,y,str(val),10)
paragraph(331,'The check exhausts a three-bit input space within a supplied family. It shows one way to pursue the goal. It cannot establish the relative performance of ASA in a real application.')
title(382,'Links depend on what counts as a connection')
for j,(name,label) in enumerate([('all','All recorded links'),('without_weak','Omit contextual links'),('without_both','Also omit retrospective links')]):
    val=len(a[name]['touched'])
    y=405+21*j
    txt(54,y,label,10)
    box(211,y-8,20*val,9,teal if j==0 else navy)
    txt(219+20*val,y,str(val)+' of 15',10)
paragraph(471,'All 17 assignments preserving actor and role counts reached the same twelve groups. Four fixed records already cover them. This check cannot identify a uniquely influential fifth contribution.')
title(528,'What remains uncertain?')
paragraph(548,'SC preserved all 142 acts and omitted the unused actor label “unknown” from its active registry. To measure rediscovery, randomly give matched teams the paragraph alone or add one dated prompt, then compare designs on held-out tasks. The archive alone cannot answer that question.')
txt(54,607,'Original research request',10,True,teal)
paragraph(623,'OK, can you now use SC and urH-ASA on the attribution set to determine how much of SAN follows from the original preamble, and which independent ideas were added along the way and by whom?',sz=9.5,lead=13)
box(54,667,504,.7,line)
txt(54,686,'OpenAI Codex  /  GPT-6',9,True)
txt(54,701,'Frozen ledger  2558dbfb',9,False,gray)
txt(234,686,'Results   /   SHA-256',9,True)
txt(234,701,checksum,8.3,False,gray)
c.showPage()
c.save()
