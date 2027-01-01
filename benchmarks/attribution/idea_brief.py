"""Render the SAN reader brief from idea_results.json. Run from the repo root."""
from pathlib import Path
import json,hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here=Path(__file__).resolve().parent
data=(here/'idea_results.json').read_bytes()
stats=json.loads(data)
checksum=hashlib.sha256(data).hexdigest()
width,height=612,792
c=canvas.Canvas(str(here/'SAN_idea_basis.pdf'),pagesize=(width,height),invariant=1,pageCompression=1)
c.setTitle('A minimum set of ideas for SAN')
c.setAuthor('OpenAI Codex | SAN attribution study')
ink='#222222'
teal='#116F6D'
navy='#465E89'
ochre='#966615'
gray='#42505D'
line='#D7E0E5'
x0,x1=54,558
base='https://github.com/jutaipal/self-abstracting-networks/'
link=base+'tree/0c3a4759303d9c9e517d7837ce0c413e12eb2b32/benchmarks/attribution'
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
b=stats['broad']
d=stats['detailed']
tight=json.loads((here/'idea_checks.json').read_text())['detailed']
assert d['positive']['minimum']==88 and b['positive']['minimum']==61
head(1,'A minimum set of ideas for SAN',
     'SemanticComposer rebuilt the capability lists for all 15 research directions. Retaining the differences between a request, an algorithm and a proof made a large difference to the minimum.')
box(54,151,504,69,'#F4F7FA')
for j,(val,one,two) in enumerate([('61','broad combinations','of documented actions'),('88','combinations retaining','technical distinctions'),('84 of 88','required in every','detailed minimum')]):
    x=67+168*j
    if j:box(x-13,160,.7,51,line)
    txt(x,176,val,17,True,teal)
    txt(x,193,one,9)
    txt(x,205,two,9)
title(248,'What counts as an idea?')
paragraph(268,'The analysis starts with 142 attribution records. Of these, 117 describe operations in the 15 research groups. I coded the actions in each record, then added technical qualifiers for a second reading. The solver selected combinations without seeing the contributor names.')
txt(54,339,'a   Minimum combinations',11,True)
txt(315,339,'b   Minimum after shuffling',11,True)
for x,key,color in [(54,'positive',teal),(315,'control',navy)]:
    for j,(label,r) in enumerate([('Broad',b),('Detailed',d)]):
        y=365+31*j
        val=r[key]['minimum'] if key=='positive' else r[key]['mean']
        txt(x,y,label,10)
        box(x+52,y-9,1.26*val,10,color)
        txt(x+59+1.26*val,y,f'{val:g}' if key=='positive' else f'{val:.1f}',10,False,color)
    box(x+51,350,.8,59,ink)
    box(x+51,409,153,.8,ink)
paragraph(434,'Each of 96 controls moved whole combinations between equally sized records while preserving shared group memberships. Every shuffle required more combinations. Some of the reuse may reflect the same idea appearing in a request and its implementation.')
title(501,'Why 88 is a minimum')
paragraph(521,'Each of 88 requirements has its own set of possible suppliers. Those sets do not overlap, so each must contribute at least one combination. The urH-ASA search and a direct check agree that one from each is sufficient. Four requirements have two alternatives each, giving 16 minimum sets.')
paragraph(579,'If each contribution must also retain its exact combination of actions and technical details, the minimum rises to 113. A group summary can discard much more than a record-by-record account.')
note(634,77,'SCOPE OF THE CLAIM',
     'These are minima for combining observed features by union within their recorded research groups. The reconstruction preserves which capabilities appear in each group. It cannot reproduce source code, numerical results or the original discussions.')
c.showPage()
head(2,'Who contributed the encoded information?',
     'A contribution can cover several research directions, and several contributors can supply the same feature. A Shapley allocation averages the change in description length across all orders of adding contributors.')
title(166,'Share of the detailed capability table')
txt(54,190,'Evidence label',10,True,gray)
txt(223,190,'All recorded links',10,True,gray)
txt(555,190,'Tighter links',10,True,gray,True)
ordered=[('JT','Jussi Taipale'),('Antigravity','Antigravity Agent'),('Codex','OpenAI Codex'),('Gemini','Gemini'),('ChatGPT','Historical ChatGPT'),('Astra','Astra-labelled advice'),('Claude','Claude'),('API','API review'),('family','Family feedback')]
for j,(key,label) in enumerate(ordered):
    y=216+25*j
    a=d['table_mdl']['credit'][key]['pct']
    t=tight['tight_link_contributions']['credit'][key]['pct']
    txt(54,y,label,10)
    box(223,y-8,4.9*a,9,teal)
    txt(229+4.9*a,y,f'{a:.1f}%',10)
    txt(555,y,f'{t:.1f}%',10,False,navy,True)
box(222,201,.8,227,ink)
box(222,428,220,.8,ink)
paragraph(452,'The tighter analysis removes weak links such as general context or comparison. Taipale’s share remains close to 41%. The share for Astra-labelled advice falls sharply because a relayed music proposal connects to several later directions through contextual links.')
title(518,'What a share means')
paragraph(538,'For each of 512 contributor subsets, the calculation chooses the shortest of five exact codes for the features they supply. Taipale accounts for 646 of 1,591 bits on average, conditional on the shared vocabulary. The same analysis with broad actions gives 41.5%.')
paragraph(596,'Allocating only the cost of the winning dictionary gives a different question and a different answer. Taipale’s share varies from 34.7% with technical qualifiers to 50.8% with broad actions alone.')
note(642,70,'EVIDENCE LIMIT',
     'Antigravity Agent can denote a Git account and Astra a relayed review. Information shares depend on the chosen representation. They cannot determine priority, originality or a fair division of authorship.')
c.showPage()
head(3,'What did the preamble leave open?',
     'Taipale wanted measured knowledge to work together with learned features. The audit identifies several consequential choices that the objective left open.')
assert item(163,'01    Detecting an omission',
 'Taipale specified the adversarial loop and the search for a new critic. Gemini implemented the first ASA. ChatGPT drafted the recursive extension and an Antigravity session implemented it.')<232
assert item(232,'02    Choosing who acts next',
 'Taipale placed the hierarchy outside the loop. A ChatGPT review credited as Astra proposed a director, critic and matched tests. Gemini implemented the controller and formalised when directing pays.')<300
assert item(300,'03    Music, composition and representation',
 'Taipale specified nesting, local and global tests, and a general composer. Antigravity transferred the mixer checks. Gemini built SemanticComposer. Codex implemented the two-way language search and grounding test that Taipale requested.')<378
title(389,'Two tests that qualify the result')
paragraph(409,'Reuse has limits. Even allowing access to the correct answer, other research directions supply only 293 of 427 detailed capabilities counted across groups. They can fully recover only inference and duality. Shared records make this an optimistic upper bound.')
paragraph(464,'The smallest dictionary costs more than the table. Encoding its features and destinations takes 3,251 bits. A direct bitmap needs 2,265 bits. The dictionary makes the sources inspectable but costs extra information at this scale.')
title(529,'The next decisive test')
paragraph(549,'Have independent readers code the claims with identities hidden. Then withhold whole conversations and ask whether the remaining ingredients recover executable behaviour. Revisit any ranking that moves materially when a reader changes the vocabulary.')
txt(54,609,'Original research request',10,True,teal)
paragraph(626,'OK, but can you use urH-ASA to derive the minimal set of independent ideas from which SC can reconstruct SAN, and attribute those to the contributors? Use MDL to estimate their relative contributions.',sz=9.5,lead=13)
box(54,667,504,.7,line)
txt(54,686,'OpenAI Codex  /  GPT-6',9,True)
txt(54,701,'Research data  0c3a4759',9,False,gray)
txt(234,686,'Results   /   SHA-256',9,True)
txt(234,701,checksum,8.3,False,gray)
c.showPage()
c.save()
