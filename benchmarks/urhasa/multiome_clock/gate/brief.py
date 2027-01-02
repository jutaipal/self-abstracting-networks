"""Vector research brief based on the archived point predictions and audit."""
from pathlib import Path
import hashlib,json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
import numpy as np
import pandas as pd

g=Path(__file__).resolve().parent
summary=(g/'summary.json').read_bytes()
s=json.loads(summary)
sha=hashlib.sha256(summary).hexdigest()
for name,h in s['sha256'].items():
    assert hashlib.sha256((g/'results'/name).read_bytes()).hexdigest()==h
scale=pd.read_table(g/'results/scale_libraries.tsv')
held=scale[scale.tag=='panel0_0_1']
assert len(held)==3
repo='https://github.com/jutaipal/self-abstracting-networks/tree/b3384fbc29f84bdbc14dbda084bd090df4a9973c/benchmarks/urhasa/multiome_clock/gate'
geo='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='
c=Canvas(str(g/'SC-corrections.pdf'),pagesize=A4,invariant=1)
c.setTitle('How much of an SC correction should H-ASA accept?')
c.setAuthor('OpenAI Codex')
W,H=A4
L=54; R=W-L; A=R-L
teal='#006D68';ochre='#9A5618';black='#222222';slate='#405972';pale='#ECF4F6'
B='Helvetica-Bold';F='Helvetica'
def t(x,y,v,size=10.5,font=F,color=black,anchor='left'):
    c.setFillColor(HexColor(color));c.setFont(font,size)
    {'left':c.drawString,'right':c.drawRightString,'mid':c.drawCentredString}[anchor](x,H-y,str(v))
def line(x,y,u,v,color=black,weight=.8):
    c.setStrokeColor(HexColor(color));c.setLineWidth(weight);c.line(x,H-y,u,H-v)
def par(y,body,x=L,w=A,size=10.7,lead=14.7,font=F):
    a=Paragraph(body,ParagraphStyle('body',fontName=font,fontSize=size,leading=lead,textColor=HexColor(black)))
    _,h=a.wrap(w,900);a.drawOn(c,x,H-y-h);print(round(y),round(y+h))
def box(y,h,body):
    c.setFillColor(HexColor(pale));c.rect(L,H-y-h,A,h,stroke=0,fill=1)
    par(y+10,body,L+12,A-24,10.35,14)
def page(i,tag,title,deck):
    t(L,47,'SELF-ABSTRACTING NETWORKS    /    SINGLE-CELL MULTIOME',9.4,B,teal)
    t(R,47,tag+'     /     '+str(i),9.4,B,teal,'right');line(L,57,R,57,teal)
    t(L,88,title,20,B)
    par(103,deck,size=12.4,lead=16.2,font='Times-Roman')
def head(y,v):t(L,y,v,13,B,teal)
def foot():
    line(L,770,R,770,slate,.55)
    for x,n,url in [(L,'GSE276058',geo+'GSE276058'),(L+68,'GSE223041',geo+'GSE223041'),(L+137,'Code and data tables',repo)]:
        t(x,789,n,9.4,F,teal);c.linkURL(url,(x,H-792,x+c.stringWidth(n,F,9.4),H-778))
    t(R,789,'OpenAI Codex    /    2 January 2027',9.4,F,slate,'right')
    t(L,805,'Analysis    b3384fbc',9.2,F,slate)
    t(R,805,'Summary SHA-256    '+sha,8.2,F,slate,'right')
    c.showPage()
def table(y,cols,body,step=22):
    line(L,y,R,y)
    for i,row in enumerate(body):
        yy=y+15+step*i
        for j,word in enumerate(row):
            t(L+cols[j],yy,word,10.4,B if i==0 else F,black,'right' if j else 'left')
        if not i:line(L,yy+6,R,yy+6,slate,.5)
    line(L,yy+8,R,yy+8)

page(1,'Independent test','When should H-ASA accept an SC correction?',
     'A model can predict too little variation and still propose a correction that is too large. In an independent mouse time course, the only correction that passed the new rule increased error in all three libraries from the held day.')
c.setFillColor(HexColor('#F2F5F6'));c.rect(L,H-220,A,57,fill=1,stroke=0)
for j,(v,tag) in enumerate([(f"{s['retained']:,}",'Paired nuclei'),('1 of 6','Corrections admitted'),('+0.90%','Error on the accepted task')]):
    xx=L+13+j*159
    t(xx,187,v,15.3,B,teal if j<2 else ochre);t(xx,206,tag,10,F)
head(251,'What was held out')
par(263,'We trained Semantic Composer (SC) on a mouse neural differentiation series. SC learned how to adjust a prediction from a single shared direction using the extra information in a full ridge model. H-ASA normally blocks a proposal when it predicts too little variation across the measured features.')
par(338,'We froze SC and tested the decision rule on mouse embryoid bodies. For each of days 2, 4 and 6, we withheld all its libraries. On the other two days, one library per day trained the maps. Separate libraries screened and confirmed the proposed change. We predicted RNA from chromatin accessibility and then reversed the direction.')
head(427,'Prediction within the held libraries')
pol={r['policy']:r for r in s['primary']}
rows=[['Decision rule','Used','Harmful','Mean R²','MSE reduction']]
for label,key in [('Native H-ASA','native'),('New exception','local'),('SC without a gate','sc'),('Direct ridge','full')]:
    z=pol[key];rows.append([label,str(z['accepted']),str(z['nonbenefit']),f"{z['r2']:.3%}",f"{z['gain']:.3%}"])
table(444,[0,204,281,370,A],rows)
par(573,'Positive reductions mean lower mean squared error (MSE) than the rank-one model. Each of the six tasks gets equal weight. Libraries within a day count equally. The native rule retained the rank-one model in every task.',size=10.2,lead=14)
box(641,96,'<b>What failed on day 2?</b> For RNA predicted from chromatin, the full SC correction cut error by 2.19% on the screening day and 2.80% on the confirmation day. The same correction increased error by 0.87%, 1.09% and 0.74% in the three unseen libraries. A stricter sequencing-depth filter reproduced the failure.')
foot()

page(2,'Derivation','Direction and magnitude give different answers',
     'urH-ASA translated the difference between two squared losses into a simple test. A correction must align with the remaining error strongly enough to pay for its own size.')
head(176,'The quantity that must transfer')
par(188,'Let e be the observed response minus the rank-one prediction, d the proposed change and a the fraction applied. For a nonzero change define k as the dot product of e and d divided by the squared length of d. The gain is the decrease in total squared error.')
t(W/2,266,'Gain = a × squared length of d × (2k − a)',14,B,teal,'mid')
par(284,'For a positive step the correction helps exactly when k exceeds a / 2. On day 2, k ranged from 0.399 to 0.431. A full step requires k above 0.5. Half a step requires only 0.25. These held-day values explain the error after the fact.')
t(L,371,'a   Day 2, ATAC to RNA',12,B)
t(L+258,371,'b   Error reduction by library',12,B)
t(L,392,'MSE reduction (%)',10.5,F);t(L+258,392,'MSE reduction (%)',10.5,F)
for j in (0,1):
    x=L+(27 if j==0 else 285)
    def Y(v):return 482-60*v
    line(x,406,x,557);line(x,557,x+175,557)
    for yy in (-1,0,1):
        line(x-3,Y(yy),x,Y(yy));t(x-6,Y(yy)+3.5,str(yy),10.5,F,black,'right')
    if j==0:
        def X(v):return x+174*v
        for u in (0,.5,1):
            line(X(u),557,X(u),560);t(X(u),574,str(u),10.5,F,black,'mid')
        vals=np.linspace(0,1,101)
        gcurve=np.mean([r.raw*100*vals*(2*r.k_test-vals)/(2*r.k_test-1) for r in held.itertuples()],axis=0)
        for q in range(100):
            line(X(vals[q]),Y(gcurve[q]),X(vals[q+1]),Y(gcurve[q+1]),teal,1.8)
        for a,v in [(1,held.raw.mean()),(held.alpha.mean(),held.scaled.mean())]:
            c.setFillColor(HexColor(ochre if a==1 else teal));c.circle(X(a),H-Y(v*100),3,fill=1,stroke=0)
        t(X(.57),422,'Scaled',10.5,F,teal);t(X(.93),540,'Full',10.5,F,ochre,'right')
        t(x+87,595,'Fraction applied',10.5,F,black,'mid')
    else:
        for z,r in enumerate(held.itertuples()):
            first=x+24+55*z
            for dx,v,col in [(-8,r.raw,ochre),(8,r.scaled,teal)]:
                c.setFillColor(HexColor(col));c.rect(first+dx-6,H-Y(0),12,60*v*100,stroke=0,fill=1)
            t(first,574,str(z+1),10.5,F,black,'mid')
        t(x+170,416,'Scaled',10.5,F,teal,'right');t(x+170,550,'Full',10.5,F,ochre,'right')
        t(x+87,595,'Library',10.5,F,black,'mid')
par(614,'The curve averages relative improvements across the three libraries. Scaling the correction to 0.480 of its original size reduced MSE by 0.920% on average. The scale came from the two training days in an exploratory follow-up.',size=10.2,lead=14)
box(678,73,'<b>Why the shuffle test missed this failure.</b> A positive rescaling preserves the standardised evidence that each correction belongs to its nucleus. The size that minimises prediction error can still change from one day to another.')
foot()

page(3,'Follow-up','A smaller step helped, with one false alarm',
     'The initial test suggested estimating the step size before asking H-ASA to accept a correction. The follow-up used the same nuclei, so it needs independent confirmation.')
head(174,'How we chose the step')
par(187,'Use one training day to predict the other and calculate k. Reverse their roles. Apply the smaller estimate, limited to the range from zero to one. This maximises the worse of the two gains per unit of correction energy. We kept the same confirmation checks and repeated the analysis on the next 128 features in each assay.')
rows=[['Result','First 128','Next 128']]
e=list(s['exploratory'].values())
for name,key in [('Corrections accepted','accepted'),('Accepted tasks with higher MSE','harm')]:
    rows.append([name]+[str(m[key])+' of 6' if key=='accepted' else str(m[key]) for m in e])
for name,key in [('Scaled correction with gate','gated'),('Scaled correction without gate','scaled'),('Fixed half step without gate','half'),('Direct ridge','ridge')]:
    rows.append([name]+[f"{m['mean_gain'][key]:.3%}" for m in e])
rows.append(['Additional null approvals']+[f"{len(z['null']['added'])} / 11,988" for z in e])
table(265,[0,358,A],rows,21)
par(451,'Percentages give MSE reduction across all six tasks per panel. The fixed half step was suggested by day 2. It outperformed the proposed gate on both panels. All 17 accepted library comparisons improved mean error, although six had more errors above three scaled units.',size=10.3,lead=14)
head(533,'What counts as a false positive?')
par(545,'We swapped whole residual profiles between matched nuclei. A second control removed each pair’s mean residual. Neither the native nor the initial rule accepted any of 11,988 null allocations. After scaling, one matched swap passed on the second panel. Pair means can carry signal, so this is a false alarm for the pairing test. No centred control passed.')
box(630,64,'<b>Keep the native gate.</b> The next test should freeze the half step, the scaled rule and direct ridge before examining a fresh series. A bound on false alarms under matched swaps cannot guarantee benefit on an unseen day.')
par(707,'<b>Research question</b>   OK, fix the metadata check and rerun. Can urH-ASA derive when H-ASA should accept SC corrections despite suppressed variation, without increasing false positives? Test on the independent dataset and commit on the same branch.',size=9.3,lead=12.4)
foot()
c.save()
