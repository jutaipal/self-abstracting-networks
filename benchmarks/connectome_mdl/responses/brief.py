"""Four-page vector research brief generated from the published run."""
import hashlib,json,sys
from pathlib import Path
import pandas as pd
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics as font
from reportlab.pdfgen.canvas import Canvas

for k,v in [('R','Regular'),('B','Bold')]:
    font.registerFont(TTFont(k,'/usr/share/fonts/truetype/liberation/LiberationSans-'+v+'.ttf'))
root=Path('results')
worm,fly,audit=[json.loads((root/(tag+'.json')).read_text()) for tag in ['worm','fly','audit']]
data=pd.read_csv(root/'display.csv.gz')
c=Canvas(sys.argv[1],pagesize=(612,792),invariant=1)
c.setTitle('Can connectome equations predict recorded responses?')
c.setAuthor('SAN research study')
L,R=54,558
K,T,B,O,G,Q='#222222','#006E67','#405F90','#996618','#465459','#CAD5D5'
def text(x,y,s,b=False,col=K,n=10,align=0):
    s=str(s); f='B' if b else 'R'
    a=x-align*font.stringWidth(s,f,n)
    if a<39 or a+font.stringWidth(s,f,n)>577:print('margin',p,s)
    c.setFillColor(HexColor(col));c.setFont(f,n);c.drawString(a,792-y,s)
def line(x,y,u,v,col=Q,w=.75):
    c.setLineWidth(w);c.setStrokeColor(HexColor(col));c.line(x,792-y,u,792-v)
def para(y,s,size=10,space=14,width=504,col=K):
    for a in simpleSplit(s,'R',size,width):
        text(L,y,a,n=size,col=col);y+=space
    return y
def head(y,s):
    text(L,y,s,True,T,13)
def begin(n,section,title,deck):
    global p
    p=n
    c.bookmarkPage('p'+str(p));c.addOutlineEntry(title,'p'+str(p))
    text(L,42,'SAN    /    NEURAL RESPONSE STUDY     •     '+section.upper(),True,T)
    text(R,42,'1 January 2027',False,G,10,1)
    line(L,54,R,54,T,1.1)
    text(L,89,title,True,K,20)
    print(p,'deck',para(112,deck,11.4,15.5))
def end():
    line(L,742,R,742)
    text(L,761,'Connectome equations and recordings    /    Exploratory analysis',col=G)
    text(R,761,str(p)+'   /   4',True,T,10,1)
    c.showPage()
def table(y,labels,rows,cols,step=23):
    for j,row in enumerate([labels]+rows):
        for k,(s,x) in enumerate(zip(row,cols,strict=True)):
            text(x,y,s,j==0,T if j==0 else K,10,int(k>0))
        line(L,y+6,R,y+6,G if j==0 else Q)
        y+=step
    return y
def plot(y,fold,h,limit):
    part=data[data.fold==fold]
    x0=83;x1=462
    t=part.time.values
    xx=x0+(x1-x0)*(t-t[0])/(t[-1]-t[0])
    line(x0,y,x0,y+h,K);line(x0,y+h,x1,y+h,K)
    for j in [0,limit/2,limit]:
        v=y+h*(1-j/limit)
        line(x0-4,v,x0,v,K)
        text(x0-8,v+3,f'{j:g}',align=1)
    for k in (155,180,205):
        pos=x0+(x1-x0)*(k-t[0])/(t[-1]-t[0])
        line(pos,y+h,pos,y+h+4,K)
        text(pos,y+h+16,k,align=.5)
    for col,name,label,dest in [(T,'animal_mean','Recorded',.72),(B,'full','Predicted',.32)]:
        yy=y+h*(1-part[name].values/limit)
        x=xx[0]
        path=c.beginPath();path.moveTo(x,792-yy[0])
        for i,j in zip(xx[1:],yy[1:]):path.lineTo(i,792-j)
        c.setStrokeColor(HexColor(col));c.setLineWidth(1.05);c.drawPath(path)
        line(x1,yy[-1],x1+19,y+dest*h-3,col)
        text(x1+22,y+dest*h,label,True,col)
def ref(y,label,url):
    text(L,y,label,False,B)
    c.linkURL(url,(L,792-y-2,L+font.stringWidth(label,'R',10),792-y+10),thickness=0)
begin(1,'Overview','Can wiring equations predict neural responses?',
      'An exact translation of a connectome preserves every contact-weighted sum. Recordings let us ask a harder question. Can equations learned without anatomical partitions predict how neurons respond to stimulation?')
for x,number,label,desc in [(L,'9,764','Worm neuron pairs','Held-out stimulation'),(229,'65','Larvae in the test set','93 calcium traces'),(404,'0.717','Fly timing correlation','Mean across animals')]:
    line(x,173,x+153,173,T,1.3)
    text(x,199,number,True,T,17);text(x,217,label,True);text(x,232,desc,col=G)
head(268,'a    What the graph preserves')
para(290,'For each neuron j, multiply each sender’s value by its number of contacts onto j, then add. The graph and its nested equations agree for all inputs in the four previously translated matrices. Reusing an input sum at several targets is an algebraic choice. It does not identify a physical intermediate neuron.')
text(L+15,352,'Input at cell j   =   sum of direct contributions   +   sum of shared contributions',True,B,11)
line(L,338,L,358,B,2)
head(394,'b    What the recordings show')
table(418,['Held-out endpoint','Nested model','Comparison'],[
    ['Worm response amplitude, R²','−0.0013','Direct contacts    0.0025'],
    ['Larval receptor timing, mean r','0.717','Linear filter    0.723'],
    ['Larval receptor amplitude, R²','−0.080','Linear filter    −0.049']], [L,360,R],25)
para(536,'Worm recordings measure responses in other neurons after stimulating a named cell [1]. The fly recordings measure how sensory neurons respond to odour [2]. They cover the input side of the fly circuit. Downstream responses in the mushroom body or descending neurons remain untested.')
head(618,'c    Which computation earned its place?')
para(640,'The fly recordings support using recent stimulus history to track response timing. A conventional linear filter performed as well as the nested equations on this measure. The more flexible model gave no clear evidence that multiplication or a square root was physiologically necessary. Neither species yielded a validated whole-brain activity model.')
end()

begin(2,'Worm','Direct contacts explained little variation',
      'The worm atlas contains repeated measurements of calcium responses after optogenetic stimulation [1]. We asked whether a rule learned from one set of stimulated neurons could predict responses to stimulation of unfamiliar cells.')
head(180,'a    A test across neuron identities')
para(203,'Of 300 atlas identities, 277 matched the 279-cell wiring map [3]. The two AWC identities defined by functional state could not be assigned to left and right. We excluded self-stimulation and required at least three trials. The analysis retained 65,654 observations across 129 stimulated and 164 responding neurons.')
para(269,'The response was the median trial ΔF/F for each directed pair. In each of five folds, held-out stimulation groups were absent from fitting and validation on either side of the pair. A related-name rule grouped left and right cells and numbered families. The atlas lacks individual animal IDs for these trials, so the test cannot show transfer to new worms.')
head(351,'b    Held-out response error')
rows=[]
for label,name in [('Training mean','mean'),('Chemical and electrical contacts','direct'),('Single-step terms only','one_hop'),('All nested candidates','full'),('Linear paths with ridge regression','walk_ridge')]:
    q=worm['scores'][name]
    rows.append([label,f"{q['r2']:.4f}".replace('-','−'),f"{q['mae']:.4f}",f"{q['q95']:.4f}"])
table(377,['Model','R²','Mean absolute error','95th percentile'],rows,[L,310,444,R],22.5)
para(531,'The error columns are absolute deviations in ΔF/F. The full model fell back to the training mean in three folds. In the others it used gap-junction input and normalised paths with two connections. In 29 of 39 shuffled assignments of stimulation identities, refitting gave an R² at least as high as observed (plus-one P = 0.75).')
head(619,'c    Could the search have found a real hierarchy?')
para(642,'On the same wiring and sampling pattern, we planted the square root of a chemical step followed by an electrical step. The search recovered that expression in all five noisy simulations (R² about 0.987), and selected no terms in five pure-noise runs. This establishes sensitivity to a strong signal inside the search vocabulary. Real trial medians were much less reproducible. Across 4,493 pairs with at least six trials, median split-half correlation was 0.296.')
end()

begin(3,'Larval fly','Timing transferred better than amplitude',
      'The archive contains 198 recordings from 84 larvae across nine olfactory receptor types [2]. We trained on odour sequences and tested on a separate interval of the complementary sequence, holding out animals and entire receptor types.')
head(178,'a    Response to changing odour concentration')
text(L,199,'Mean ΔF/F for 21 held-out larvae    •    Or35a, Or59a and Or22c',col=G)
plot(217,0,115,1.6)
text(265,368,'Recording time (s)',align=.5)
para(393,'The first test fold is shown in full. The prediction uses only the calibrated stimulus history. Its peaks often occur near the measured peaks, but it overshoots their height. The trace is an animal-weighted average. The table scores individual traces before averaging correlations within animals and then across the 65 test animals.')
head(461,'b    What changes when operations are removed?')
rows=[]
for name,k in [('One operation per term','one_op'),('No moving averages','no_average'),('No explicit delay','no_delay'),('Linear compositions only','linear'),('All nested candidates','full'),('385-coefficient linear filter','FIR')]:
    r=fly['mean_correlations'][k]['animal_mean_r']
    z=fly['blind']['metrics'][k]
    rows.append([name,f'{r:.3f}',f"{z['r2']:.3f}".replace('-','−'),f"{z['rmse']:.3f}"])
table(486,['Model','Mean r','Pooled R²','RMSE'],rows,[L,365,465,R],21)
para(655,'The unfiltered stimulus alone had mean r = 0.140. Composing operations improved timing by 0.044 over single operations. Removing all nonlinear terms changed r by only 0.002. Negative pooled R² means the predicted levels were less accurate than a constant equal to the test-set mean. Calcium indicator dynamics may account for part of the temporal smoothing.')
end()

begin(4,'Methods and interpretation','What the search learned and what it assumed',
      'We supplied arithmetic and signal-processing operations. The urH-ASA search composed them across an entire wiring matrix or a full stimulus trace. No anatomical boundaries or example circuit equations entered the search.')
head(178,'a    The computational hierarchy')
para(201,'The worm search considered 428 expressions involving chemical or electrical propagation, normalisation, logarithms, square roots and pointwise products. The fly search considered 621 expressions using causal moving averages, delays, products and square roots. Candidate terms could contain up to three operations. A new regression step chose and weighted up to eight terms. Validation favoured shorter programs among near ties.')
para(282,'For example, one fly fold selected the following equation. The input x is the measured relative odour stimulus. Averages are causal and include the present frame. The sampling interval is 32.03 ms.')
text(L+14,331,'Predicted ΔF/F   =   −0.223   +   2.572 × average over 16 frames',True,B,11)
text(L+14,350,'                                       of the 64-frame average of x²',True,B,11)
line(L,318,L,355,B,2)
para(380,'Other folds chose different terms. The writer found no further saving from creating reusable function definitions. The timing advantage over the linear-only search was −0.0022 (paired 95% interval −0.0133 to 0.0085). This interval resamples animals with the fitted predictions fixed. Only three receptor-group folds were tested.')
head(461,'b    What would test the fly connectome itself?')
para(484,'All 42 olfactory sensory inputs in the axon-to-dendrite graph [4] have zero incoming edges in that matrix. We matched candidate input ports using their strongest link to a named projection neuron. Functional testing of those links requires independent downstream recordings for the same stimuli. A useful comparison would measure projection neurons and then mushroom body outputs while withholding entire animals and odours.')
head(579,'c    Data and reproducibility')
ref(603,'[1] Randi et al.   Nature (2023)   •   Neural signal propagation atlas   •   10.1038/s41586-023-06683-4','https://doi.org/10.1038/s41586-023-06683-4')
ref(621,'[2] Si et al.   Neuron (2019)   •   Larval olfactory receptor responses   •   10.1016/j.neuron.2018.12.030','https://doi.org/10.1016/j.neuron.2018.12.030')
ref(639,'[3] Varshney et al.   PLOS Computational Biology (2011)   •   10.1371/journal.pcbi.1001066','https://doi.org/10.1371/journal.pcbi.1001066')
ref(657,'[4] Winding et al.   Science (2023)   •   The connectome of an insect brain   •   10.1126/science.add9330','https://doi.org/10.1126/science.add9330')
ref(681,'Analysis files     /     SAN   •   urHASA-connectome-mdl   •   data snapshot 9f12c18a','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/responses')
text(L,710,'Results SHA-256 prefixes',True)
for x,k in [(203,'worm'),(382,'fly')]:
    text(x,710,k+'    '+hashlib.sha256((root/(k+'.json')).read_bytes()).hexdigest()[:16],col=G)
end()
c.save()
