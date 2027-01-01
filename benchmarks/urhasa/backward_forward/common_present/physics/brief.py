"""Render the four-page human research brief from the committed numerical runs."""
from pathlib import Path
import csv
import hashlib
import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'out'
REV = '75c0efc04f527b6880fa9c6171db12f75e09c9e7'
WEB = 'https://github.com/jutaipal/self-abstracting-networks/tree/'+REV+'/benchmarks/urhasa/backward_forward/common_present/physics'
def read(k):
    return json.loads((OUT/(k+'.json')).read_text())
S,INV,ALT,CHECK,CLOCK,AB = map(read, ('summary','inverse','alternatives','extra_scores','clocks','ablations'))
digest=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(OUT.glob('*.json')))).hexdigest()
F,B='Helvetica','Helvetica-Bold'
ink,teal,blue,ochre='#222222','#006D68','#4C6488','#986016'
c=Canvas(str(ROOT/'Compositional_Theory_of_Everything.pdf'),pagesize=(612,792),invariant=1)
c.setTitle('Compositional Theory of Everything | Three tests with measured data')
c.setAuthor('OpenAI Codex | Research question by Jussi Taipale')
def text(x,y,t,s=11,b=False,col=ink,right=False,href=None):
    f=B if b else F
    c.setFont(f,s)
    c.setFillColor(HexColor(col))
    w=c.stringWidth(t,f,s)
    x=x-w if right else x
    assert x+w<=577 and x>=30,(t,x,w)
    c.drawString(x,y,t)
    if href: c.linkURL(href,(x,y-2,x+w,y+s),relative=0)
def para(y,t,w=524,x=44,s=11.5,step=16,col=ink):
    for z in simpleSplit(t,F,s,w):
        text(x,y,z,s,col=col)
        y-=step
    return y
def line(x,y,a,b,col=ink,thick=.75):
    c.setLineWidth(thick)
    c.setStrokeColor(HexColor(col))
    c.line(x,y,a,b)
def head(page,title,deck):
    text(44,752,'Self-abstracting networks    /    Physics',11,True,teal)
    text(568,752,'Research brief     1 January 2027',11,False,ink,True)
    line(44,740,568,740,teal,1.4)
    text(44,697,title,25,True)
    assert para(664,deck,s=13,step=18) >= 607
    line(44,43,568,43)
    text(44,23,'Data and executable checks    /    '+REV[:8],10,True,teal,href=WEB)
    text(568,23,f'{page}   /   4',10,True,ink,True)
def section(y,t):
    text(44,y,t,14,True,teal)

head(1,'Compositional Theory of Everything',
     'Do small-scale and large-scale laws predict more together? In three tests, combining physical ingredients helped explain the measurements. Direct algebra reproduced every forecast.')
section(590,'What we gave the search')
para(566,'We supplied the physical quantities, candidate laws and boundary conditions. Semantic Composer (SC) connected the components. The urH-ASA program searched for expressions with the right units. Earlier data then selected a model. Later measurements were hidden from the fitting code, although the papers were already public.')
section(472,'How well did the models predict 16 white dwarf radii?')
text(44,451,'Mean absolute percentage error, lower is better',11)
for i,(name,k,col) in enumerate([('Mass and temperature','empirical_MT',blue),
    ('Selected composition','selected',teal),('Mass alone','mass',ink),
    ('Cold star formula','cold_Nauenberg',ink)]):
    y=415-i*34
    val=S['radii'][k]['mape']
    text(44,y,name,11)
    line(200,y+4,200+val*22,y+4,col,9)
    text(211+val*22,y,f'{val:.2f}%',11,col=col)
line(200,438,200,290)
line(200,290,508,290)
for t in [0,7,14]:
    x=200+22*t
    line(x,290,x,285)
    text(x-4,270,str(t),11)
section(230,'Temperature carried much of the predictive information')
para(205,'Ten older observations from eight studies supplied the training data. Dropping temperature raised error from 5.03% to 12.48%. An ordinary regression using mass and temperature achieved 3.97%. The difference from the selected model was uncertain across 16 binaries from one paper.')
para(121,'Electron pressure and gravity motivate the model. The fitted exponent also absorbs missing physics, including variation in stellar composition. Its value cannot identify a fundamental law.',col=blue)
c.showPage()

head(2,'What are the pieces made of?',
     'A frequency measures a combination of two quantities. Adding a measurement in space can tell us which combinations remain possible.')
section(590,'Same neutron frequencies, different heights')
para(566,'Let D denote the reduced Planck constant divided by neutron mass, and g denote gravity. In a uniform field, doubling g and multiplying D by four leaves every resonant frequency unchanged. It doubles each turning height. The converse holds when g is halved and D is quartered.')
text(44,488,'Turning heights above the mirror (µm)',12,True)
# Each row is a pair of state heights. Vertical grouping is categorical.
for j,(lab,xx,col) in enumerate([('Half gravity',ALT[0]['heights_um'],blue),
    ('Reference',ALT[1]['heights_um'],teal),('Measured',[12.2,21.6],ink),
    ('Double gravity',ALT[2]['heights_um'],ochre)]):
    y=449-j*42
    text(44,y,lab,11)
    for i,num in enumerate(xx):
        x=154+7.7*num
        if j==2:
            dx=7.7*([1.8**2+.7**2,2.2**2+.7**2][i])**.5
            line(x-dx,y+3,x+dx,y+3,ink,1.4)
        c.setFillColor(HexColor(col))
        c.circle(x,y+3,4,fill=1,stroke=0)
        text(x-11,y+13,f'{num:.1f}',11,col=col)
line(154,477,154,302)
line(154,302,539,302)
for t in (0,25,50):
    x=154+t*7.7
    line(x,302,x,297)
    text(x-5,283,str(t),11)
para(254,'Each row shows the first and second states, left to right. Measured uncertainties combine the quoted systematic and statistical components in quadrature. Altered constants are hypothetical.',s=10.5,step=14)
section(196,'What the inverse calculation recovered')
para(172,'The five early resonances fix a frequency scale. The two measured heights add a length scale. Their combination estimated g at %.2f m/s², against a local reference of %.3f m/s². The estimate for D was %.1f%% low. This is a coarse reconstruction with shared experimental uncertainties.'%(INV['both']['g'],INV['reference']['g'],100*(1-INV['both']['D']/INV['reference']['D'])))
para(90,'This inference assumes the mirror, the quantum kinetic term and a linear potential. Other laws may describe the same observations.',col=blue,s=11)
c.showPage()

head(3,'Who did the predictive work?',
     'We removed each program in turn. The physical assumptions, allowed models, measurements and scoring rules stayed fixed.')
section(590,'Four ways to calculate the same forecast')
for x,t in [(44,'Assembly'),(185,'Scale calculation'),(365,'Neutrons'),(475,'Stars')]:
    text(x,555,t,11,True)
line(44,542,568,542)
with (ROOT/'data/neutrons_targets.csv').open() as f:
    hz=[float(row['Hz']) for row in csv.DictReader(f)][1:]
with (ROOT/'data/dwarfs_targets.csv').open() as f:
    radii=[float(row['R']) for row in csv.DictReader(f)]
for i,r in enumerate(AB):
    pred=r['predictions']
    mae=sum(abs(x-y) for x,y in zip(hz,pred['neutrons'][1:],strict=True))/len(hz)
    mape=100*sum(abs(x/y-1) for x,y in zip(pred['dwarfs'],radii,strict=True))/len(radii)
    y=520-i*24
    for x,t in [(44,'SC' if r['SC'] else 'Direct'),
        (185,'urH-ASA' if r['urHASA'] else 'Linear algebra'),
        (365,'%.3f Hz'%mae),
        (475,'%.2f%%'%mape)]:
        text(x,y,t,11,col=teal if i==3 else ink)
line(44,434,568,434)
para(413,'Mean absolute error for three later frequency estimates and mean absolute percentage error for 16 stellar radii. All four configurations forecast the same values to numerical precision.',s=10.5,step=14)
section(359,'Neutrons in Earth’s gravity')
para(335,'A freely moving quantum particle above one mirror has no bound ladder without a confining force. Classical gravity alone supplies no discrete transition frequencies. Combining the two reproduced the standard Airy spectrum. Refitting its scale on the early data reduced the error to 0.128 Hz.')
para(253,'All three later estimates were higher than the fixed-scale prediction. Some share a model-based fit. All 12 within-campaign permutations chose the linear potential. Only the true assignment fitted closely, so selecting the expected law alone is a weak test.',col=blue)
section(163,'Quantum clocks at different heights')
para(139,'For two laboratory gradients, the composed forecast matched weak-field general relativity alone. Both predictions were within 0.6 quoted uncertainty units. The atomic frequency cancels in the fractional shift. The clock supplies the measurement, gravity supplies the prediction.')
c.showPage()

head(4,'What would change the conclusion?',
     'The comparison measures calculation after the model family has been supplied. It leaves open whether the tools help scientists find better families.')
section(596,'Two experiments that could decide more')
para(570,'First, have a separate group withhold raw neutron transmission curves, including off-resonance measurements. Predict them with calibration and detector response frozen. New field strengths or particle masses would vary the ingredients independently.')
para(504,'Second, randomise unfamiliar research tasks across four teams or sessions with the same scientist and AI baseline, varying access to each tool. Match time and compute. Score blinded predictions, time to a valid model and how often the search confidently fails.')
section(414,'Measurements and earlier work')
links=[
('Parsons et al. (2017), white dwarf masses and radii, Table 2','https://arxiv.org/abs/1706.05016'),
('Bosina (2025), neutron transitions, slide 13, and Micko et al. (2023), systematics','https://arxiv.org/abs/2301.08583'),
('Nesvizhevsky et al. (2005), neutron characteristic heights, p. 491',WEB+'/data'),
('Chou et al. (2010), aluminium clock contrast, Fig. 3','https://doi.org/10.1126/science.1192720'),
('Bothwell et al., strontium gradient, Table 1','https://arxiv.org/abs/2109.12238'),
('Zheng et al., miniature clock network, Table 1','https://arxiv.org/abs/2207.07145')]
for i,(t,url) in enumerate(links):
    text(44,390-17*i,t,10.5,col=blue,href=url)
section(267,'Research questions from Jussi Taipale')
y=244
for line0 in ["Also what are the pieces made of? I can see the utility of adding small to large, Yngvie sounds nice inside Gary Moore, but what is the origin of the pieces?","And then, can you now use urH-ASA and SC to derive the composition from real physics data, particularly QM and gravity, and test whether it predicts unseen observations better than the two theories separately? Commit.","Is there some reason to think that we are right, is Scientist + Astra + SC + urH-ASA stronger than Astra + Scientist. As written in the repo, AI did a lot of the heavy lifting, but is the real lifter the SC urH-ASA frame? or is that the math with nested graph and math??"]:
    y=para(y,line0,s=10,step=13)-6
assert y>=101,y
line(44,100,568,100)
text(44,82,'Analysis and code',10,True)
text(44,64,'OpenAI Codex (GPT-6)',10)
text(206,82,'SHA-256 of sorted JSON results',10,True)
text(206,64,digest,8.6)
c.showPage()
c.save()
