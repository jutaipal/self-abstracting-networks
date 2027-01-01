"""Render the three-page brief with ReportLab 4.4.10. Run after replay.sh."""
from pathlib import Path
import hashlib
import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here = Path(__file__).resolve().parent
out = here/'out'
p = json.loads((out/'proposal.json').read_text())
score = json.loads((out/'recovery.json').read_text())
frozen = json.loads((out/'forecast.json').read_text())
digest = hashlib.sha256(b''.join(f.read_bytes() for f in sorted(out.glob('*.json')))).hexdigest()
commit = 'c37e5182acd88970dfa147f84781b8bcbcefdb85'
link = 'https://github.com/jutaipal/self-abstracting-networks/tree/'+commit+'/benchmarks/urhasa/backward_forward/common_present/physics/design'
c = Canvas(str(here/'Neutron_experiment_design.pdf'),pagesize=(612,792),invariant=1)
c.setTitle('Which measurements could expose a missing term?')
c.setAuthor('OpenAI Codex | Research question by Jussi Taipale')
ink,teal,blue,ochre = '#222222','#006B67','#496486','#986019'
regular,bold = 'Helvetica','Helvetica-Bold'


def text(x,y,t,size=10,b=False,col=ink,align='left',href=''):
    f = bold if b else regular
    w = c.stringWidth(t,f,size)
    x -= {'left':0,'right':w,'centre':w/2}[align]
    assert x>=43 and x+w<=569,(t,x,x+w)
    c.setFont(f,size)
    c.setFillColor(HexColor(col))
    c.drawString(x,y,t)
    if href:
        c.linkURL(href,(x,y-2,x+w,y+size))


def para(y,t,x=54,w=504,size=10,step=14):
    for s in simpleSplit(t,regular,size,w):
        text(x,y,s,size)
        y -= step
    return y


def line(x,y,a,b,col=ink,lw=.8):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.line(x,y,a,b)


def dot(x,y,col,r=4):
    c.setFillColor(HexColor(col))
    c.circle(x,y,r,stroke=0,fill=1)


def header(page,title,deck):
    text(54,745,'SELF-ABSTRACTING NETWORKS    /    QUANTUM MECHANICS AND GRAVITY',10,True,teal)
    text(558,745,'1 January 2027     /     '+str(page),10,False,ink,'right')
    line(54,735,558,735,teal,1.2)
    text(54,701,title,20,True)
    assert para(676,deck,size=11,step=15)>=624


def note(y,t):
    c.setFillColor(HexColor('#EFF4F8'))
    c.rect(54,y-67,504,67,fill=1,stroke=0)
    text(66,y-16,'FOR SPECIALISTS',10,True,blue)
    assert para(y-32,t,66,480,9.6,13)>=y-73


def footer():
    line(54,74,558,74,teal)
    text(54,56,'Research question   Jussi Taipale',9,True)
    text(54,42,'Analysis and code   OpenAI Codex',9)
    text(558,56,'Results SHA-256    /    '+digest[:32],8.5,False,ink,'right')
    text(558,42,digest[32:]+'     /    Code '+commit[:8],8.5,False,teal,'right',link)
    c.showPage()


header(1,'Which measurements could expose a new force?',
    'A neutron above a mirror occupies discrete energy levels in Earth’s gravity. Six transition measurements could test a small extra force even if one of the six readings is wrong.')
text(54,613,'a   A proposed scan of neutron transitions',12,True)
text(54,592,'Each arrow links two energy levels. The labels give the predicted frequency in hertz.')
# State indices are categorical here. Exact frequencies appear beside each arrow.
labels = p['designs']['7_choose_6_bad_1']['ix']
for x,j in [(54,0),(312,3)]:
    text(x,560,'Starting at level '+str(j//3+1),12,True,[teal,blue][j//3])
    for row,k in enumerate(labels[j:j+3]):
        col = [teal,blue][j//3]
        y = 531-29*row
        a,b = p['lines'][k]
        text(x+3,y-3,str(a))
        line(x+21,y,x+80,y,col,1.5)
        line(x+74,y+4,x+80,y,col,1.5)
        line(x+74,y-4,x+80,y,col,1.5)
        text(x+96,y-3,str(b))
        text(x+204,y-3,f"{p['baseline_Hz'][k]:.2f} Hz",10,False,col,'right')
text(54,432,'b   How much measurement error could the best panel tolerate?',12,True)
text(54,412,'The largest guaranteed error bound per good line increases sharply at six lines.')
for n,y in zip((5,6,7),(379,349,319)):
    val = p['designs'][f'7_choose_{n}_bad_1']['critical_Hz']*1000
    text(57,y-3,str(n)+' lines')
    line(116,y,116+30*val,y,teal if n==6 else blue,10)
    text(126+30*val,y-3,f'{val:.2f} mHz')
line(116,395,116,300)
line(116,300,476,300)
for val in (0,6,12):
    x = 116+30*val
    line(x,300,x,296)
    text(x,282,str(val),10,False,ink,'centre')
text(296,263,'Per-line error bound in millihertz',10,False,ink,'centre')
text(54,230,'A target for a future measurement',12,True)
assert para(209,'Allow 8 mHz of error per good line and independently bound the difference between starting-state offsets to 2 mHz. Fitting a common offset absorbs their midpoint. The remaining 1 mHz brings the total allowance to 9 mHz. No published result used here demonstrates this full protocol.')>=155
assert para(136,'The five early Rabi measurements accommodate the standard model and all six extra potentials. Their uncertainties of 1.2 to 3.1 Hz are much too large to decide this question.',size=9.8)>=83
footer()

header(2,'First, hide known measurements',
    'A useful experiment separates explanations that agree on earlier measurements. We ranked the choices using experimental settings and their uncertainties before revealing the measured values to the program.')
text(54,606,'a   Different heights can give identical frequencies',12,True)
text(54,585,'Three choices of neutron and gravity scales predict the same frequencies. They differ in height.')
lev = frozen['scale']['scans']['h2']
for j,(name,val) in enumerate(zip(('Half scale','Standard','Double scale'),lev['values'])):
    y = 552-29*j
    text(54,y-3,name)
    dot(146+7.4*val,y,blue)
    text(156+7.4*val,y-3,f'{val:.2f}')
y = 465
h = score['scale']['h2']['observed']
x = 146+7.4*h
text(54,y-3,'Observed')
line(x-7.4*lev['error'],y,x+7.4*lev['error'],y,teal,2)
dot(x,y,teal)
text(x+28,y-3,f"{h:.1f} ± {lev['error']:.2f}",10,False,teal)
line(146,566,146,445)
line(146,445,516,445)
for j in (0,25,50):
    x = 146+7.4*j
    line(x,445,x,441)
    text(x,426,str(j),10,False,ink,'centre')
text(331,405,'Turning height of level 2 in micrometres',10,False,ink,'centre')
text(54,371,'b   What survived twice the quoted uncertainty?',12,True)
for i,(a,b) in enumerate([('Best Rabi triplet','Exact Airy levels and a semiclassical approximation'),
                         ('Second neutron height','Standard scale only, among three widely separated options'),
                         ('Tokyo Skytree clocks','Standard coefficient only, among five redshift candidates')]):
    text(54,341-i*26,a)
    text(207,341-i*26,b)
assert para(254,'The triplet excluded equal spacing. All seven competing triplets reached the same qualitative answer. The first neutron height also selected the standard scale. The clock comparison with the smallest absolute uncertainty could not separate the 1% alternatives.')>=194
note(181,'These are retrospective tests of published estimates. Clock slopes and neutron heights require experimental modelling. Several Ramsey frequency estimates share fitted gravity parameters, so we excluded them from the shape test. The analyst had seen the papers.')
text(54,94,'Sources    Bosina (2025), Nesvizhevsky et al. (2005), Takano et al. (2016), Takamoto et al. (2020).',9.5)
footer()

header(3,'How a calibration error can mimic a force',
    'A global shift of all frequencies can be mistaken for calibration. A shift that differs across transitions in a predictable pattern can survive that check.')
text(54,607,'Why six measurements help',12,True)
assert para(585,'Each competing explanation may dismiss one reading, and the two dismissed readings may differ. Thus six measurements leave at least four that both explanations must account for. Every possible set of four in the proposed panel contains a three-line contrast that separates the standard model from each specified alternative. The best contrast may differ by alternative.')>=504
text(54,487,'What was tested',12,True)
assert para(466,'We added a potential that falls exponentially above the mirror, with a range of 3, 10 or 30 micrometres. At the mirror, either sign of the energy perturbation was allowed at 1% of the characteristic gravitational energy. This scale was chosen to test sensitivity. No fit to a new force was used.')>=388
text(54,372,'Why independent calibration matters',12,True)
assert para(351,'Lean checked an explicit counterexample. If the offsets of the two starting states are unrestricted, the ordinary and perturbed models can produce the same readings even with only 0.355 mHz error per good line and one faulty measurement. Lean checks the rounded inputs and algebra. The Hamiltonian and numerical energy shifts remain assumptions.')>=273
note(259,'At 3 mHz simulated Gaussian noise, an unmodelled 40 mHz offset on one starting state gave 2,048 false detections in 2,048 null draws. None occurred without that bias. Interleave the starting states and independently check their relative calibration.')
text(54,166,'Original request    Jussi Taipale',10,True)
assert para(146,'“OK, can you now use urH-ASA and SC on real QM and gravity data to derive which experiments would expose the missing primitive, if any? Test first by hiding known observations. Lean4 and commit please.”',size=9.5,step=13)>=103
text(54,88,'Source data, code, Lean proofs and numerical results',9.5,False,teal,href=link)
footer()
c.save()
