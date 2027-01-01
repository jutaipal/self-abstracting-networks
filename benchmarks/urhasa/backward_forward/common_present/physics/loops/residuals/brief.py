"""Render the three-page brief with ReportLab 4.4.10. Run after replay.sh."""
from pathlib import Path
import csv
import hashlib
import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here = Path(__file__).resolve().parent
out = here/'out'
audit = json.loads((out/'audit.json').read_text())
gap = json.loads((out/'gaps.json').read_text())
m, n = (audit['masks'][i] for i in ('HgI','HgII'))
g = gap['splittings']['HgII']
r1,r2 = gap['example']['routes']
err = g['mean_errors']
digest = hashlib.sha256(b''.join(f.read_bytes() for f in sorted(out.glob('*.json')))).hexdigest()
commit = '3174e6ce782d284a12973d6adba5ab32458f84cc'
link = 'https://github.com/jutaipal/self-abstracting-networks/tree/'+commit+'/benchmarks/urhasa/backward_forward/common_present/physics/loops/residuals'
c = Canvas(str(here/'Hidden_mercury_levels.pdf'),pagesize=(612,792),invariant=1)
c.setTitle('When can a missing distinction be recovered?')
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
    text(54,745,'SELF-ABSTRACTING NETWORKS    /    ATOMIC PHYSICS',10,True,teal)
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


header(1,'When can a missing distinction be recovered?',
       'Two atomic states can look like one if we drop a label. In mercury, different routes through the measurements can reveal the gap between them, but often leave its cause ambiguous.')
c.setFillColor(HexColor('#F2F5F5'))
c.rect(54,565,504,63,fill=1,stroke=0)
for x,(number,desc) in zip((66,227,390),[(str(sum(v['pairs'] for v in (m,n))),'hidden pairs tested'),
        (str(n['exact_unique']),'identifiable in ideal data'),(f"{err['gap']:.3f}",'mean gap error in inverse cm')]):
    text(x,599,number,17,True,teal)
    text(x,581,desc)
text(54,533,'a   Two routes through the same apparent state',12,True)
text(54,512,'Each dot is an assigned level. Each line is one measurement. Signs indicate traversal direction.')
# Two paths in the selected case, closed by the merger of their endpoints.
line(257,458,148,458,teal,1.6)
c.setStrokeColor(HexColor(teal))
c.setLineWidth(1.6)
c.bezier(148,458,149,391,256,391,257,458)
for start,end in [((257,458),(375,492)),((375,492),(493,458)),
                  ((493,458),(375,417)),((375,417),(257,458))]:
    line(*start,*end,blue,1.6)
for x,y,col in [(148,458,teal),(375,492,blue),(493,458,blue),(375,417,blue),(257,458,ochre)]:
    dot(x,y,col,5)
text(202,467,'+509.8559',10,False,teal,'centre')
text(202,393,'-521.6382',10,False,teal,'centre')
text(302,489,'+510.0946',10,False,blue,'centre')
text(454,489,'-528.0146',10,False,blue,'centre')
text(295,417,'-514.6289',10,False,blue,'centre')
text(460,417,'+520.5868',10,False,blue,'centre')
line(259,447,259,406,ochre,.7)
text(259,393,'Shared state',10,False,ochre,'centre')
text(54,365,'b   Two estimates of the hidden separation',12,True)
for x,t,col,r in [(54,'Two lines',teal,r1),(310,'Four lines',blue,r2)]:
    text(x,342,t,10,False,col)
    text(x,322,f"{r['gap']:.3f} inverse centimetres",12,True,col)
assert para(295,'Case selected after scoring. The labels above show observed wavelengths in air, in nanometres. Convert each to a vacuum wavenumber before taking the signed sum. A single level would give zero along both routes. Their estimates differ by 0.058 inverse centimetres, about 2.1 combined nominal standard errors.')>225
text(54,217,'What the two routes establish',12,True)
assert para(197,'One bad measurement cannot account for both failures within the assumed error bounds. If only one state is responsible, it must be the state shared by both routes. Shared calibration errors or several bad assignments are still possible.')>=145
text(54,119,'Source    NIST Atomic Spectra Database, Hg I and Hg II, 400–700 nm. Observed air wavelengths.',9.5,False,teal,href='https://doi.org/10.18434/T4W30F')
text(54,101,'Research question    Can disagreement between paths identify what a description left out?',9.5)
footer()

header(2,'Why the first test made no calls',
       'Even the unaltered ionised-mercury data fail the nominal uncertainty check. That prevents a confident diagnosis on the main test, including examples that are identifiable in principle.')
text(54,610,'a   What a perfect measurement could distinguish',12,True)
for y,lbl,val,col in [(570,'No signal',m['exact_invisible']+n['exact_invisible'],blue),
                     (532,'Also fits one bad line',m['exact_line_possible']+n['exact_line_possible'],ochre),
                     (494,'One possible state',n['exact_unique'],teal)]:
    text(192,y-3,lbl,10,False,ink,'right')
    line(205,y,205+val*5.2,y,col,11)
    text(215+val*5.2,y-3,str(val))
line(205,588,205,472)
line(205,472,517,472)
for i in (0,30,60):
    line(205+i*5.2,472,205+i*5.2,467)
    text(205+i*5.2,453,str(i),10,False,ink,'centre')
text(361,434,'Number of masked pairs',10,False,ink,'centre')
text(54,395,'b   What the observed catalogue revealed',12,True)
for j,row in enumerate([('Rule','Correct','Wrong','Abstained'),('Quoted uncertainties','0','0','70'),
      ('Triple uncertainties','7','0','63'),('Graph alone','7','0','63'),('Forced best split','32','38','0')]):
    for x,t in zip([54,345,438,556],row):
        text(x,367-22*j,t,10,j==0,ink,'left' if x==54 else 'right')
line(54,360,558,360,blue)
assert para(251,'We merged one pair of levels with different total angular momentum at a time, leaving all line readings intact. The graph shortcut used only repeated connections and self-loops. It shared six answers with the relaxed test. Each method found one pair missed by the other.')>=192
note(180,'For Hg II the original joint statistic was 67.59 against a nominal 99% threshold of 24.72 for 11 cycle constraints. Tripling every uncertainty was a prespecified sensitivity check. Independent Gaussian simulations yielded one false location in 8,192 panels at the nominal scale.')
text(54,92,'The 70 interventions reuse the same 151 readings. They are statistically dependent.',9.5)
footer()

header(3,'Predicting the size of a hidden gap',
       'Once the location is supplied, a neighbouring pair of lines can predict a separation elsewhere. The same rule follows directly from the Ritz combination principle.')
assert para(609,'We hid both readings to one neighbouring level and estimated the energy separation from other neighbours. Each of the six eligible pairs contributed equally to the final score. Five pairs allowed only two reciprocal checks each, so the 15 predictions contain much less than 15 independent tests.')>549
with (out/'gaps.csv').open() as f:
    rows = list(csv.DictReader(f))
summary = []
for ident in sorted({r['case'] for r in rows}):
    def mean(field):
        v = [float(r[field]) for r in rows if r['case']==ident]
        return sum(v)/len(v)
    summary.append((mean('gap'),mean('abs_error')))
text(54,531,'a   Mean measured gap',12,True)
text(276,531,'b   Mean absolute error',12,True)
for j,(val,d) in enumerate(sorted(summary)):
    y = 499-24*j
    text(54,y-3,'Pair '+str(j+1))
    text(184,y-3,f'{val:,.2f}',10,False,ink,'right')
    line(276,y,276+1750*d,y,teal)
    dot(276+1750*d,y,teal)
    text(288+1750*d,y-3,f'{d:.3f}')
line(276,508,276,359)
line(276,359,486,359)
for x,s in [(276,'0'),(381,'0.06'),(486,'0.12')]:
    line(x,359,x,355)
    text(x,341,s,10,False,ink,'centre')
for x in [54,304]:
    text(x,321,'Inverse centimetres')
text(54,289,'Can the same result be obtained by guessing another gap?',12,True)
assert para(269,f"Using other pairs without shared levels gave a mean absolute error of {err['other']:.1f} inverse centimetres. Treating the levels as identical gave {err['zero']:.1f}. None of 999 shuffled assignments matched the observed {err['gap']:.3f}. All 21 lines came from one source, NIST reference L11760.")>=218
note(205,'A change that shifts all incident lines consistently can be absorbed into new level energies. Closed routes cannot detect it. An independent absolute constraint or another observable would be needed to distinguish the changed physics from the original fit.')
text(54,117,'Provenance    Jussi Taipale, “OK, go on”. Follow-up to the compositional theory of everything.',9.5)
text(54,96,'Sources    NIST ASD 5.12, doi.org/10.18434/T4W30F     /     Methods, proof and raw calculations',9.5,False,teal,href=link)
footer()
c.save()
