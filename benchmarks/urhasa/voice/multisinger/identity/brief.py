"""Build the three-page report from the frozen evidence. Run as a standalone script."""
from hashlib import sha256
from pathlib import Path
import json
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4

P=Path(__file__).resolve().parent
g=json.loads((P/'grading.json').read_text())
s=g['summary']
t=s['transcriptions']
steps=json.loads((P/'steps.json').read_text())['cases']
digest=sha256((P/'grading.json').read_bytes()).hexdigest()
c=Canvas(str(P/'Connected_voice.pdf'),pagesize=A4,invariant=1)
c.setTitle('What survives when a sung phrase loses detail?')
c.setAuthor('Codex | SAN research')
W,H=A4
L,R=52,W-52
ink,teal,ochre,slate='#222222','#076F67','#995511','#415D88'
def label(x,y,text,b=False,color=ink,right=False,size=11):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    (c.drawRightString if right else c.drawString)(x,H-y,str(text))

def rule(x,y,x1,y1,col=ink,w=.85):
    c.setLineWidth(w)
    c.setStrokeColor(HexColor(col))
    c.line(x,H-y,x1,H-y1)

def para(y,s,x=L,width=R-L):
    for line in simpleSplit(s,'Helvetica',11,width):
        label(x,y,line)
        y+=15
    return y

def start(n,title,deck,kpis):
    label(L,48,'SAN    /    CONNECTED VOICE     +     1 JANUARY 2027',True,teal)
    label(R,48,f'{n}   /   3',True,teal,True)
    rule(L,60,R,60,teal,1.1)
    label(L,94,title,True,size=20)
    para(119,deck)
    for i,(a,b) in enumerate(kpis):
        x=L+i*(R-L)/3
        label(x,192,a,True,teal,size=20)
        label(x,211,b)
    rule(L,229,R,229,teal)

def chart(x,title,rows,limit,labels=62):
    label(x,263,title,True)
    left=x+labels
    right=x+192
    span=right-left
    step=128/len(rows)
    rule(left,285,left,421)
    rule(left,421,right,421)
    for value in (0,limit//2,limit):
        xpos=left+span*value/limit
        rule(xpos,421,xpos,425)
        label(xpos-3*(len(str(value))),440,value)
    for i,(name,n,col) in enumerate(rows):
        y=288+(i+.5)*step
        label(left-8,y+3,name,right=True)
        c.setFillColor(HexColor(col))
        c.rect(left,H-y-4.5,span*n/limit,9,fill=1,stroke=0)
        label(left+span*n/limit+5,y+3,n,True,col)

def item(y,header,content):
    label(L,y,header,True,teal)
    return para(y+20,content)

def end(n,note):
    y=para(718,note)
    if y>780:
        raise ValueError('footer overflow')
    rule(L,785,R,785,teal)
    label(L,806,'Codex    /    urHASA   2377d649',True,teal)
    label(R,806,'grading.json    SHA-256    '+digest[:16],False,ink,True)
    c.showPage()

def arms(key):
    return [(name,t[arm][key],col) for arm,name,col in [
        ('source','Original',slate),('guard','F45',teal),('whole','Whole',ochre),('deep','Severe',ink)]]

start(1,'What survives when a sung phrase loses detail?',
     'I could hear the consonant in many recordings that already sounded thin or muffled. Checking short intervals helped preserve the sound of the voice. Naming the consonant remained a separate problem.',
     [('80','continuous vocal exercises'),('3','held-out voicebanks'),('24','phrases reviewed by ear')])
chart(L,'a   Consonant heard correctly',arms('correct'),24)
chart(313,'b   Also free of audible defects',arms('clean_correct'),24)
item(483,'The same recognition score hid a large difference in quality',
     'I heard the intended recurring consonant in 23 of 24 phrases under each primary condition. With only a whole-recording error limit, 20 sounded degraded. The stricter check retained more detail and I flagged just one. It returned the original in nine cases.')
item(576,'What a listener could and could not tell',
     'I heard distinct hisses, brief releases, nasal sounds and d-like taps. At the most severe reduction the voice dissolved into pitched pulses. Some identical originals got different ratings on repeat, including confusion between b and p.')
end(1,'One model listener, eight possible consonants. Primary order hidden for 72 presentations. The severe control came in a separate follow-up. These are continuous, pitched Japanese exercises. The results do not establish natural singing of new lyrics.')
start(2,'The groups missed every b and n',
     'The hierarchy learned recurring acoustic patterns in two voices at a time. Only after fitting did we use their transcripts to assign names. Prediction on the third voice often failed.',
     [('31 / 80','correct names'),('23 / 80','abstentions'),('35 / 80','labelled baseline correct')])
conf=s['confusion']
chart(L,'a   Correct by consonant, out of 10',[(k,v.get(k,0),teal if v.get(k,0)>0 else ochre) for k,v in conf.items()],10,25)
chart(313,'b   Correct on held-out takes',[(k,v,col) for k,v,col in [
    ('Pooled',sum(f['hits']['pooled'][0] for f in s['folds'].values()),slate),
    ('Learned',sum(f['hits']['induced'][0] for f in s['folds'].values()),teal),
    ('Labelled',sum(f['hits']['labelled'][0] for f in s['folds'].values()),ochre)]],80)
item(483,'Why intact recordings matter',
     'Two binary sequences, 0010 and 0100, have identical endpoints, symbol counts and adjacent pair counts. Only the first contains 001. No learner given only those shared measurements can always tell whether 001 occurs.')
item(576,'An order check can pass while recognition fails',
     'Shuffling acoustic symbols within each take preserved counts. The paired-symbol detector noticed all 80 changes. Yet a hierarchy trained on symbol sequences got only 6 names right, versus 7 after shuffling. Detecting an alteration does not identify it.')
end(2,'ALYS supplied 16 takes, Dorodoro and Hitsuboku Kumi supplied 32 each. Scores include abstentions. Recordings share exercise patterns across voicebanks. New songs and independently verified individual singers remain untested.')
d=steps['ALYS-na.wav']
def values(k):
    return next(z['errors'] for z in d['ladder'] if str(z['k'])==k)
def example(key):
    return [(name,round(100*values(d[tag])[key]),c) for tag,name,c in [('whole','Whole',ochre),('guard','F45',teal)]]
start(3,'When restoring the transition changed m to n',
      'For one ALYS exercise, a whole-recording error of 19.7% passed the chosen limit. The largest local error in rapid changes was 85%. I heard an m. With more detail restored I heard the intended n.',
      [('720','reversible trials'),('53 / 80','kept a reduced version'),('27 / 80','returned the original')])
chart(L,'a   Relative waveform error (%)',example('whole'),100)
chart(313,'b   Worst local change error (%)',example('relation'),100)
item(483,'Where the rollback stopped',
     'Both richer versions of the one distorted tap sounded clear. After this second check, 15 of 24 reviewed phrases retained a reduced version and five passed only as originals. Two b/p judgements and two quality judgements remained inconsistent.')
item(576,'What the test leaves open',
     'The reduced waveforms retained detail from real voices. Restoring a recording cannot show that a model can sing an unseen line. A stronger test would hold out both performer and text, then ask listeners to transcribe the entire phrase.')
end(3,'“do not try to compose the singing from isolated pieces, learn from actual singing. otherwise patterns will be missing”  User direction, 1 January 2027. Credits and data terms in SOURCES.md include Hitsuboku Kumi by Cubialpha, resampled and filtered.')
c.save()
