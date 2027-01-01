"""Build the three-page vector brief from the checked records with ReportLab."""
import gzip
import json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here = Path(__file__).parent
from statistics import mean
import hashlib

path = here/"results"
main = (path/"frozen.json.gz").read_bytes()
data = json.loads(gzip.decompress(main))["models"]
keys = [k for k,v in data.items() if not v["permuted"]]
checks = json.loads(gzip.decompress((path/"audit.json.gz").read_bytes()))
scores = json.loads(gzip.decompress((path/"scores.json.gz").read_bytes()))

c = Canvas(str(here/"Float_primitives.pdf"), pagesize=(612,792), invariant=1)
c.setTitle("Learning shared directions in float32 networks")
ink, teal, blue, ochre = "#222222", "#007873", "#526B90", "#A36419"


def label(x, y, text, bold=False, color=ink, align="left", size=None):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size or (12 if bold else 10))
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x,792-y,text)


def rule(x, y, x2, y2, color=ink, width=.8):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x,792-y,x2,792-y2)


def para(y, s, x=54, width=504):
    for l in simpleSplit(s, "Helvetica", 10, width):
        label(x,y,l)
        y += 14
    return y


def start(page, title, deck):
    label(54,49,"SAN    /    NEURAL NETWORKS                                      RESEARCH BRIEF     1 JANUARY 2027",True,teal,size=10)
    rule(54,60,558,60,teal)
    label(54,92,title,True,size=21)
    para(115,deck)
    rule(54,740,558,740)
    label(54,758,"J. Taipale  /  SAN     •     Codex, GPT-6     •     math-graph-rank-splits")
    label(558,758,f"{page}   /   3",align="right")


def strip(values):
    c.setFillColor(HexColor("#F1F5F5"))
    c.rect(54,792-212,504,58,fill=1,stroke=0)
    for i,(v,t) in enumerate(values):
        label(69+i*168,179,v,True,teal,size=16)
        label(69+i*168,199,t)


def bars(y, title, rows, maximum, ticks):
    label(54,y,title,True)
    h = len(rows)*30
    y += 15
    bottom = y+h
    x0, width = 190, 303
    rule(x0,y,x0,bottom)
    rule(x0,bottom,x0+width,bottom)
    for n,t in ticks:
        x = x0 + n*width/maximum
        rule(x,bottom,x,bottom+4)
        label(x,bottom+17,t,align="center")
    for i,(name,value,col) in enumerate(rows):
        cy = y+15+30*i
        w = width*value/maximum
        label(x0-9,cy+3,name,align="right")
        c.setFillColor(HexColor(col))
        c.rect(x0,792-cy-6,w,12,fill=1,stroke=0)
        label(x0+w+8,cy+3,f"{value:,.0f}")


def note(y,heading,body,height=77):
    c.setFillColor(HexColor("#EEF4F7"))
    c.rect(54,792-y-height,504,height,fill=1,stroke=0)
    label(67,y+19,heading,True,blue)
    if para(y+37,body,67,478)>y+height+7:
        raise ValueError("note overflows")


def avg(method,key,e="0.005"):
    return mean(data[k]["schedules"][method]["chosen"][e][key] for k in keys)


def changed(name="high_0.005",split="test"):
    return sum(len(scores[k][split][name]["changes"]) for k in keys)


def table(y,rows,xs):
    for i,row in enumerate(rows):
        for j,(x,name) in enumerate(zip(xs,row)):
            label(x,y,name,False,teal if i==0 else ink,align="right" if j else "left")
        rule(54,y+8,558,y+8,"#D2DEDF")
        y += 24


start(1,"Reusing calculations in float32 networks",
      "Eight trained classifiers shared weighted sums without changing a single ordinary test decision at "
      "a 0.5% weight-error limit. A fixed price reduced arithmetic more than a cycle of price changes.")
raw = {q:mean(data[k]["raw"][q] for k in keys) for q in ("packed","multiplies")}
strip([(f"{100*(1-avg('high','multiplies')/raw['multiplies']):.1f}%","Fewer multiplications"),
       (f"{100*(1-avg('high','packed')/raw['packed']):.1f}%","Less packed storage"),
       (str(changed()),"Changed test decisions")])
def groups(key):
    return [("Original",raw[key],blue),("Equal or cycling",avg("equal",key),ochre),
            ("Double math price",avg("high",key),teal)]
bars(247,"a   Multiplications per image",groups("multiplies"),13500,[(0,"0"),(6000,"6,000"),(12000,"12,000")])
para(399,"The compiler replaces repeated directions across neurons with one shared calculation. "
     "Making coefficients twice as costly as wiring encourages reuse. Every deployed coefficient "
     "still has 32 bits. The original model is frozen.")
bars(468,"b   Packed bytes per network",groups("packed"),48000,[(0,"0"),(20000,"20,000"),(40000,"40,000")])
para(618,"The counts include the directions, their addresses and the scale of each use. The 108-byte optional "
     "decision check is separate. For storage alone a simpler half-precision alternative used 26,561 bytes.")
note(663,"The practical trade-off",
     "The compact C program needed 1.02 ms for 357 images, versus 0.26 ms for optimized dense "
     "inference. Fewer multiplications did not make the classifier faster on this CPU.",66)
c.showPage()

start(2,"What the compiler found",
      "Five neurons in one trained digit classifier reuse the same combination of two pixels. "
      "The compiler learned the ratio from the weights without training on the test images.")
strip([("1,593","Definitions per model"),("4,023","Calls per model"),("0.390%","Mean realized error")])
label(54,248,"a   One shared expression from the first hidden layer",True)
table(279,[("Step","Stored expression"),("Calculate once","Pixel 13  +  0.488381 × pixel 14"),
           ("Use five times","Neurons 57, 16, 61, 77 and 20"),
           ("Multiplications","10 before sharing, 6 after sharing")],[54,555])
para(382,"Each neuron scales the result separately. A pair of coefficients that does not fit a useful group "
     "keeps both of its original numbers. The network’s biases and ReLU boundaries stay fixed.")
label(54,446,"b   What changes with the error limit?",True)
table(474,[("Limit and price","Packed bytes","Fewer multiplies","Tests passed"),
           ("0.5%, equal","41,758","14.3%","8 / 8"),
           ("0.5%, double","41,276","19.1%","8 / 8"),
           ("1%, equal","39,734","21.9%","7 / 8"),
           ("2%, equal","37,861","28.1%","5 / 8")],[54,304,443,555])
para(606,"A run passed when accuracy held and mean log loss rose by at most 0.001 nats. At the primary "
     "1% limit, one run missed that threshold by 0.000079. The smaller 0.5% limit was among the "
     "prespecified alternatives. Its recommendation is exploratory.")
note(665,"Why the cycling result matters",
     "At 0.5% and 1%, both cycles picked the same bytes as equal prices. Changing the starting "
     "phase produced ties or larger programs. No price history passes between independent searches.",66)
c.showPage()

start(3,"When to defer a close decision",
      "A tiny change in a weight can reverse a close call. A compact check bounds the possible score change "
      "and defers the decision when the top two classes are too close.")
n = 357*len(keys)
def accepted(split):
    return sum(checks[k]["high_0.005"][split]["accepted"] for k in keys)
strip([(f"{100*accepted('test')/n:.1f}%","Ordinary cases accepted"),
       (f"{100*accepted('left')/n:.1f}%","Shifted cases accepted"),("0","Accepted mismatches")])
label(54,249,"Ordinary and shifted test images",True)
table(278,[("Image set","Source accuracy","Compact accuracy","Class changes"),
           ("Original","89.81%","89.81%",str(changed())),
           ("Shifted left","42.82%","42.89%",str(changed(split="left")))],[54,280,436,555])
para(363,"These are the unguarded scores for the 0.5% double-price programs. The eight models saw the same "
     "357 test images. Moving each image left one column changed the distribution. The guard referred "
     "all eight disagreements on those images. Resolving referrals requires the original model.")
label(54,440,"What the evidence supports",True)
para(464,"The check covers the top class, including a source model’s mistakes. It cannot ensure identical "
     "probabilities. The same digit images had been evaluated in earlier studies, and writer identities "
     "were unavailable. The results do not establish performance on unfamiliar writers.")
para(522,"Shuffling incoming weights produced almost as much sharing. This result supports approximate "
     "arithmetic reuse. Whether these primitives encode transferable visual features is still open.")
note(575,"Research question from Jussi Taipale",
     "OK, can you see what the other chats have done, and then, if relevant, can you extend the primitive discovery to ordinary float32 networks, allowing a small error e in the representation as long as predictive power is not lost? Does the weight shift help then?",86)
para(685,"Related SAN studies    Local rank-one sharing e95acd52, semantic thresholds fa3b0032 and "
     "optimal wormholes 83b5d157. Frozen protocol 7b21c27d. Primary records 72b7b50e.")
label(54,722,"SHA-256    "+hashlib.sha256(main).hexdigest())
c.showPage()
c.save()
