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
main = (path/"decisions.json.gz").read_bytes()
data = json.loads(gzip.decompress(main))["models"]
scores = json.loads(gzip.decompress((path/"metrics.json.gz").read_bytes()))
null = json.loads((path/"null.json").read_text())

c = Canvas(str(here/"Primitive_transfer.pdf"), pagesize=(612,792), invariant=1)
c.setTitle("Do neural primitives transfer?")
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


def table(y,rows,xs):
    for i,row in enumerate(rows):
        for j,(x,name) in enumerate(zip(xs,row)):
            label(x,y,name,False,teal if i==0 else ink,align="right" if j else "left")
        rule(54,y+8,558,y+8,"#D2DEDF")
        y += 24



def size(method,e="0.005"):
    return mean(r[method][e]["selected"]["bytes"] for r in data.values())


dense = data["75201"]["dense"]["bytes"]
saved = 100*(1-size("transfer")/dense)
changes = sum(len(v["ordinary"]["transfer_0.005"]["changed"]) for v in scores.values())
start(1,"Do neural primitives transfer?",
      "A dictionary learned on four networks compressed eight separately trained classifiers. "
      "The recipient networks used familiar numerical operations to build largely different expressions.")
strip([(f"{saved:.1f}%","Less storage than dense"),
       (str(changes),"Changed class in 2,856"),
       ("8 of 8","Predictive checks passed")])
bars(245,"a   Bytes per network, including the dictionary",
     [("Dense float32",dense,blue),("Single round",size("flat"),ochre),
      ("Four rounds",size("transfer"),teal)],55000,[(0,"0"),(25000,"25,000"),(50000,"50,000")])
para(397,"Each round can call two expressions from the preceding round. Three more rounds after the first "
     "reduced the required bytes by 39.2%. Scalar multiplications fell by only 3.6% relative to dense inference.")
bars(465,"b   Alternative ways to build the four-round dictionary",
     [("Transferred",size("transfer"),teal),("Learned afresh",size("fresh"),blue),
      ("Shuffled donors",size("shuffled"),ochre)],24000,[(0,"0"),(12000,"12,000"),(24000,"24,000")])
para(615,"A vocabulary from shuffled donor weights worked just as well on the ordinary test. "
     "The number of bytes measures how well the weights can be described. It says little about "
     "whether the networks rely on the same visual computation.")
note(668,"How to read the test",
     "All eight networks saw the same 357 test images. Mean accuracy stayed at 86.76%. "
     "The single changed decision was wrong in both models. Class probabilities could still change.",62)
c.showPage()

start(2,"What survives the next round?",
      "The first round stores weighted sums of input pairs. The next combines two earlier expressions. "
      "The process can be undone one round at a time, preserving lower-level definitions.")
strip([("256 to 448","Retained slope values"),("2 to 16","Inputs per expression"),
       ("0.5%","Weight-error limit")])
label(54,249,"a   Four successive rounds with every merge enabled",True)
rows = [("Round","Input count","Program bytes","Relative error")]
for i in range(4):
    level = [v["paths"]["transfer"][i] for v in data.values()]
    rows.append((str(i+1),str(2**(i+1)),f'{mean(q["bytes"] for q in level):,.0f}',
                 f'{100*mean(q["error"] for q in level):.3f}%'))
table(277,rows,[54,230,390,554])
para(408,"These figures show the full trajectory before validation. Each learned coefficient can be used in "
     "many places. A larger expression matches a donor only if the parent operation and all ordered "
     "child calls agree. The output gain is allowed to change.")
label(54,483,"b   Complete expressions recurring in the recipients",True)
table(511,[("Inputs","Recipient blocks","Exact matches","Shuffled matches"),
           ("4","25,856","2","1"),("8","12,928","0","0"),("16","6,464","0","0")],
      [54,251,399,554])
para(620,"A less restrictive search copied each donor expression in turn and fitted the output scale. "
     "Only 15 four-input blocks met a local 0.5% error limit. None of the larger blocks qualified.")
note(666,"Chance control",
     "In 39 permutations of the donors, the mean was 17.08 such matches. The observed count "
     "of 15 gave a one-sided p value of 0.80. The test does not show an excess from training.",64)
c.showPage()

start(3,"Does changing the price help?",
      "Prices influence which children survive. A missing child blocks a later parent. This gives each "
      "trajectory a memory, while the final comparison still counts every byte at its ordinary price.")
label(54,182,"Mean program bytes at two error limits",True)
rows = [("Coefficient price across rounds","0.5% limit","0.25% limit")]
for name,method in [("Always 1","transfer"),("Always 2","high"),("1, 0.5, 2, 1","cycle"),
                    ("1, 2, 0.5, 1","reverse"),("Fixed mathematical grid","grid")]:
    rows.append((name,f'{size(method):,.1f}',f'{size(method,"0.0025"):,.1f}'))
table(210,rows,[54,390,554])
para(371,"At 0.5%, the fixed double price was smallest among the learned donor schedules. At 0.25%, "
     "raising the price before lowering it saved 413 bytes against equal prices but only 8.6 bytes "
     "against always doubling the price. It beat the latter in four of eight comparisons.")
label(54,450,"Where the result stops",True)
para(474,"The fixed grid passed five of eight predictive checks at the 0.5% limit and all eight at 0.25%. "
     "Moving test images left by one pixel exposed a separate limitation. The transferred dictionary "
     "at equal prices changed 11 decisions and only five networks passed the same predictive checks.")
para(534,"Donors and recipients had separate training and validation rows. Writer identities were unavailable. "
     "Passing required no loss of accuracy and at most 0.001 nats of additional mean log loss.")
note(595,"Research question from Jussi Taipale",
     "but did you retain the discovered primitives between cycles? can you now use them hierarchically, so that each cycle builds on the previous one, and test whether they transfer to independently trained networks?",71)
para(688,"Data   Scikit-learn handwritten digits. Related SAN work   Float32 pair writer 29f41653. "
     "Protocol c05a725b. Primary results 2bf9028a. Complete-body and permutation checks 4ca563b7.")
label(54,722,"SHA-256    "+hashlib.sha256(main).hexdigest())
c.showPage()
c.save()
