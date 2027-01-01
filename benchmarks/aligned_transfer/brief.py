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
main = (path/"plans.json.gz").read_bytes()
data = json.loads(gzip.decompress(main))["decisions"]
maps = json.loads((path/"maps.json").read_bytes())
def record(name):
    return json.loads(gzip.decompress((path/(name+".json.gz")).read_bytes()))


scores = record("scores")
controls = record("controls")
null = controls["summary"]
bodies = record("bodies")["aligned"]
c = Canvas(str(here/"Neuron_alignment.pdf"), pagesize=(612,792), invariant=1)
c.setTitle("Can aligned neurons share a shorter program?")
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


def bars(y, title, rows, maximum, ticks, fmt=",.0f"):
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
        label(x0+w+8,cy+3,format(value,fmt))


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




def size(arm,e="0.005"):
    return mean(row[arm+"_"+e]["selected"]["bytes"] for row in data.values())


def corr(metric,j):
    return mean(maps[k][metric][j] for k in data)


def wrong(split):
    return sum(len(row[split]["aligned_0.005"]["changed"]) for row in scores.values())


def passed(split,arm):
    return sum(row[split][arm+"_0.005"]["passed"] for row in scores.values())


ref = size("original")
aligned = size("aligned")
fee = data["75201"]["aligned_0.005"]["map_bytes"]
probe = null["probe_null"]
weight = null["weight_null"]
start(1,"Can aligned neurons share a shorter program?",
      "Neurons that respond to similar images can be matched across independently trained networks. "
      "In this digit study, their shared responses did little to shorten the code for their weights.")
strip([(f'{corr("hold_corr",0):.2f}',"Mean response correlation"),
       (f'+{aligned-ref:.2f} bytes',"Net cost per network"),
       (f'{wrong("ordinary")} / 2,856',"Changed digit predictions")])
bars(250,"a   Storage per network, including the original neuron order",[
    ("Dense float32",52418,ink),("One round",size("flat"),blue),
    ("Four rounds",aligned,teal),("Four, original order",ref,ochre)],
    55000,[(0,"0"),(25000,"25,000"),(50000,"50,000 bytes")])
label(54,444,"b   How much did alignment save?",True)
table(471,[("Step","Bytes per network","Saving"),
           ("Original order",f"{ref:,.2f}","Reference"),
           ("Aligned, prediction only",f"{aligned-fee:,.2f}",f"{ref-aligned+fee:+.2f}"),
           ("Aligned, order recoverable",f"{aligned:,.2f}",f"{ref-aligned:+.2f}")],[54,403,551])
para(574,"The average hides a single exception. Seven networks already reached the shortest fully merged program. "
     "One saved 610 bytes before paying for its map. Storing both hidden permutations cost 100 bytes on each network.")
note(626,"What changed in the predictions?",
     f'All {passed("ordinary","aligned")} recipients kept the same ordinary decisions at a 0.5% weight-error limit. '
     f'Accuracy held at 86.76%. After shifting every image one pixel left, {wrong("left")} decisions differed from '
     f'the dense models and {passed("left","aligned")} of eight networks met the accuracy and log-loss conditions.',83)
c.showPage()

start(2,"Similar responses, different computations",
      "Four donors supplied a frozen vocabulary. We matched each of eight recipients to a fixed donor "
      "using responses to 384 unlabelled images. A further 198 images measured the match.")
n0 = [mean(s["hold_corr"][j] for d in controls["rows"][1:] for s in d["probe_null"].values()) for j in (0,1)]
strip([("1,920 / 1,920","Planted positions recovered"),
       (f'{corr("half_stability",0):.0%}',"Layer 1 split agreement"),
       (f'{corr("half_stability",1):.0%}',"Layer 2 split agreement")])
bars(251,"a   Correlation on images held out of the assignment",[
      ("Layer 1, matched",corr("hold_corr",0),teal),("Shuffled images",n0[0],blue),
      ("Layer 2, matched",corr("hold_corr",1),teal),("Shuffled images",n0[1],blue)],
      .60,[(0,"0"),(.30,"0.30"),(.6,"0.60")],".3f")
label(54,445,"b   How often did a complete donor expression recur?",True)
rows = [("Inputs","Blocks","Exact anywhere","Exact at position","Within 0.5% at position")]
for w in ("4","8","16"):
    layers = [x for r in bodies[w].values() for x in r]
    rows.append([w]+[format(sum(x[k] for x in layers),",d") for k in
                      ("blocks","exact_any","exact_slot","approximate_slot")])
table(472,rows,[54,168,283,410,553])
para(583,"The ordered pattern refers to a whole tree of operations. For the approximate check each candidate could "
     "rescale its output. Even then no same-position expression met the local error limit.")
note(639,"Why matching alone can fall short",
     "Two units can respond alike on these images while drawing on different inputs. The writer shares scalar ratios "
     "across all positions. It has no short instruction for a donor pattern that is only partly right.",76)
c.showPage()

start(3,"Most shuffles reached the same size",
      "Each draw evaluated all eight recipients together. One control scrambled incoming donor weights within each "
      "output. A second broke the pairing between images and recipient responses before rematching.")
strip([(f'{weight["ties"]} / 39',"Donor shuffles tied"),
       (f'{probe["ties"]} / 39',"Image shuffles tied"),("0 / 78","Shuffles with fewer bytes")])
label(54,247,"Mean bytes at the 0.5% error limit",True)
table(274,[("Method","Bytes","One-sided P","Adjusted P"),
      ("Functional alignment",format(aligned,",.2f"),"Reference","Reference"),
      ("Shuffled donor weights",format(weight["mean"],",.2f"),format(weight["p"],".3f"),"1.00"),
      ("Shuffled image pairs",format(probe["mean"],",.2f"),format(probe["p"],".3f"),"1.00")],
      [54,332,446,552])
para(383,"The aligned mean is smaller because a few shuffles cost more. Both comparisons count ties. Eight donor "
     "shuffles and 19 image shuffles tied on size and passed all eight ordinary prediction checks. Cycling the math "
     "price in either direction produced exactly the neutral programs at this error limit.")
note(448,"Limits and a discriminating test",
     "The networks shared a task and the earlier test set. Writer identities are unknown. On fresh data, test whether "
     "coding the differences from a matched donor block can pay for every reference and correction. Compare it "
     "with equally priced shuffled blocks and a local code.",84)
label(54,559,"Research question",True)
para(579,"OK, can you derive the functional neuron alignment from the data itself, then repeat the hierarchical primitive transfer between independently trained networks? Does it now beat shuffled controls after accounting for the MDL of alignment?")
para(632,"Related work   Ainsworth, Hayase & Srinivasa, Git Re-Basin, ICLR 2023, section 3.1 (arXiv 2209.04836). "
     "Earlier SAN study   Persistent primitive discovery across trained networks, f0a9652e.")
rule(54,668,558,668,teal)
label(54,688,"Study and analysis",True)
label(296,688,"Selection record SHA-256",True)
label(54,706,"J. Taipale and Codex, GPT-6")
label(54,721,"Code 14dde61f    Raw results fdd61ff9")
digest = hashlib.sha256(main).hexdigest()
label(296,706,digest[:32])
label(296,721,digest[32:])
c.showPage()
c.save()
