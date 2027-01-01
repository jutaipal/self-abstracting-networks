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
main = (path/"summary.json").read_bytes()
original,repeat = (json.loads(main)[key] for key in ("0","1000"))
a,b = original["primary"],repeat["primary"]
layers = a["layers"]
scores = original["scores"]["ordinary"]
fresh = repeat["scores"]["ordinary"]
residual_saving = sum(layers["local"])-sum(layers["residual"])
overhead = a["transfer"]-a["local"]+residual_saving
c = Canvas(str(here/"Residual_transfer.pdf"),pagesize=(612,792),invariant=1)
c.setTitle("What does one neural network predict about another?")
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





def saving(row,key):
    return row["nulls"][key]["mean"]-row["transfer"]


start(1,"What can one network predict about another?",
      "After matching neurons, we used four donors to predict part of each recipient's computation. Their corrections "
      "were shorter than those for shuffled donors. Sending the prediction itself cost more than it saved.")
strip([(f'{saving(a,"weights"):.2f} bytes',"Saved vs shuffled weights"),
       (f'{saving(a,"images"):.2f} bytes',"Saved vs shuffled pairing"),
       (f'{a["transfer"]-a["local"]:+,.2f} bytes',"Cost vs local coding")])
bars(252,"a   Standalone bytes per recipient",[
    ("Local corrections",a["local"],teal),
    ("Aligned transfer",a["transfer"],blue),
    ("Shuffled weights",a["nulls"]["weights"]["mean"],ochre),
    ("Shuffled image pairs",a["nulls"]["images"]["mean"],ochre)],
    20500,[(0,"0"),(10000,"10,000"),(20000,"20,000")])
label(54,449,"b   Where the cost enters",True)
table(475,[("Component","Local code","Aligned transfer"),
           ("Dimensions, precision and exact biases","700","700"),
           ("Template, alignment and three gains","0",f"{overhead:,.0f}"),
           ("Hierarchical corrections",f'{sum(layers["local"]):,.3f}',f'{sum(layers["residual"]):,.3f}'),
           ("Mean total",f'{a["local"]:,.3f}',f'{a["transfer"]:,.3f}')],[54,393,550])
para(596,"These means describe eight independent fits of the same digit classifier. Every comparison reconstructs "
     "the same rounded recipient. No donor checkpoint is required to decode any of these programs.")
note(650,"What to use in practice",
     f'The transferred computation saved {residual_saving:.2f} correction bytes. Its neuron order alone cost 100 bytes. '
     'Even a freely shared template would leave this implementation larger than coding the recipient directly.',72)
c.showPage()

start(2,"The corrections carry most of the computation",
      "The donor template predicts the signs of contributions to each neuron. A gain sets the scale in each layer. "
      "The remaining error is recorded first in coarse units, then in successively finer binary digits.")
err = original["partial"]
strip([(f'{100*err["base"]:.1f}%',"Template weight error"),
       (f'{100*err["4"]:.2f}%',"After four refinement bits"),
       (f'{100*err["12"]:.3f}%',"Final weight error")])
bars(251,"a   Correction bytes saved by layer relative to local coding",[
      (name,u-v,col) for name,u,v,col in zip(
          ("Image to layer 1","Layer 1 to layer 2","Layer 2 to output"),
          layers["local"],layers["residual"],(teal,blue,ochre))],
     20,[(0,"0"),(10,"10"),(20,"20 bytes")],".2f")
label(54,417,"b   Which parts of the hierarchy helped?",True)
table(445,[("Residual layout","Original fits","Fresh fits"),
    *[(label_,f"{a[k]:,.3f}",f"{b[k]:,.3f}") for k,label_ in
      (("direct","Refinement bits only"),("tree","Four pair splits in every layer"),
       ("transfer","Choose the shorter layout per layer"))],
    ("Local, same layout choice",f'{a["local"]:,.3f}',f'{b["local"]:,.3f}')],[54,395,551])
para(574,"Four pair splits separate the average of 16 inputs from successively finer differences. With the shorter "
     "layout chosen per layer, this saved about 43 bytes per original model compared with refinement bits alone.")
note(637,"What the comparison establishes",
     f'Using the uncompiled mean donor weights changed only {sum(original["sign_changes"])} of 12,928 signs. '
     'That simpler template reached nearly the same size. The experiment supports weak prediction across aligned '
     'networks. It gives little evidence that a specific high-level circuit was copied.',82)
c.showPage()

start(3,"Accuracy held on the ordinary test images",
      "Eight new recipient fits and four new donors repeated the test on the same data split. All 16 recipients "
      "kept or improved ordinary accuracy, and no model added more than 0.001 nats of mean log loss.")
strip([(f'{scores["primary"]["changes"]+fresh["primary"]["changes"]} / 5,712',"Changed ordinary decisions"),
       (f'{original["scores"]["left"]["primary"]["passes"]+repeat["scores"]["left"]["primary"]["passes"]} / 16',
        "Passed after the left shift"),("0.02","Adjusted P per primary test")])
label(54,246,"The same 357 images were used across fits",True)
table(274,[("Measure","Original fits","Fresh fits"),
    ("Source accuracy",f'{scores["source"]["accuracy"]:.3%}',f'{fresh["source"]["accuracy"]:.3%}'),
    ("Decoded accuracy",f'{scores["primary"]["accuracy"]:.3%}',f'{fresh["primary"]["accuracy"]:.3%}'),
    ("Mean added log loss, nats",*[f'{g["primary"]["nll"]-g["source"]["nll"]:+.6f}' for g in (scores,fresh)]),
    ("Saving vs shuffled weights",*[f'{saving(r,"weights"):.2f} bytes' for r in (a,b)]),
    ("Saving vs shuffled images",*[f'{saving(r,"images"):.2f} bytes' for r in (a,b)])],[54,395,550])
para(428,"Each of the 99 draws kept all eight recipients together. Both original comparisons use a one-sided rank "
     "with a correction for two tests. The new fits are a check on initialization. The study reuses previously seen "
     "test data, and handwriting author identities are unavailable.")
note(482,"When exact replay is required",
     f'An extra stream recovered every original float32 value and every logit, including shifted inputs. It raised '
     f'the original transfer code to {original["exact"]["transfer"]:,.0f} bytes. The existing general archive '
     f'used {original["archive"]:,.0f} bytes for the same exact task.',77)
label(54,578,"Research question",True)
para(606,"OK, can you now transfer approximate computations and encode the residuals hierarchically, and test whether this beats shuffled controls after accounting for the MDL of alignment and residuals, without losing predictive power?")
para(646,"Methods   Ainsworth et al., Git Re-Basin (2023). Calderbank et al., Wavelet transforms that map integers "
     "to integers (1998). Rice coding as in RFC 9639, with separate signs here.")
rule(54,676,558,676,teal)
label(54,695,"Study and analysis",True)
label(296,695,"Results SHA-256",True)
label(54,710,"J. Taipale and Codex, GPT-6")
label(54,725,"Code 69b61de3    Data f08d9228")
digest = hashlib.sha256(main).hexdigest()
label(296,710,digest[:32])
label(296,725,digest[32:])
c.showPage()
c.save()
