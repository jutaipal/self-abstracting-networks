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
s = json.loads(main)
groups = [s[key] for key in ("original","repeat","exchanged")]
bill = json.loads((path/"bundle.json").read_bytes())["fine"]
sizes = json.loads((path/"language_cost.json").read_bytes())
paired = json.loads(gzip.decompress((path/"matched.json.gz").read_bytes()))
c = Canvas(str(here/"Recipient_transfer.pdf"),pagesize=(612,792),invariant=1)
c.setTitle("Can a network predict its own weights?")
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






def avg(tag,key):
    return mean(row[tag][key] for row in groups)


start(1,"Can a network predict its own weights?",
      "A network's middle matrix provides clues about both neighbouring layers. The decoder uses those clues to "
      "reconstruct each new row from earlier ones, then adds a correction to recover the stored model.")
strip([(f'{sizes["totals"]["fine"]["wins"]} / 24',"Smaller model payloads"),
       (f'{bill["net"]} bytes',"Net saving across 24 models"),
       (f'{100*bill["net"]/bill["local"]:.3f}%',"Collection saving")])
bars(250,"a   Mean bytes saved per network at fine precision",[
     (n,v["fine"]["mean_saving"],col) for v,n,col in zip(groups,
     ("Original fits","Repeat fits","New test split"),(teal,blue,ochre))],
     50,[(0,"0"),(25,"25"),(50,"50 bytes")],".2f")
label(54,415,"b   The full cost when the receiver needs the new rule",True)
table(443,[("Component","Local coding","Recipient prediction"),
      ("24 payloads",f'{bill["local"]-bill["framing"]:,}',f'{bill["bundle"]-bill["extension"]-bill["framing"]:,}'),
      ("Collection framing",str(bill["framing"]),str(bill["framing"])),
      ("Additional decoder","0",str(bill["extension"])),
      ("Total bytes",f'{bill["local"]:,}',f'{bill["bundle"]:,}')],[54,362,551])
para(574,"Both archives reconstruct the same parameters. The receiver already has the local residual library. "
     "The new archive includes the entire compressed Python extension for this form of prediction.")
note(638,"When does it pay?",
     "The receiver saves about 43 bytes per model once it knows the rule. The compact decoder paid for itself at "
     "model 19 in the recorded order. Shipping the larger reference decoder would cost 701 extra bytes overall.",78)
c.showPage()

start(2,"What the decoder learns as it reads",
      "The middle matrix is stored first. Neurons with similar outgoing connections tend to have similar incoming "
      "connections. Reading the matrix in the other direction also helps predict the classifier's output layer.")
strip([("6 bytes","Recipe per model"),("0 bytes","Donor template and maps"),
       ("2 directions","Predict inputs and outputs")])
a = groups[0]
bars(249,"a   Correction bytes saved before the recipe, original fits",[
    (n,x-y,col) for n,x,y,col in zip(("Input layer","Middle layer","Output layer"),
      a["by_layer"]["local"],a["by_layer"]["online"],(teal,blue,ochre))],
    30,[(0,"0"),(15,"15"),(30,"30 bytes")],".2f")
label(54,414,"b   Removing the correspondence eliminates the gain",True)
table(442,[("Primary comparison","Original","Repeat","New split")]+[
     [name]+[f"{fn(v):,.2f}" for v in groups] for name,fn in
        (("Local coding",lambda v:v["primary"]["local"]),
         ("Recipient prediction",lambda v:v["primary"]["online"]),
         ("Permute hidden units",lambda v:v["nulls"]["units"]["raw"]["mean"]),
         ("Shuffle within columns",lambda v:v["nulls"]["weights"]["raw"]["mean"]))],
         [54,355,456,551])
para(573,"Values are bytes per recipient. Each shuffle ran 99 times with identical reconstruction. The real predictor "
     "beat both controls in every draw, even allowing each shuffle to fall back to local coding. Each adjusted "
     "one-sided P was 0.02 for the original comparison.")
pair = [mean(row[tag]["paired"]["saving"] for row in paired.values()) for tag in ("true","permuted")]
note(641,"Does this require meaningful labels?",
     f'At the same training duration and initialization, real labels saved {pair[0]:.2f} bytes per model and shuffled '
     f'labels saved {pair[1]:.2f}. Training itself creates some of the pattern. The savings alone cannot establish '
     'transfer of a particular learned concept.',76)
c.showPage()

start(3,"How well do the predictions survive?",
      "The original precision changed one correct answer to a wrong one on the new split. The finer setting preserved "
      "every tested class decision, even after shifting the images by one pixel. The logits can still differ.")
def passes(tag,split):
    return sum(v[split][tag]["passes"] for v in groups)
def flips(tag,split):
    return sum(v[split][tag]["flips"] for v in groups)
strip([(f'{flips("fine","ordinary")} / 8,568',"Ordinary changes, fine"),
       (f'{flips("fine","left")} / 8,568',"Shifted changes, fine"),
       (f'{passes("fine","ordinary")} / 24',"Ordinary passes, fine")])
label(54,247,"Precision changes storage more than self-prediction does",True)
table(275,[("Mode","Mean bytes","Ordinary passes","Shifted passes")]+[
      (n,f'{avg(k,"online"):,.1f}',f'{passes(k,"ordinary")} / 24',f'{passes(k,"left")} / 24')
      for n,k in (("Coarse","coarse"),("Primary","primary"),("Fine","fine"),("Exact","exact"))],
      [54,283,422,551])
para(410,"A pass requires no accuracy loss and at most 0.001 nats additional mean log loss for one model. "
     "The 24 fits use two groups of 357 test images. The counts are repeated decisions on the same digit dataset. "
     "Exact mode restores every float32 bit but the existing lossless archive is smaller.")
note(480,"Interpretation",
     "The result is a small storage gain under a specified code. The same conditional rule works without a donor "
     "at decoding. Two gains estimated on other networks offered no consistent additional saving. The test does "
     "not establish generalization to a different architecture or task.",83)
label(54,584,"Research question",True)
para(602,"OK, can you derive the transferred computation from what is already encoded in the recipient itself, and test whether it now beats local residual coding and shuffled controls at full MDL without losing predictive power?")
para(646,"Earlier work   SAN residual transfer, 2f86e2de. Integer lifting and Rice coding use the same shared "
     "implementation and accounting as that study.")
rule(54,677,558,677,teal)
label(54,695,"Study and analysis",True)
label(296,695,"Summary SHA-256",True)
label(54,710,"J. Taipale and Codex, GPT-6")
label(54,725,"Code 35c3c27b    Results bab311c6")
digest = hashlib.sha256(main).hexdigest()
label(296,710,digest[:32])
label(296,725,digest[32:])
c.showPage()
c.save()
