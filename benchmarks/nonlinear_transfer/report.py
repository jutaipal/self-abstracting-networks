"""Create a vector research brief from the frozen observations and model."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from reportlab.lib.colors import HexColor as colour
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from san.hasa.switch_reader import decode

here = Path(__file__).resolve().parent
root = here/"results"
data = (root/"summary.json").read_bytes()
r = json.loads(data)
s = r["stimulus"]["trained"]
p = r["prices"]["trained"]
n = s["n"]
audience = len(sys.argv)>1
out = sys.argv[1] if audience else here/"Response_interactions.pdf"
c = Canvas(str(out),pagesize=(612,792),invariant=1)
c.setTitle("What changes when the two halves of a digit meet?")
c.setAuthor("J. Taipale and Codex / Self-Abstracting Networks")
teal,ochre,blue,ink = "#00746F","#A26119","#516B92","#222222"
ice,rule = "#EEF6FA","#D2DFE4"
base = "https://github.com/jutaipal/self-abstracting-networks/"
tree = base+"tree/34fed09ef7156a2c6498711c2f5823c86df8dacb/benchmarks/nonlinear_transfer"


def read(name):
    return json.loads(gzip.decompress((root/(name+".json.gz")).read_bytes()))


details = read("specificity")
sample = details["examples"]["75201"]
known = [k for k in details["rows"] if not k.startswith("782")]
frozen = read("donors")
blind = read("blind")
neighbors = read("neighbor_controls")
matched = {}
for name in ("original","repeat","exchanged"):
    matched.update(read("magnitude_"+name))
assert set(matched)==set(known)
def measured(key):
    return sum(matched[k]["trials"][key]["changed"] for k in known)
def mean_size(key):
    return np.mean([matched[k]["trials"][key]["response_norm"] for k in known])
ratio = mean_size("no_negative")/mean_size("no_positive")
model = decode((root/"original.bin").read_bytes())[0]


def text(x,y,label,shade=ink,bold=False,size=10,anchor="left",url=None):
    font = "Helvetica-Bold" if bold else "Helvetica"
    c.setFillColor(colour(shade))
    c.setFont(font,size)
    width = c.stringWidth(label,font,size)
    x -= width*dict(left=0,center=.5,right=1)[anchor]
    c.drawString(x,792-y,label)
    if url:
        line(x,y+2,x+width,y+2,shade,.4)
        c.linkURL(url,(x,792-y-3,x+width,792-y+size),relative=0,thickness=0)


def para(y,msg,x=54,w=504,shade=ink):
    for row in simpleSplit(msg,"Helvetica",10,w):
        text(x,y,row,shade)
        y += 14
    return y


def line(x,y,x2,y2,shade=ink,width=.8):
    c.setLineWidth(width)
    c.setStrokeColor(colour(shade))
    c.line(x,792-y,x2,792-y2)


def box(x,y,w,h,shade):
    c.setFillColor(colour(shade))
    c.rect(x,792-y-h,w,h,stroke=0,fill=1)


def head(num,topic,title,intro):
    c.bookmarkPage(str(num))
    c.addOutlineEntry(title,str(num))
    text(54,47,"SAN    /    COGNITIVE NEUROSCIENCE     •     "+topic,teal,True,9)
    text(558,47,"1 JANUARY 2027",teal,True,9,"right")
    line(54,59,558,59,teal)
    text(54,92,title,ink,True,20)
    para(115,intro,shade=blue)
    line(54,742,558,742,rule)
    text(54,759,"Self-Abstracting Networks     /     J. Taipale and Codex",blue,False,9)
    text(558,759,f"{num}    /    4",blue,True,9,"right")


def sub(y,label):
    text(54,y,label,ink,True,12)


def strip(items):
    box(54,151,504,60,"#F4F7FA")
    for i,(num,sentence) in enumerate(items):
        x = 54+168*i
        if i:
            line(x,161,x,201,rule)
        text(x+13,177,num,teal,True,17)
        text(x+13,196,sentence)


def note(y,h,title,body):
    box(54,y,504,h,ice)
    box(54,y,3,h,teal)
    text(68,y+19,title,teal,True,10)
    para(y+38,body,68,476)


def stimuli(y,example,values,rows):
    x = np.array(example["x"]).reshape(8,8)
    l = x.copy()
    l[:,4:] = 0
    for i,(name,a) in enumerate(zip(("Blank","Left alone","Right alone","Together"),
                                   (0*x,l,x-l,x))):
        center = 116+126*i
        text(center,y,name,ink,True,10,"center")
        box(center-34,y+10,68,68,"#F4F7FA")
        for (v,u),val in np.ndenumerate(a):
            if val:
                k = int(244-210*val/16)
                shade = "#"+("%02x"%k)*3
                box(center-32+u*8,y+12+v*8,8.02,8.02,shade)
        text(center,y+96,values[i],teal if i==3 else ink,True,12,"center")
        text(center,y+113,rows[i],blue,False,10,"center")


def table(y,rows,cols,highlight=-1):
    for i,row in enumerate(rows):
        if i==highlight:
            box(54,y-15,504,23,ice)
        for j,(at,sentence) in enumerate(zip(cols,row)):
            text(at,y,sentence,teal if i==0 else ink,i==0 or i==highlight,10,"left" if j==0 else "right")
        line(54,y+8,558,y+8,rule,.6)
        y += 23


def bars(y,entries,mx,ticks):
    start,width = 216,284
    bottom = y+28*len(entries)
    line(start,y,start,bottom)
    line(start,bottom,start+width,bottom)
    for v in ticks:
        xp = start+width*v/mx
        line(xp,bottom,xp,bottom+4)
        text(xp,bottom+16,str(v),anchor="center")
    for i,(name,val,shade) in enumerate(entries):
        mid = y+14+28*i
        text(start-10,mid+3,name,anchor="right")
        length = width*val/mx
        box(start,mid-6,length,12,shade)
        text(start+length+7,mid+3,str(val))


def total(t,field):
    return sum(t[k][field]["correct"] for k in known)


def changed(field):
    return sum(details["rows"][k][field]["changed"] for k in known)


ex = sample["change"]
order = [0,2,1,3]
head(1,"VISUAL INTEGRATION","What changes when two halves of a digit meet?",
     "We showed 24 artificial networks the two halves of a digit separately and together. "
     "When we made the first layer add the responses to the two halves, accuracy fell from 88.48% to 85.77%.")
strip([(f"{n:,}","digit decisions"),(str(s["additive"]["changed"]),"changed after the edit"),
       (f"{(s['reference']['correct']-s['additive']['correct'])/n*100:.2f} points","accuracy lost")])
sub(246,"a    One unit responds less to the whole seven than to its right half")
stimuli(273,ex,[f"{ex['after'][i]:.3f}" for i in order],["baseline","silent","strong response","weaker response"])
para(411,"The numbers show activity in unit 51. Adding its separate responses and subtracting baseline "
     f"predicts {ex['add']:.3f}. The actual response was {ex['after'][-1]:.3f}. When we imposed the additive prediction "
     "on all 96 first-layer units, the network changed its answer from 7 to 4.")
sub(488,"b    How many decisions changed across all 24 networks?")
bars(501,[("Remove all interactions",s["additive"]["changed"],blue),
          ("Remove reductions only",changed("no_negative"),ochre),
          ("Remove increases only",changed("no_positive"),teal)],550,(0,250,500))
note(632,88,"WHAT HAPPENS WHEN WE MATCH THE SIZE OF THE CHANGE?",
     f"Removing below-additive responses changed activity {ratio:.0f} times as much on average as removing "
     "above-additive responses. When we matched the size of the two changes for each digit, "
     f"{measured('equal_negative')} decisions changed for reductions and {measured('equal_positive')} for increases. "
     "The large gap in the chart disappeared.")
c.showPage()

ex = sample["xor"]
u = np.asarray(ex["x"],float).reshape(8,8)/model.divisor
l = u.copy()
l[:,4:] = 0
z = np.stack([u*0,u-l,l,u]).reshape(4,64)@model.weights[0]+model.biases[0]
h = np.maximum(z,0)
j = ex["unit"]-1
drive = h@model.weights[1][:,j]+model.biases[1][j]
np.testing.assert_allclose(np.maximum(drive,0),ex["after"],atol=1e-10)
contribution = (h[3]+h[0]-h[1]-h[2])*model.weights[1][:,j]
nodes = np.argsort(contribution)[:3]
expected = drive[2]+drive[1]-drive[0]
assert abs(expected+sum(contribution)-drive[3])<1.e-10
head(2,"CIRCUIT","Either half of a zero switches this unit on",
     "This second-layer unit responded to either side of a handwritten zero. Showing the whole digit "
     "silenced it. The four responses form an exclusive-or pattern, known as XOR.")
sub(170,"a    Activity of unit 2 in the second hidden layer")
stimuli(199,ex,[f"{ex['after'][i]:.3f}" for i in order],["off","on","on","off"])
sub(353,"b    How the first layer changes the drive to that unit")
text(54,375,"Expected drive from the two halves, corrected for the blank",blue)
text(553,375,f"{expected:+.3f}",blue,True,12,"right")
vals = [float(contribution[i]) for i in nodes]+[float(sum(contribution)-contribution[nodes].sum())]
for t,val in enumerate(vals):
    x = 54+128*t
    box(x,394,120,52,"#F4F7FA")
    text(x+60,412,"Unit "+str(nodes[t]+1) if t<3 else "Other 93 units",anchor="center")
    text(x+60,435,f"{val:+.3f}",ochre,True,12,"center")
    line(x+60,446,x+60,460,blue)
line(114,460,498,460,blue)
line(306,460,306,474,blue)
line(302,470,306,474,blue)
line(310,470,306,474,blue)
box(117,480,378,33,ice)
text(306,501,f"Drive {drive[3]:+.3f}      •      Output = max(0, {drive[3]:+.3f}) = 0",teal,True,11,"center")
para(543,"Each box shows the response change multiplied by the weight of the connection to unit 2. "
     "Together these changes reverse the sign of the input. The unit reports zero whenever its input "
     "is negative. Values are rounded for display.")
note(615,103,"WHY THE SECOND LAYER MATTERS",
     "A single threshold on the sum of two inputs cannot switch on for both parts separately while "
     "staying off for the blank and the whole. Its inputs for blank and whole must sum to the same "
     "value as its inputs for the two parts. The first layer breaks that constraint for the second. "
     "Both examples use model 75201. The stimulus indices are 1459 and 1445 in the digits data.")
c.showPage()

head(3,"INTERVENTION","Which responses influence the decision?",
     "We replaced selected responses while keeping every later connection fixed. What matters for a decision can depend on how much activity we change. We tested that possibility in two ways.")
sub(172,"The first-layer intervention")
para(195,"For each unit, the interaction is the response to the whole minus the two separate responses "
     "plus the blank response. We removed either all interactions, only positive ones or only negative "
     "ones. Clipping at zero checks whether impossible negative responses explain the result.")
table(265,[("First-layer response","Correct decisions","Accuracy","Answers changed")]+[
      (name,f"{a['correct']:,}",f"{a['correct']/n:.2%}",f"{a['changed']:,}") for name,a in [
       ("Original network",s["reference"]),("Sum of parts",s["additive"]),("Sum clipped at zero",s["clipped"]),
       ("Remove reductions",dict(correct=total(details["rows"],"no_negative"),changed=changed("no_negative"))),
       ("Remove increases",dict(correct=total(details["rows"],"no_positive"),changed=changed("no_positive")))]],
       [58,323,424,553],4)
sub(421,"The second-layer intervention")
para(444,"We found 329 XOR responses and 196 responses with the reverse pattern among 548,352 "
     "unit presentations. Replacing just these responses with the clipped sum of their separate "
     "responses changed no decisions. This result applies to the specific intervention and images tested.")
sub(517,"Does another image carry the same information?")
para(540,f"Borrowing the interaction from the closest training image gave {total(blind,'one_neighbor')/n:.2%} "
     f"accuracy. Simply using the network's answer for that neighbour did better at {total(neighbors,'neighbor_response')/n:.2%}. "
     "Both procedures need a set of reference images and can change the original predictions. Neither used test labels for retrieval.")
note(631,88,"WHAT WAS TESTED",
     "Each network judged 357 digits. Several networks saw the same test images. For the size control on page 1, we scaled "
     "the larger change down to the length of the smaller one across 96 units. These interventions establish effects in "
     "artificial networks. Their relevance to human vision remains open.")
c.showPage()

head(4,"REUSE","Which computations carried over?",
     "We gave urH-ASA one basic logic operation and measured how pairs of pixels switched units on and off. It learned to "
     "reverse an on or off signal and kept that rule through a round trip between equations and a graph.")
sub(170,"What the rule saved during search")
para(193,"Among four networks used for discovery, the first layer showed 14 of 16 possible response patterns. The second showed "
     "all 16. With the rule, one pass expressed all 16 within five operations. A fresh search found 15, then reached 16 "
     "with another pass or a sixth operation.")
sub(267,"What it cost to store all 24 networks exactly")
table(296,[("Description","Bytes including reader","Extra bytes")]+[
      (name,f"{p[key]['full']:,}",f"{p[key]['full']-p['pooled']['full']:+,}" if key!="pooled" else "0")
      for name,key in [("Direct numerical code","pooled"),("Similarity of weights","linear"),
                       ("Retained switching rules","retained"),("XOR rule","xor")]],
      [58,417,553],1)
para(426,"Every original prediction survived. The retained rules beat 99 shuffled assignments but cost "
     "1,771 bytes more than direct coding. The separate interventions on pages 1–3 deliberately "
     "change activity. They are never applied when decoding a network.")
if audience:
    note(487,86,"A TEST FOR VISUAL NEUROSCIENCE",
         "Measure responses to a blank, two parts and their combination. Test whether the interaction predicts choices on new "
         "images after accounting for each part. Match the size of any intervention. Even a simple threshold can make the "
         "response to a whole smaller than the sum of responses to its parts.")
else:
    note(487,86,"SEARCH CONTROL",
         "With a retained definition the second search tried 121 candidate applications. A fresh "
         "two-pass search tried 205. Allowing six operations let a fresh pass cover all patterns in "
         "95 attempts. The retained operation helped under one limit, with no general speed advantage.")
text(54,594,"Related studies",ink,True,12)
text(54,612,"Paired visual stimuli     Reynolds, Chelazzi & Desimone, J. Neurosci. (1999)",teal,url="https://pubmed.ncbi.nlm.nih.gov/10024360/")
text(54,629,"Mixed selectivity     Rigotti et al., Nature (2013)",teal,url="https://pubmed.ncbi.nlm.nih.gov/23685452/")
if not audience:
    text(54,649,'Research question     “and is there the computational graph? or is it all additions?”',ink,False,9)
line(54,662,558,662,rule)
text(54,683,"Code, archives and tests",teal,True,url=tree)
text(54,702,"SAN    /    34fed09e    /    GPT-6",blue,False,9)
text(54,717,"Python 3.12    /    Xeon Platinum 8370C",blue,False,9)
text(297,683,"Primary summary    /    SHA-256",ink,True)
digest = hashlib.sha256(data).hexdigest()
text(297,702,digest[:32],ink,False,9)
text(297,717,digest[32:],ink,False,9)
c.showPage()
c.save()
