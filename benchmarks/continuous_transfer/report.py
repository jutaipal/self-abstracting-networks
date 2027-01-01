"""Four-page illustrated report built from the archived per-image experiments."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from reportlab.lib.colors import HexColor as colour
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from benchmarks.recipient_transfer.prepare import blocks
from .intervene import masks

here = Path(__file__).resolve().parent
folder = here/"results"
rev = "204901669c18471f40f8de52a6acf3f22cb7945a"
tree = "https://github.com/jutaipal/self-abstracting-networks/tree/"+rev+"/benchmarks/continuous_transfer"
standalone = len(sys.argv)>1
out = sys.argv[1] if standalone else here/"Cross_layer_interactions.pdf"
c = Canvas(str(out),pagesize=(612,792),invariant=1)
c.setTitle("How the parts of a digit fit together")
c.setAuthor("J. Taipale and Codex / Self-Abstracting Networks")
teal,ochre,blue,ink = "#00746F","#A26119","#516B92","#222222"
ice,rule = "#EEF6FA","#D2DFE4"

def read(name):
    path = folder/name
    return json.loads(gzip.decompress(path.read_bytes()) if name.endswith(".gz") else path.read_bytes())

data = read("trained.json.gz")["partitions"]
first = read("trained_location.json")
offsets = read("offsets.json.gz")
other = read("confirmation.json.gz")["partitions"]
storage = read("storage.json")
search = read("fit.json")["fits"]
names = dict(centre="Centre and surround",horizontal="Top and bottom",checkerboard="Checkerboard")
m = masks()
image = blocks()[0]["test"][0][2].reshape(8,8)
assert data["centre"]["predictions"]["intact"][2]==7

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


def table(y,rows,cols,highlight=-1):
    for i,row in enumerate(rows):
        if i==highlight:
            box(54,y-15,504,23,ice)
        for j,(at,sentence) in enumerate(zip(cols,row)):
            text(at,y,sentence,teal if i==0 else ink,i==0 or i==highlight,10,"left" if j==0 else "right")
        line(54,y+8,558,y+8,rule,.6)
        y += 23



def pixel(x,y,array):
    box(x-25,y-25,50,50,"#F4F7FA")
    for (v,u),val in np.ndenumerate(array):
        if val:
            k = int(244-210*val/16)
            shade = "#"+("%02x"%k)*3
            box(x-24+u*6,y-24+v*6,6.01,6.01,shade)


def arrow(x,y,x2):
    line(x,y,x2,y,blue)
    line(x2-4,y-4,x2,y,blue)
    line(x2-4,y+4,x2,y,blue)


head(1,"VISUAL INTEGRATION","How the parts of a digit fit together",
     "We showed artificial networks a digit in two pieces. Adding their responses most often changed the answer when "
     "the centre was separated from the surround. We tested how much of this difference came from a response bias.")
strip([("357","test digits per network"),("8","new networks"),("2,856","decisions per split")])
sub(242,"a    A seven cut three ways")
for i,(k,name) in enumerate(names.items()):
    x = 138+168*i
    text(x,267,name,ink,True,10,"center")
    pixel(x-34,305,image*m[k])
    pixel(x+34,305,image*~m[k])
    text(x,309,"+",blue,True,12,"center")
    ans = data[k]["predictions"]["additive"][2]
    text(x,354,"Answer   "+str(ans),ochre if ans!=7 else teal,True,12,"center")
para(381,"This network read the whole digit as 7. For each split, we added the ten scores it gave the separate pieces, "
     "subtracted its scores for a blank and took the highest score. Only the first split gave a different answer.")
sub(440,"b    How often did adding the two parts change the answer?")
text(54,462,"Decisions changed across all eight networks",blue)
x0,width = 204,313
line(x0,477,x0,579)
line(x0,579,x0+width,579)
for n in (0,350,700):
    x = x0+width*n/700
    line(x,579,x,583)
    text(x,597,str(n),anchor="center")
for i,(k,name) in enumerate(names.items()):
    y = 494+34*i
    n = first[k]["changed"]["real"]
    text(x0-12,y+3,name,anchor="right")
    box(x0,y-6,width*n/700,12,teal)
    text(x0+width*n/700+7,y+3,str(n),ink,True)
note(628,90,"WHAT THE COMPARISON MEASURES",
     "Every split uses exactly the same whole images. A changed answer can be right or wrong. In the centre split, "
     "509 correct answers became errors and 35 errors became correct. Accuracy fell from 85.61% to 69.01%. "
     "The example above illustrates one selected case from network 81101, digit image 1442.")
c.showPage()

head(2,"SPATIAL CONTROLS","Does the arrangement of the pixels matter?",
     "We kept the number of pixels at each brightness level identical in each part. We then shuffled which positions "
     "belonged to each part, always preserving the original digit when the parts were reunited.")
sub(169,"a    Decisions changed by adding the parts")
para(192,"Each range spans 99 shuffles. The second panel used eight earlier networks with two hidden layers and a "
     "different set of 357 test images. The new networks had three hidden layers.")
rows = [("Split","New networks","Shuffles","Earlier networks","Shuffles")]
for k,name in names.items():
    z = first[k]["changed"]
    t = np.sum([v["changes"] for v in other[k]["details"].values()],axis=0)
    rows.append((name,str(z["real"]),f"{z['low']}–{z['high']}",
                 str(other[k]["totals"]["additive"]["changed"]),f"{t.min()}–{t.max()}"))
table(244,rows,[56,278,365,482,553],1)
para(348,"The centre and horizontal splits changed more decisions than any matched shuffle in both panels. The "
     "checkerboard split changed fewer. Each comparison uses 2,856 decisions, with images repeated across networks.")
sub(416,"b    How much does a fixed bias explain?")
para(439,"For each network and split, we measured the average difference between the whole and the added scores "
     "on training images. We added that same ten-number correction to every test image. No test labels entered the correction.")
rows = [("Split","New, before","After","Earlier, before","After")]
for k,name in names.items():
    vals = [str(offsets[g][k]["summary"][v]["changed"]) for g in ("trained","exchanged")
            for v in ("additive","adjusted")]
    rows.append((name,*vals))
table(508,rows,[56,275,348,479,553],1)
note(626,92,"A LIMIT ON THE INTERPRETATION",
     "A fixed bias explains about half the changes for the centre split in the new networks. After the correction, "
     "the earlier networks differed by just one change between the centre and horizontal splits. A special role "
     "for the centre remains uncertain. The shuffles above apply to the uncorrected scores.")
c.showPage()
head(3,"COMPUTATION","Where does the interaction arise?",
     "A unit combines inputs and sets negative values to zero. This threshold can create an interaction between two "
     "parts. A later unit can also receive an interaction created by units before it.")
sub(169,"a    The same calculation at every hidden layer")
for x,title,caption in [(54,"Drive from the parts","Sum minus blank"),
                        (228,"Earlier interaction","Weighted input"),
                        (402,"Response to the parts","Sum minus blank")]:
    box(x,194,156,51,"#F4F7FA")
    text(x+78,213,title,ink,True,10,"center")
    text(x+78,232,caption,blue,False,10,"center")
for x in (132,306):
    line(x,245,x,263,blue)
line(132,263,306,263,blue)
line(219,263,219,281,blue)
for dx in (-4,4):
    line(219+dx,277,219,281,blue)
box(89,283,260,44,ice)
text(219,301,"Add the drives and apply the threshold",teal,True,10,"center")
text(219,317,"Whole response = max(0, sum)",teal,False,10,"center")
line(480,245,480,354,blue)
line(219,327,219,354,blue)
line(219,354,480,354,blue)
box(302,341,30,26,"#FFFFFF")
text(317,358,"–",ink,True,16,"center")
line(317,365,317,381,blue)
for dx in (-4,4):
    line(317+dx,377,317,381,blue)
box(120,383,394,33,ice)
text(317,404,"Interaction = whole response minus the response predicted from parts",teal,True,10,"center")
para(440,"At the first layer the earlier interaction is zero. Each layer passes its interaction to the next through "
     "the original network connections. The rule reproduced every decision on the three splits in both panels.")
sub(502,"b    Removing changes of equal size at the last hidden layer")
rows = [("Decisions changed","Centre","Horizontal","Checkerboard")]
for k,label in (("matched_local","Remove local effect"),("matched_carry","Remove carried effect")):
    rows.append((label,*[str(data[j]["summary"][k]["changed"]) for j in names]))
table(536,rows,[56,308,422,553],2)
note(627,91,"WHAT THE EDIT CAN TELL US",
     "For each digit we reduced the larger of two edits to the length of the smaller across 32 units. Editing "
     "the carried response changed more decisions in each split. The difference varied between networks. "
     "Both effects depend on how the final threshold is shared between the two contributions.")
c.showPage()

head(4,"TRANSFER","What did the networks let us reuse?",
     "We gave the search three operations and specified which signals it could inspect. Using eight training images "
     "in four earlier networks, it recovered a rule we expected from the mathematics of thresholds.")
sub(170,"A shorter search")
para(194,"The urH-ASA writer tried addition, subtraction and a threshold at zero. It found the first rule after "
     f"{search['first']['tries']} candidate calculations. After a round trip between graph and equation representations, "
     f"reusing this rule took {search['warm']['tries']} attempts at the next layer. Starting afresh took "
     f"{search['cold3']['tries']:,} to find the same calculation. These are search counts for this particular set of inputs and operations.")
sub(292,"Did the rule also reduce storage?")
s = storage["trained"]["scores"]
rows = [("Eight new networks","Bytes with reader","Extra bytes")]
for k,name in [("pooled","Direct numerical encoding"),("joint","Whole responses"),("weights","Weight similarity"),
               ("continuous","Interaction calculated directly"),("retained","Interaction and saved rule")]:
    cost = s[k]["full"]
    rows.append((name,f"{cost:,}",f"{cost-s['pooled']['full']:,}"))
table(325,rows,[56,412,553],1)
para(468,"Every weight and test prediction survived. The saved rule used less space than all 99 shuffled unit "
     "assignments. It still added 1,932 bytes to direct coding. The same calculation was available directly from the weights.")
if standalone:
    note(516,81,"A TEST FOR VISUAL NEUROSCIENCE",
         "Record responses to parts, a blank and the whole. Estimate a fixed bias on separate images. Ask whether "
         "the remaining response predicts choices on new images. Repeat with brightness-matched shuffles. "
         "These results come from artificial networks. No biological mechanism was measured.")
else:
    note(516,81,"CONTROL ON FOUR NETWORKS TRAINED WITH SHUFFLED LABELS",
         "Only 172 of 1,428 intact decisions were correct. Of 99 shuffles, 48 matched or beat the saved rule. "
         "The centre split changed 878 decisions, within the matched range of 834 to 904. "
         "The checkerboard split still changed fewer decisions than its shuffles.")
text(54,621,"Related studies",ink,True,12)
text(54,641,"Paired stimuli    Reynolds, Chelazzi & Desimone (1999)",teal,url="https://pubmed.ncbi.nlm.nih.gov/10024360/")
text(311,641,"Mixed selectivity    Rigotti et al. (2013)",teal,url="https://pubmed.ncbi.nlm.nih.gov/23685452/")
if not standalone:
    text(54,659,'Research question     “and is there the computational graph? or is it all additions?”',ink,False,9)
line(54,670,558,670,rule)
text(54,688,"Code, data and protocol",teal,True,url=tree)
text(54,705,"SAN    /    "+rev[:8]+"    /    GPT-6",blue,False,9)
text(54,721,"Python 3.12    /    CPU",blue,False,9)
text(300,688,"Primary summary    /    SHA-256",ink,True)
digest = hashlib.sha256((folder/"summary.json").read_bytes()).hexdigest()
text(300,705,digest[:32],ink,False,9)
text(300,721,digest[32:],ink,False,9)
c.showPage()
c.save()
