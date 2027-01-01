"""Render a three-page research brief from locked numeric results."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from reportlab.lib.colors import HexColor as colour
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
import json
from .panels import blocks,read,MASKS

here = Path(__file__).resolve().parent
root = here/"results"
rev = "0a1ee607991c758a70640e4d87de00f01d57dfb3"
url = "https://github.com/jutaipal/self-abstracting-networks/tree/"+rev+"/benchmarks/part_residuals"
standalone = len(sys.argv)>1
c = Canvas(sys.argv[1] if standalone else str(here/"Predicting_the_whole.pdf"),pagesize=(612,792),invariant=1)
c.setTitle("Can two partial responses predict the whole?")
c.setAuthor("J. Taipale and Codex / Self-Abstracting Networks")
teal,ochre,blue,ink = "#00746F","#A26119","#516B92","#222222"
ice,rule = "#EEF6FA","#D2DFE4"
perf = json.loads((root/"performance.json").read_text())
cost = json.loads((root/"costs.json").read_text())
views = read(root/"views.json.gz")
audit = json.loads((root/"audit.json").read_text())
primary = perf["trained"]["centre"]
measured = read(root/"trained.json.gz")["trials"]["centre"]["choices"]
x,y = blocks()[0]["test"]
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
    text(558,759,f"{num}    /    3",blue,True,9,"right")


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




head(1,"VISION","Can two partial responses predict the whole?",
     "Eight artificial networks judged handwritten digits. From the responses to the centre and surround alone, "
     "we predicted much of the interaction between them. Some errors were large enough to change the decision.")
strip([(f"{primary['writer']['skill']:.1%}","squared error removed"),("125 of 2,856","decisions changed"),("70 of 357","images affected")])
sub(241,"a    When does the prediction work?")
for x0,t in [(89,"Centre"),(164,"Surround"),(281,"Fixed bias"),(373,"Learned rule"),(497,"Whole image")]:
    text(x0,268,t,ink,True,10,"center")
for idx,i in enumerate((175,231)):
    z = x[i].reshape(8,8)
    mask = MASKS["centre"]
    cy = 308+67*idx
    pixel(89,cy,z*mask)
    pixel(164,cy,z*~mask)
    arrow(200,cy,229)
    for pos,key in [(281,"offset"),(373,"writer")]:
        ans = measured[key][0][i]
        text(pos,cy+5,str(ans),teal if ans==y[i] else ochre,True,16,"center")
    line(426,cy-26,426,cy+26,rule)
    pixel(481,cy,z)
    text(533,cy+5,str(measured["intact"][0][i]),ink,True,16,"center")
para(426,"For the zero, the rule removed a mistake made by the fixed correction. For the four, both predicted seven. "
     "The whole image is shown for comparison. The predictor saw only the ten scores for each part.")
sub(493,"b    How well did the rule reproduce the original decisions?")
rows = [("Method","Changed","Correct","Accuracy")]
for key,label in [("offset","Add scores and correct the bias"),("linear","Linear regression"),("writer","Learned interaction"),("intact","Original network")]:
    v = primary[key]
    rows.append((label,str(v["changed"]),f"{v['correct']:,}",f"{v['correct']/2856:.2%}"))
table(520,rows,[56,345,441,554],3)
note(648,76,"WHY ACCURACY ALONE CAN MISLEAD",
     "The learned rule lost 51 correct decisions and gained 30. A further 44 wrong answers changed to other wrong "
     "answers. The 83.3% figure measures the fall in squared score error relative to the fixed correction.")
c.showPage()

head(2,"MECHANISM","What carried over to other networks?",
     "The search learned how to combine scores in four earlier networks. We carried the same formulas into two other "
     "groups of eight networks. Each network received its own calibration from separate images.")
sub(170,"a    From a constant correction to an image-specific one")
para(194,"For each digit category, add the scores for the two parts. On training images, subtract this sum from the "
     "score for the whole and average the difference. Adding that constant to the sum removes the mean bias. "
     "Can we predict the remaining variation before showing the whole?")
for j,(a,b) in enumerate([("Centre and surround","Two sets of ten scores"),("Products of scores","Combine each pair"),("Predicted correction","Adjust all ten scores")]):
    x0 = 54+179*j
    box(x0,262,146,58,ice)
    text(x0+73,285,a,teal,True,10,"center")
    text(x0+73,304,b,ink,False,10,"center")
    if j<2:
        arrow(x0+150,291,x0+175)
para(348,"For centre and surround scores a and b, each divided by eight, urH-ASA chose a × (a + b) and a × b × (a + b). "
     "The second builds on the first. The prediction also uses the two individual scores. "
     "Calibration uses whole-image responses on training examples, without digit labels.")
sub(425,"b    Fraction of squared error removed after bias correction")
rows = [("Stimulus split","Linear, A","Rule, A","Linear, B","Rule, B")]
for k,name in (("centre","Centre and surround"),("horizontal","Top and bottom"),("checkerboard","Checkerboard")):
    rows.append((name,*[f"{perf[g][k][t]['skill']:.1%}" for g in ("trained","exchanged") for t in ("linear","writer")]))
table(456,rows,[56,291,377,472,553],1)
para(566,"Group A had three hidden layers and group B had two. Each group saw a different set of 357 test images. "
     "The learned rule reduced centre-split error more than the linear model in all 16 networks. These networks "
     "share training data within groups, so their results are correlated.")
note(644,80,"WHERE TRANSFER FAILED",
     "Using the top-and-bottom rule and calibration unchanged for left and right almost doubled the squared "
     "error in group A relative to the fixed correction alone. The spatial arrangement matters. "
     "A general rule for arbitrary partitions remains unproven.")
c.showPage()
head(3,"STORAGE","When does prediction save space?",
     "To preserve every score exactly, we stored the remaining error as well as the rule. The answer depends on "
     "what the recipient already knows. The measurements below include the software needed to read the archive.")
sub(167,"a    One view of each digit in group A")
a = cost["trained"]
k = a["splits"]["centre"]["costs"]
rows = [("What must be sent","Bytes"),("Direct 32-bit scores plus shape",f"{a['direct']['raw']['total']:,}"),
        ("Direct compression of scores",f"{a['direct']['logistic']['total']:,}"),
        ("Linear rule and corrections, given both parts",f"{k['linear']['total']:,}"),
        ("Two learned terms and corrections, given both parts",f"{k['writer']['total']:,}"),
        ("Two learned terms, corrections and both part responses",f"{k['writer']['with_parts']:,}")]
table(198,rows,[57,553],4)
para(343,"With both parts available the two terms saved 5,222 bytes against direct compression. They needed "
     "812 more bytes than the linear rule. Sending the parts as well more than doubled the cost of direct storage.")
sub(410,"b    Three views per digit, with both part responses available")
para(432,"We shifted each image one column left and right and kept the original. The three views are related. "
     "This tests whether a rule pays for itself over a longer sequence. We did not refit it.")
rows = [("Exact score archive","Group A, bytes","Group B, bytes")]
for k,label in [("direct","Direct compression"),("linear","Linear rule"),("one","One learned term"),("writer","Two learned terms")]:
    rows.append((label,*[f"{(v['direct'] if k=='direct' else v['charges'][k])['total']:,}"
                            for v in (views["trained"],views["exchanged"])]))
table(493,rows,[57,416,553],3)
para(615,"One term saved 302 and 1,149 bytes over linear. A simple product cost just 175 and 126 bytes more. "
         "These archives store responses to specific images. Scoring new parts still requires the network.")
text(54,653,"Related studies",ink,True)
text(139,653,"Reynolds et al. (1999)",teal,url="https://pubmed.ncbi.nlm.nih.gov/10024360/")
text(264,653,"Rigotti et al. (2013)",teal,url="https://pubmed.ncbi.nlm.nih.gov/23685452/")
if not standalone:
    text(54,670,'Study question     “after correcting for the fixed bias, and test whether this beats direct float32 coding”',ink,False,9)
line(54,680,558,680,rule)
text(54,697,"Code and measurements",teal,True,url=url)
text(54,712,"SAN   /   "+rev[:8]+"   /   GPT-6",blue,False,9)
text(54,726,"Python 3.12    /    CPU",blue,False,9)
text(300,697,"Storage results    /    SHA-256",ink,True)
digest = hashlib.sha256((root/"costs.json").read_bytes()).hexdigest()
text(300,712,digest[:32],ink,False,9)
text(300,726,digest[32:],ink,False,9)
c.showPage()
c.save()
