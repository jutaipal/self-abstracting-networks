"""Vector report. Give a path to produce the standalone edition with a run card."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor as color
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from san.hasa.edge_program import read_program

home = Path(__file__).parent
old = (home.parent/"results"/"summary.json").read_bytes()
new = (home/"results"/"summary.json").read_bytes()
translation = json.loads(old)["groups"]["trained"]
steps = translation["steps"]
q = json.loads(new)
archive = q["groups"]["trained"]
base = "https://github.com/jutaipal/self-abstracting-networks/"
revision = "5c75f8dc3ed734ec872ec2045ad46e0c2f7c39b4"
folder = base + "tree/" + revision + "/benchmarks/weighted_translation"
extra = len(sys.argv) > 1
c = Canvas(sys.argv[1] if extra else str(home/"Translation_and_storage.pdf"),
           pagesize=(612,792),invariant=1)
c.setTitle("Can an addition graph compress a neural network?")
c.setAuthor("J. Taipale and Codex  /  Self-Abstracting Networks")
ink,teal,slate,ochre = "#222222","#00766F","#52698D","#A56820"
grey,ice = "#D7E1E6","#EEF6FA"


def line(x,y,x1,y1,shade=ink,weight=.8):
    c.setLineWidth(weight)
    c.setStrokeColor(color(shade))
    c.line(x,792-y,x1,792-y1)


def box(x,y,w,h,shade):
    c.setFillColor(color(shade))
    c.rect(x,792-y-h,w,h,fill=1,stroke=0)


def text(x,y,s,shade=ink,bold=False,size=10,side="left",target=None):
    font = "Helvetica-Bold" if bold else "Helvetica"
    c.setFillColor(color(shade))
    c.setFont(font,size)
    w = c.stringWidth(s,font,size)
    x -= w * {"left":0, "mid":.5,"right":1}[side]
    c.drawString(x,792-y,s)
    if target:
        c.linkURL(target,(x,792-y-3,x+w,792-y+size),relative=0,thickness=0)
        line(x,y+2,x+w,y+2,shade,.45)


def para(y,body,x=54,w=504,shade=ink):
    for t in simpleSplit(body,"Helvetica",10,w):
        text(x,y,t,shade)
        y += 14
    return y


def title(i,topic,heading,desc):
    c.bookmarkPage(str(i))
    c.addOutlineEntry(heading,str(i))
    text(54,48,"SAN     /     RESEARCH BRIEF     •     "+topic,teal,True,9)
    text(558,48,"1 JANUARY 2027",teal,True,9,"right")
    line(54,60,558,60,teal)
    text(54,92,heading,ink,True,21)
    para(115,desc,shade=slate)
    line(54,741,558,741,grey)
    text(54,758,"Self-Abstracting Networks    /    J. Taipale and Codex",slate,False,9)
    text(558,758,f"{i}    /    4",slate,True,9,"right")


def sub(y,s):
    text(54,y,s,ink,True,12)


def strip(items):
    box(54,153,504,63,"#F4F7FA")
    for j,(v,s) in enumerate(items):
        if j:
            line(54+168*j,164,54+168*j,205,grey)
        text(68+168*j,180,v,teal,True,17)
        text(68+168*j,200,s)


def specialist(y,h,s,body):
    box(54,y,504,h,ice)
    box(54,y,3,h,teal)
    text(68,y+19,"FOR SPECIALISTS     /     "+s,teal,True,9)
    para(y+38,body,x=68,w=475)


def figure(y,heading,rows,maximum,ticks,fmt=",.0f"):
    sub(y,heading)
    x,w = 200,292
    top = y+13
    bottom = top+26*len(rows)
    line(x,top,x,bottom)
    line(x,bottom,x+w,bottom)
    for v,label in ticks:
        xp = x+w*v/maximum
        line(xp,bottom,xp,bottom+4)
        text(xp,bottom+17,label,side="mid")
    for i,(s,v,shade) in enumerate(rows):
        yp = top+13+26*i
        text(x-9,yp+3,s,side="right")
        length = w*v/maximum
        box(x,yp-6,length,12,shade)
        text(x+length+7,yp+3,format(v,fmt))


def table(y,rows,columns,align,highlight=-1):
    for i,row in enumerate(rows):
        if i == highlight:
            box(54,y-15,504,24,ice)
        for x,word,a in zip(columns,row,align):
            text(x,y,word,teal if i==0 else ink,i in (0,highlight),10,a)
        line(54,y+8,558,y+8,grey,.55)
        y += 24


x = steps[3]
delta = archive["payload"]-archive["pooled"]
title(1,"NEURAL NETWORKS","Can an addition graph compress a network?",
      "Changing the price of storing numbers turned 24 trained networks into addition graphs without "
      "changing a tested decision. A shorter archive came from a codebook that worked equally well on the original weights.")
strip([("24 / 24","models recovered exactly"),
       (f"{x['bytes']/steps[0]['bytes']:.2f} times","storage as a graph"),
       (f"{archive['saving']/archive['snr1']:.2%}","saved with the codebook")])
figure(250,"a    Share of coefficients expressed as graph operations (%)",
       [(s,100*t["graph_share"],col) for s,t,col in zip(
        ["Equal prices","Numbers cost 2 times","Numbers cost 2.5 times","Numbers cost 16 times","Edges cost 16 times"],
        steps,[slate,teal,teal,teal,slate])],100,[(0,"0"),(50,"50"),(100,"100")],".1f")
figure(456,"b    Storage per model, including the reader shared across 24 models (bytes)",
       [("Previous exact archive",archive["snr1"]/24,slate),
        ("Literal weights",translation["costs"]["literal_with_reader"]/24,slate),
        ("Addition graph",translation["costs"]["graph_with_reader"]/24,ochre),
        ("Shared codebook",archive["with_reader"]/24,teal)],
       112000,[(0,"0"),(50000,"50,000"),(100000,"100,000")])
sub(629,"The decisive comparison")
para(651,"We learned a code for recurring numerical patterns from four other networks. Reading these "
     "patterns straight from the weights produced an identical archive. Fitting one code to the full "
     f"collection of 24 networks saved a further {delta} bytes.")
text(54,714,"Explore the executable experiment",teal,True,target=folder)
text(558,714,"Compare the exact archives",teal,True,side="right",target=folder+"/return_code")
c.showPage()

title(2,"TRANSLATION","From one input to two representations",
      "Each step received only the previous program. The search could store a number directly or "
      "reconstruct its effect by routing inputs through shared additions.")
sub(175,"1    Give the search a choice")
para(197,"The language supplies signed inputs, a constant input for the bias, addition, doubling and a "
     "power-of-two scale. The network keeps its original layer sizes and activation functions. The "
     "search chooses groups of inputs, the order in which to combine them and where to reuse sums.")
sub(270,"2    Change the cost of a number")
para(292,"The hierarchical adversarial self-abstractor (H-ASA) used the same specialist at every price. It chose the cheapest order "
     "within groups of up to five inputs and the cheapest partition into numerical and graph segments.")
sample = read_program((home.parent/"results"/"stage3.bin").read_bytes()).layers[0][0]
recipe = [(int(sample.nodes[k-1][0]),int(sample.nodes[k-1][1])) for k in (1,5,37)]
assert recipe == [(0,5),(1,4),(5,2)]
assert (sample.refs==37).sum()==18 and len(np.unique(np.where(sample.refs==37)[1]))==12
box(54,331,504,82,"#F4F7FA")
text(68,351,"Inside the first trained network",teal,True)
text(68,375,"Input 5 + input 4",ink,True,12)
text(242,375,"Add input 2",ink,True,12)
text(396,375,"18 uses in 12 outputs",ink,True,12)
for left,right in ((183,225),(333,377)):
    line(left,371,right,371,teal,1.2)
    line(right-5,367,right,371,teal,1.2)
    line(right-5,375,right,371,teal,1.2)
text(68,398,"Seed 75201, layer 1. Node 37 feeds 18 places in the binary expansions of 12 output sums.")
sub(450,"3    Reverse the prices and check both paths")
para(472,"Every weight and bias returned bit for bit. A separate interpreter directly executed the additions "
     "and compared all ten outputs with the original model. Each network saw 357 ordinary images and "
     "the same images shifted one pixel left.")
table(538,[("Image condition","Source accuracy","Graph accuracy","Changed decisions")]+[
       (name, f"{x[tag]['dense']['accuracy']:.2%}", f"{x[tag]['direct']['accuracy']:.2%}",
        f"{x[tag]['flips']} / {x[tag]['decisions']:,}") for name,tag in [("Ordinary","ordinary"),("Shifted left","left")]],
       [57,280,415,554],["left","right","right","right"])
specialist(621,96,"WHAT REPLAY ESTABLISHES",
           "The addition graph used double precision. Its largest difference from the original float32 "
           "logits was about 0.0000067. With both paths in double precision, the largest difference was below 0.000000000000013. "
           "Repeated fits share examples, so the totals count model decisions. Shifted accuracy was poor on both paths.")
c.showPage()

title(3,"COMPRESSION","What did the codebook learn?",
      "Each nonzero weight can be written as a signed sum of powers of two. "
      "Common leading patterns received short codes. All remaining bits were kept exactly.")
sub(174,"The four networks that supplied the code")
para(196,"We left out one donor network at a time to choose how many leading digits to encode with the "
     "exponent. Two digits gave the smallest total across the four trials. We then froze one codebook "
     "and used it for all 24 recipient networks, with a literal escape for an unfamiliar pattern.")
sub(266,"Storage for the same 24 networks")
fee = q["decoder_bytes"]
table(295,[("Encoding","Model bytes","Reader","Total bytes"),
           ("Previous exact archive",f"{archive['snr1']:,}","Shared",f"{archive['snr1']:,}")]+[
      (s,f"{v:,}",f"{fee:,}",f"{v+fee:,}") for s,v in [
       ("One book per model",archive["local"]),("Four donors via graph",archive["payload"]),
       ("Same donors via weights",archive["payload"]),("One book fitted to recipients",archive["pooled"])]],
       [58,350,440,554],["left","right","right","right"],highlight=5)
para(449,"Model bytes include dimensions, signs, definitions, calls and residuals. The additional reader "
     "is measured once as compressed source on top of the existing Python and NumPy runtime.")
sub(506,"What the controls show")
table(534,[("Test","Verdict","Observation"),("Lossless replay","Passed","All original logit bytes recovered"),
           ("Graph contribution","No gain","Same bytes by direct coding"),
           ("Transfer vs local fit","Smaller","3,423 fewer bytes with one shared book"),
           ("Transfer vs pooled fit","Larger","166 extra bytes with the donor book")],
       [58,207,320],["left","left","left"])
specialist(653,72,"RANDOM-LABEL CONTROL",
           "The learned book beat all 99 within-exponent reassignments. It did so on the random-label "
           "networks too. Numerical regularity can persist even when a network has learned little about digits.")
c.showPage()

title(4,"VERIFICATION","How to check the result",
      "The archived example starts from one saved model. Seven H-ASA runs change only the prices "
      "and check every resulting program against the archived bytes.")
if extra:
    sub(171,"Run the saved network on a CPU")
    para(194,"With NumPy installed, open the repository root on the math-graph-rank-splits branch. "
         "No training, API key or data download is needed once the repository is present.")
    box(54,227,504,39,ice)
    text(68,251,"nohup python3 -m benchmarks.weighted_translation.demo > demo.log 2>&1",teal,True)
    para(289,"Check demo.log for PASS. The first network starts at 52,412 bytes, reaches 107,407 bytes "
         "as a graph and returns to the same 52,412 bytes.")
else:
    sub(171,"What the H-ASA gate tests")
    para(194,"The gate compared one logit with its source, using synthetic probes. On 65,536 examples all "
         "24 graph proposals covered their code cost. With only 256 examples none did, even though "
         "the programs were identical. The number of probes determines how much evidence pays for storage.")
    para(255,"The independent evaluation used the real digit images. Three groups of eight networks shared two "
         "overlapping splits. Four networks trained on permuted labels were analysed separately.")
text(54,344,"Open the runnable example",teal,True,target=folder+"#run-a-saved-network-in-a-few-seconds")
text(558,344,"Open the codebook tests and archives",teal,True,side="right",target=folder+"/return_code")
sub(386,"The next test")
para(408,"The current code forgets which inputs occurred together. Test whether repeated combinations of "
     "two or more paths can reduce storage after paying for each definition and its wiring. Compare with "
     "the same search directly on the weights and repeat on a different architecture.")
sub(486,"Methods and credit")
para(507,"J. Taipale proposed changing the relative prices. Codex implemented the search and controls. "
     "The code uses minimum description length, binary prefix coding and the scikit-learn digits data.")
text(54,551,"Earlier SAN work on learned translations",teal,target=base+"tree/144b905a8f027f2018bbc97078a32ed73a743e00/benchmarks/urhasa")
text(558,551,"Composition and reversibility",teal,side="right",target=base+"tree/d0355d7aedb541fbca074eb36db215348cfcdd48/experiments/sc_hasa_duality")
box(54,570,504,56,"#F4F7FA")
text(66,589,"Original research question",teal,True)
para(607,"so look at the weights. input one type, then push the solution to the other by changing the MDL weights",66,484)
line(54,647,558,647,grey)
text(54,667,"Study record",teal,True)
text(295,667,"SHA-256 of both summaries, in order",teal,True)
for i,s in enumerate(["SAN   /   math-graph-rank-splits","af5957cf    +    5c75f8dc","GPT-6   /   Python 3.12.16","Intel Xeon Platinum 8370C   /   CPU"]):
    text(54,683+i*13,s,ink,False,9)
for i,raw in enumerate((old,new)):
    h = hashlib.sha256(raw).hexdigest()
    for j in range(2):
        text(295,683+13*(2*i+j),h[j*32:(j+1)*32],ink,False,9)
c.showPage()
c.save()
