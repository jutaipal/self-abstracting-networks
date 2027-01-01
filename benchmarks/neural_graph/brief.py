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
main = gzip.decompress((path/"results.json.gz").read_bytes())
data = json.loads(main)
extra = json.loads(gzip.decompress((path/"calls.json.gz").read_bytes()))
null = json.loads((path/"shuffle.json").read_text())["summary"]
trained = [v for k,v in data.items() if k.startswith("int")]
floats = [v for k,v in data.items() if k.startswith("float")]

c = Canvas(str(here/"Neural_graphs.pdf"), pagesize=(612,792), invariant=1)
c.setTitle("Sharing arithmetic in trained neural networks")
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


def avg(method, metric):
    return mean(r["sums"][method][metric] for r in trained)


raw = avg("unshared","adds")
nested = avg("neutral","adds")
archive = mean(v["size"] for v in floats)
start(1,"Sharing arithmetic in trained neural networks",
      "Can a graph writer extract useful computations from a trained classifier and keep every prediction? "
      "On four ternary networks, reusing sums halved the addition count. Equal prices gave the best result.")
strip([(f"{100*(1-nested/raw):.1f}%","Fewer signed additions"),
       (f"{100*(1-archive/52426):.1f}%","Less float32 storage"),
       ("0","Changed predictions")])
bars(247,"a   Signed additions per image in a ternary network",
     [(name,avg(k,"adds"),color) for name,k,color in
      [("Unshared","unshared",blue),("Flat pairs","flat",ochre),("Nested sums","neutral",teal)]],
     10000,[(0,"0"),(5000,"5,000"),(10000,"10,000")])
para(401,"The graph stores each shared sum once. Letting later sums call earlier ones saved another 18% "
     "over flat pairs. On the same C kernel, a batch of 357 images took 1.46 ms without sharing and "
     "0.91 ms with nested sharing. These timings exclude compilation.")
bars(469,"b   Bytes needed to restore a separate float32 network",
     [("Dense weights",52426,blue),("Bit shuffle and zlib",mean(v["archive"]["bytes"]["bitshuffle_zlib"] for v in floats),ochre),
      ("Prefix dictionary",archive,teal)],55000,[(0,"0"),(25000,"25,000"),(50000,"50,000")])
para(620,"The dictionary saves repeated leading bits of coefficients. It saved 1.31% against the strongest "
     "generic layout tested. Every remaining bit was restored before running the original arithmetic.")
note(664,"What the comparison means",
     "Float32 and ternary classifiers were trained separately. All savings refer to each model’s own "
     "baseline. Converting a float32 model into a ternary one could change its predictions.",65)
c.showPage()

start(2,"A primitive can call an earlier primitive",
      "The writer looks across neurons for pairs of inputs they add or subtract together. "
      "A new reference can participate in the next search, building a hierarchy within one layer.")
strip([("384","Mean stored definitions"),("5 to 6","Levels of nesting"),("15","Direct uses of sum 86")])
label(54,246,"a   First hidden layer of model 74101",True)
for y,head,right in [(278,"Primitive 71","Pixel 7  +  pixel 59"),
                     (308,"Primitive 86","Pixel 3  +  primitive 71"),
                     (338,"Fifteen neurons","Use primitive 86 with a positive or negative sign")]:
    label(64,y,head,False,teal)
    label(206,y,right)
    rule(54,y+10,558,y+10,"#D2DEDF")
para(371,"Expanding each definition must recover the original coefficient matrix exactly. "
     "Biases and ReLU boundaries stay in place. The writer checks that the integer sums fit in 64 bits.")
label(54,427,"b   Repricing the definitions of the same network",True)
seq = trained[0]["sums"]["shift"]["trace"]["layers"]
values = [sum(l["steps"][i]["definitions"] for l in seq) for i in range(1,6)]
for x,v,t in zip([95,200,305,410,515],values,["1","1/8","8","1/8","1"]):
    label(x,459,"Price "+t,align="center")
    label(x,487,str(v),True,teal,align="center")
    label(x,504,"definitions",align="center")
    if x<515:
        rule(x+35,483,x+68,483,blue)
        rule(x+62,479,x+68,483,blue)
        rule(x+62,487,x+68,483,blue)
para(540,"Raising the price unwound 278 definitions. Lowering it restored the original plan. "
     "All four networks selected the same bytes as the equal-price writer. The five-pass search cost "
     "353 ms on average against 211 ms for five equal-price passes.")
label(54,612,"Changing the order of discovery",True)
up = mean(v["up_first"]["bytes"] for k,v in extra.items() if k.startswith("int"))
down = mean(v["down_first"]["bytes"] for k,v in extra.items() if k.startswith("int"))
para(634,f"Pricing primitive calls separately from raw input references changed which pairs won. On the same "
     f"trained networks, the two schedules used {up:,.0f} and {down:,.0f} bytes on average, above the equal-price "
     f"mean of {avg('neutral','bytes'):,.0f}. Both lost on every seed.")
para(697,"For repeated inference, compile once at equal prices. Keep the packed ternary archive for storage "
     "if the execution plan can be regenerated.")
c.showPage()

start(3,"How much reuse survives shuffling?",
      "Shuffling keeps each neuron’s counts of positive, negative and zero inputs. "
      "Most savings remain. Trained weights still needed fewer additions than every paired shuffle.")
n = null["trained"]
strip([(f"{n['observed']:,.0f}","Trained weights"),(f"{n['permuted']:,.0f}","Shuffled weights"),
       (f"{100*(1-n['observed']/n['permuted']):.1f}%","Fewer than shuffled")])
label(54,247,"Evidence and limits",True)
para(270,"The mean across four seeds fell below all 39 paired randomizations (exploratory one-sided "
     "p = 0.025). A model trained with permuted labels showed no such advantage (p = 0.85). "
     "Shuffling also disrupts which pixels are used frequently. A shared sum may reflect blank "
     "background pixels or other input statistics. Its reuse does not establish a visual concept.")
label(54,352,"Prediction checks on handwritten digits",True)
for i,row in enumerate([("Classifier","Accuracy","Log loss","Shift accuracy"),
                         ("Linear baseline","89.92%","0.389","47.62%"),
                         ("Float32","89.78%","0.381","53.15%"),
                         ("Ternary","89.50%","0.392","53.57%")]):
    y = 378+22*i
    for j,(x,s) in enumerate(zip([54,292,401,555],row)):
        label(x,y,s,False,teal if i==0 else ink,align="right" if j else "left")
    rule(54,y+7,558,y+7,"#D2DEDF")
para(474,"The split retained 1,169 training, 267 validation and 357 test images after a near-duplicate filter. "
     "Each test image was also shifted right one column. All ten archives, including two label controls, "
     "replayed every logit exactly. Accuracy still fell sharply on shifted images. Writer identities were "
     "unavailable, so performance on new writers remains unknown.")
note(542,"Research question from Jussi Taipale",
     "OK, can you extend beyond polynomials to actual neural networks, and use the weight shift back and forth to discover reusable primitives and compress the network without losing predictive power?",78)
para(646,"Context and data    UCI optical recognition of handwritten digits, scikit-learn subset. "
     "Related methods include ZipNN (arXiv 2411.05239) and Unrolling Ternary Neural Networks "
     "(arXiv 1909.04509). See the accompanying README for source links and the complete benchmark.")
label(54,703,"Primary records   e9964a2f     /     Frozen classifiers   30899d92     /     Call prices   3d450fd2")
label(54,720,"SHA-256    "+hashlib.sha256(main).hexdigest())
c.showPage()
c.save()
