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
g = s["groups"]["trained"]
steps = g["steps"]
costs = g["costs"]
nodes = g["hierarchy"]
c = Canvas(str(here/"Weighted_translation.pdf"),pagesize=(612,792),invariant=1)
c.setTitle("Changing the price of a neural network")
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







start(1, "Moving a network between numbers and edges",
      "Raising the price of numerical coefficients moved the same trained computation into a graph. "
      "Reversing the prices recovered every original parameter, including the biases.")
strip([(str(g["n"]),"trained networks"),(f"{steps[3]['ordinary']['flips']:,} / {steps[3]['ordinary']['decisions']:,}","digit decisions changed"),
       (f"{steps[3]['bytes']/steps[0]['bytes']:.2f}x","graph / literal bytes")])

bars(247,"a    Parameters expressed as graph operations (%)",
     [(name,100*t["graph_share"],col) for name,t,col in zip(
         ["Equal prices","Math costs 2x","Math costs 2.5x","Math costs 16x","Graph costs 16x"],
         steps,[blue,teal,teal,teal,blue])],100,[(0,"0"),(50,"50"),(100,"100")],".1f")
bars(473,"b    Mean storage per trained model (bytes)",
     [("Prior exact archive",costs["archive"],blue),("Literal program",steps[0]["bytes"],blue),
      ("Graph program",steps[3]["bytes"],ochre)],115000,[(0,"0"),(50000,"50,000"),(100000,"100,000")])
note(626,"What did the weight change buy?",
     "It changed the representation. The graph took more space than the original table of coefficients. "
     "Returning to equal prices recovered the initial program every time. The earlier exact archive "
     "remained smaller. Bars show actual model bytes before the one-time reader cost.",87)
c.showPage()

start(2,"What was supplied and what was learned?",
      "H-ASA dispatched a specialist for each price setting. The specialist chose where to replace "
      "numbers with signed sums and how to share those sums among outputs.")
strip([(f"{nodes['nodes']:,.0f}","sum nodes per graph"),(f"{nodes['depth3_calls']:,.0f}","uses at depth 3 or more"),
       (f"{nodes['same_partition_saving_bytes']:,.0f} bytes","saved by port ordering")])
label(54,247,"How the writer works",True)
para(268,"A float32 number is a signed sum of powers of two. For each power, an output needs a sum "
     "of selected inputs. The writer creates a node for a partial sum once and can refer to it again. "
     "To reconstruct the complete output it doubles the running sum and adds the next contribution.")
para(323,"The language supplies addition, signs, place values, a constant input, the ReLU boundaries and "
     "the original widths. Within windows of up to five inputs, the writer finds the order requiring "
     "fewest definitions. A second search selects windows and literal runs by their total priced cost.")
label(54,395,"Seven successive inputs, each carrying only the last program",True)
table(423,[("Math price / graph price","Graph share","Actual bytes","H-ASA accepted")]+[
    (name,f"{t['graph_share']:.1%}",f"{t['bytes']:,.0f}",f"{t['accepted']} / {g['n']}") for name,t in zip(
        ["1 / 1","2 / 1","2.5 / 1","16 / 1","1 / 16","16 / 1","1 / 1"],steps)], [54,295,423,558])
note(628,"What the acceptance gate measures",
     f"The gate compared one reconstructed logit with its source on {s['confirm']:,} synthetic inputs. "
     f"On just 256 inputs it accepted {g['accepted_short']} of {g['n']} identical graph proposals because the evidence "
     "had to cover their real size. This is a check on teacher fidelity. We assessed digit performance separately.",88)
c.showPage()

start(3,"Does the circuit itself still work?",
      "We evaluated the addition graph directly and checked its outputs against an independent dense "
      "calculation. We also decoded the parameters and replayed the original float32 computation.")
ordinary = steps[3]["ordinary"]
left = steps[3]["left"]
strip([(f"{ordinary['direct']['accuracy']:.2%}","ordinary accuracy"),(f"{left['direct']['accuracy']:.2%}","shifted accuracy"),
       (f"{left['flips']:,} / {left['decisions']:,}","shifted decisions changed")])
label(54,247,"A check independent of the inverse writer",True)
gap = max(ordinary["max_vs_float64"],left["max_vs_float64"])
orig = max(ordinary["max_vs_float32"],left["max_vs_float32"])
para(268,f"Peak differences were {gap:.3g} against a double-precision reference and "
     f"{orig:.3g} against original float32 logits. The recovered dense parameters and the resulting "
     "float32 logits matched bit for bit. Floating-point order can still matter near a decision boundary.")
para(324,"We tested three groups of eight fitted networks. Repeated fits shared digits, and the exchanged "
     "split reused some earlier examples. These totals count model decisions. They do not represent "
     "independent images. Four random-label fits provided a separate control.")
label(54,395,"Does the original order make shorter graphs?",True)
table(423,[("Equivalent network","Mean bytes","Difference","Adjusted p"),
           ("Original order",f"{steps[3]['bytes']:,.0f}","-","-")]+[
      (label_,f"{v['mean']:,.0f}",f"{v['delta']:+.2f}",f"{v['adjusted']:.2f}") for label_,v in (
       ("Hidden units shuffled",g["order"]["hidden"]),("Pixels and units shuffled",g["order"]["pixels_hidden"]))],
      [54,330,450,558])
para(537,"We used 19 whole-panel reorderings for each comparison. A relabelled neuron carried its "
     "incoming and outgoing weights together. Reordered pixels travelled with their inputs. These "
     "controls measure sensitivity to order. The price of deploying a permutation is outside this test.")
note(592,"Next discriminating test",
     "Let a graph pass propose a reusable rule. Keep it only if its definition, references and residuals "
     "together shorten the unweighted code on new networks. Compare against a direct search with "
     "the same compute budget.",78)
label(54,693,"Experiment and source",True)
label(54,709,"SAN    011d3474   /   fb9facd6")
label(54,724,"Related work    urHASA and SC duality")
label(286,693,"Summary SHA-256",True)
digest = hashlib.sha256(main).hexdigest()
label(286,709,digest[:32])
label(286,724,digest[32:])
c.showPage()
c.save()
