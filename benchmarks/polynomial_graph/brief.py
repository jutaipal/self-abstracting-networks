"""Build the three-page vector brief from the checked records with ReportLab."""
import gzip
import json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here = Path(__file__).parent
fluid = json.loads((here/"fluid.json").read_text())
rows = json.loads(gzip.decompress((here/"common.json.gz").read_bytes()))
c = Canvas(str(here/"Polynomial_graphs.pdf"), pagesize=(612,792), invariant=1)
c.setTitle("What does a primitive cost?")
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
    label(54,49,"SAN    /    GRAPH LANGUAGE                                      RESEARCH BRIEF     1 JANUARY 2027",True,teal,size=10)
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


def group(a, name):
    subset = [r for r in rows if r["case"] == a]
    return sum(r["core"][name] for r in subset)


base = sum(r["core"]["baseline"] for r in rows)
split = sum(r["core"]["bits"] for r in rows)
paid = sum(r["learn"]["bits"] for r in rows)
start(1, "What does a primitive cost?",
      "A short formula can hide a long definition. We gave both representations the same arithmetic operations, then let the graph define one reusable operation and pay for it once.")
strip([(f"{base:,}", "Baseline bits over 40 cases"), (f"{split:,}", "With variable splits"), (f"{paid:,}", "With paid definitions")])
label(54,248,"a    Where splitting saved bits",True)
label(54,269,"Reduction from the best direct or Horner program, pooled over eight seeds per case")
for i,(case,name) in enumerate([("two","Two products"),("exception","One exception"),("product","One product"),("permutation","Shuffled"),("sparse","Sparse")]):
    y = 298+i*28
    reduction = 1-group(case,"bits")/group(case,"baseline")
    label(165,y+3,name,align="right")
    if reduction:
        rule(176,y,176+640*reduction,y,teal,11)
    label(184+640*reduction,y+3,f"{100*reduction:.1f}%")
rule(176,282,176,430)
rule(176,430,496,430)
for x,t in [(176,"0"),(336,"25%"),(496,"50%")]:
    rule(x,430,x,434)
    label(x,448,t,align="center")
label(54,482,"b    The effect of a reusable operation",True)
para(504,"Splitting the variables shortened 20 of 40 programs and tied on the rest. Once the graph could also name a repeated calculation, only four programs got shorter. The additional saving was 18 bits in total.")
para(552,"These are exact arithmetic programs for small synthetic polynomials. Fewer encoded bits do not guarantee faster evaluation. In the original six-operation comparison the median compilation time grew from 104 to 302 ms.")
label(54,611,"For specialists",True,teal)
para(632,"Each case supplies all 81 values on a four-variable grid. We assume degree at most two per variable. Both methods share common subexpressions. The baseline tries all 24 Horner orders with and without removing scalar factors. The expanded search adds seven unordered variable partitions.")
para(691,"The figure uses the common basis of input, rational constant, addition and multiplication. The six-operation comparison also admits scale and square. Times refer only to that original run.")
c.showPage()

start(2, "Pay once, then count the calls",
      "The worked example adds the same function of several inputs. Each copy computes the seventh power plus five times the fourth power plus three times the square.")
strip([("85 bits","Definition in the two-call case"), ("35 bits","Caller including its header"), ("120 bits","Total against 165 inline")])
label(54,248,"a    Reusing a calculation on different inputs",True)
label(54,270,"Encoded length in bits")
rule(96,292,96,475)
rule(96,475,454,475)
for v in (0,300,600):
    y=475-v*.3
    rule(92,y,96,y)
    label(84,y+3,str(v),align="right")
for n in [1,3,6]:
    x=96+(n-1)*71
    rule(x,475,x,479)
    label(x,494,str(n),align="center")
label(280,511,"Number of inputs",align="center")
for field,title,color in [("core","Inline",blue),("paid","Paid",teal)]:
    vals=[r[field] for r in fluid["reuse"] if not r["distinct"]]
    for i,v in enumerate(vals):
        x,y=96+i*71,475-v*.3
        if i:
            rule(x-71,475-vals[i-1]*.3,x,y,color,1.6)
        c.setFillColor(HexColor(color))
        c.circle(x,792-y,2.6,fill=1,stroke=0)
    label(463,y+3,f"{title}  {v}",color=color)
label(54,550,"b    What a free name conceals",True)
para(572,"With two inputs, a reader who already knows the definition needs only 35 bits. A new reader needs the full 120 bits. At one input the writer keeps the 86-bit inline program. At six it pays 230 bits in total, against 590 inline.")
para(624,"With different coefficients at every site, the six-input saving shrinks to 28 bits. A small common operation remains available. This example was constructed to expose reuse and is separate from the forty-case comparison.")
label(54,681,"For specialists",True,teal)
para(702,"A call substitutes one variable into the stored body. Every decoded result is expanded over rational coefficients. Equal anonymous trees qualify only if their variable bindings also agree.")
c.showPage()

start(3,"Continuous prices, discrete graphs",
      "The writer chooses a program for 3x + 15xy. Its search price combines the cost of wiring with the cost of mathematical operations and constants. The confirmation gate sees the complete program length.")
label(54,175,"a    Two ways to write the same polynomial",True)
for j,vals in enumerate([("Program","Wiring","Math","Total"),("3(x + 5xy)","36","38","74"),("x(3 + 15y)","30","39","69")]):
    y = 201+22*j
    for x,t in zip([54,330,425,526],vals):
        label(x,y,t,color=teal if not j else ink,align="left" if x==54 else "right")
rule(54,208,550,208)
para(270,"With the mathematical weight fixed at one, the programs tie at a wiring weight of 1/6. Below that value, saving one mathematical bit justifies six extra wiring bits. Equal weights select the 69-bit graph.")
label(54,322,"b    Expected wiring cost changes smoothly",True)
label(54,344,"Mean wiring bits at temperature 3")
rule(96,363,96,488)
rule(96,488,475,488)
for tick in (30,32,34):
    y=488-(tick-30)*24
    rule(92,y,96,y)
    label(84,y+3,str(tick),align="right")
last=None
for row in fluid["missions"]:
    if not row["truth"] or row["graph_weight"]>2:
        continue
    x,y=96+row["graph_weight"]*189,488-24*(row["expected_g"]-30)
    if last:
        rule(*last,x,y,blue,1.6)
    c.setFillColor(HexColor(blue))
    c.circle(x,792-y,2.2,fill=1,stroke=0)
    last=x,y
for v in (0,1,2):
    x=96+189*v
    rule(x,488,x,492)
    label(x,507,str(v),align="center")
label(290,524,"Wiring weight",align="center")
para(551,"The demonstration uses four training points and separate screening, confirmation and test inputs. H-ASA rejected all 11 incorrect training-label arrangements at equal prices. This single example does not establish a false discovery rate.")
label(54,607,"Evidence and limits",True,teal)
para(628,"The graph worker needs a complete noiseless integer grid. The declared degree limit determines whether it can extrapolate. The code ranks a finite list. It cannot certify the shortest possible program.")
para(670,"Methods build on Kuipers et al., Code Optimization in FORM (2013), and Hamm and Huang, CUR Decompositions, Approximations, and Perturbations (2019). See the accompanying technical note for links and reproduction commands.")
label(54,722,"CPU, Linux x86-64   /   Code bfd340e7   /   Results 4d537864   /   Common JSON SHA-256  5a7803f8bdfc3fac")
c.showPage()
c.save()
