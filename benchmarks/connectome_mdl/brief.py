"""Create the three-page brief from results. Run in benchmarks/connectome_mdl."""
import json
from hashlib import sha256
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

folder = Path("results")
def read(key):
    return json.loads((folder/f"{key}.json").read_text())

worm,fly = read("worm"),read("fly")
c = Canvas("Connectomes.pdf",pagesize=(612,792),invariant=1)
c.setTitle("Whole connectomes as executable equations")
ink,teal,blue = "#222222","#007970","#485E90"
def label(x,y,s,size=10,bold=False,col=ink,align="left"):
    c.setFillColor(HexColor(col))
    c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
    fn = dict(left=c.drawString,right=c.drawRightString,center=c.drawCentredString)
    fn[align](x,y,s)

def line(x,y,u,v,col=ink,width=.8):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(width)
    c.line(x,y,u,v)

def paragraph(y,s,width=496,x=56):
    for t in simpleSplit(s,"Helvetica",10,width):
        label(x,y,t)
        y-=14
    return y

def title(number,head,deck):
    label(56,738,"SAN    /    CONNECTOMES                                          1 JANUARY 2027",10,True,teal)
    label(556,738,f"0{number}   /   03",10,True,teal,"right")
    line(56,727,556,727,teal)
    label(56,693,head,20,True)
    paragraph(669,deck)
    line(56,56,556,56)
    label(56,39,"Computational analysis   /   OpenAI Codex with Jussi Taipale",9)
    label(556,39,"urHASA-connectome-mdl",9,True,teal,"right")

def table(y,heads,rows,xs):
    for i,(x,h) in enumerate(zip(xs,heads)):
        label(x,y,h,10,True,teal,"right" if i else "left")
    line(56,y-8,556,y-8)
    for row in rows:
        y-=24
        for i,(x,t) in enumerate(zip(xs,row)):
            label(x,y,t,10,False,ink,"right" if i else "left")
    line(56,y-10,556,y-10)

def section(y,s):
    label(56,y,s,13,True)

title(1,"Whole connectomes as executable equations",
      "SAN translated all four wiring maps in full. Local searches made the algebra tractable, and a separate reader recovered every contact count from the exported equations.")
for x,a,b in [(56,"279","Worm neurons"),(223,"2,952","Larval fly neurons"),(390,"0","Wrong coefficients")]:
    label(x,600,a,18,True,teal)
    label(x,581,b)
section(542,"How much shorter was the executable program?")
labels = ("Worm chemical","Fly axon to dendrite","Worm gap junctions","Fly all compartments")
rows = []
for name,tag in zip(labels,("worm","fly","gap","all")):
    raw = read(tag+"_translation")["direct"]["total_bits"]
    group = read(tag+"_segments")["grouped_whole"]["total_bits"]
    best = read(tag+"_combined")["winner"]["bits"]
    rows.append((name,f"{raw:,}",f"{group:,}",f"{best:,}",f"{100*(1-best/raw):.2f}%"))
table(514,["Map","Direct","Grouped","Best tested","Saving"],rows,[56,259,365,470,556])
paragraph(382,"Each column of bit counts uses the same SAN program code. Direct sums the inputs of each receiver. Grouped adds together inputs with the same contact count before scaling them. The last column compares the shortest program tried with Direct. All programs use the same neuron identifiers.")
section(308,"Sharing helped in the larval fly")
paragraph(284,"The shortest fly program kept 1,262 sums shared across pairs of receivers. This saved another 20,482 bits (0.79%) relative to grouping alone. The worm kept no shared pairs in this comparison. With all fly compartments combined, sharing saved just 247 bits beyond grouping.")
section(211,"What the equation means")
paragraph(187,"The equation evaluates F(x, z) = x^T W z. The row of W identifies a sender and the column a receiver. Setting one receiver selector z to one and all others to zero yields its complete input sum. Both the data and the formula retain self contacts, silent rows and the original neuron order.")
paragraph(118,"These are structural identities. The counts alone do not identify physiological gains, signs, dynamics or behavioural computations. The two maps per animal are related measurements.")
c.showPage()

title(2,"The price of sharing a calculation",
      "Raising the price of a graph bit favoured formulas that covered more connections. Beyond a modest shift, the combined storage cost rose in both animals.")
def panel(x,y,title,metric,maxy,ticks,low=0):
    label(x-23,y+153,title,11,True)
    w,h=156,127
    def point(t,v):
        return x+(t-.75)/1.25*w, y+(v-low)/(maxy-low)*h
    line(x,y,x+w,y)
    line(x,y,x,y+h)
    for v in ticks:
        tx,ty=point(.75,v)
        line(tx-4,ty,tx,ty)
        label(tx-7,ty-3,str(v),10,align="right")
    for t in (1,1.5,2):
        tx,ty=point(t,low)
        line(tx,ty-4,tx,ty)
        label(tx,ty-16,str(t),10,align="center")
    label(x+w/2,y-35,"Relative price of graph bits",10,align="center")
    for data,col,name in ((fly,teal,"Fly"),(worm,blue,"Worm")):
        pts=[point(r["weight"],metric(data,r)) for r in data["prices"][2:8]]
        for a,b in zip(pts,pts[1:]):
            line(*a,*b,col,1.5)
        for a,b in pts:
            c.setFillColor(HexColor(col))
            c.circle(a,b,2.4,fill=1,stroke=0)
        label(pts[-1][0]+7,pts[-1][1]-3,name,10,col=col)
panel(80,451,"a    Edges in formulas (%)",lambda d,r:100*r["edges"]/d["edges"],60,[0,30,60])
panel(347,451,"b    Total bits (% of graph only)",lambda d,r:100*(1-r["saved_bits"]/d["graph_only_bits"]),111,[100,105,110],99)
paragraph(381,"Each point comes from an exact model. Lines join sampled prices. The storage code counts the residual edges, formulas and all their neuron assignments. Fixed labels and padding are excluded. Page 1 instead counts the bits needed to describe a program in the SAN instruction set.")
section(316,"A concrete shared input in the worm")
paragraph(291,"At twice the graph price, the same seven weighted inputs contribute to AVAL and AVAR. The other inputs to these two neurons can differ. The shared part is")
label(56,247,"7 AVBL + AVJR + 5 RICR + 6 PVDL + 2 PVPL + 7 PHBR + 7 PVCR",12,True,teal)
paragraph(218,"Each name stands for an input coordinate. The formula replaces fourteen separate weighted contributions. The model also encodes the seven sources, two destinations and gains.")
section(157,"Where sharing stops paying")
paragraph(133,"At twice the graph price, formulas covered 39.6% of worm edges and 59.4% of fly edges. Total bits rose by 8.2% and 10.1%, respectively. Restoring the earlier price reproduced the original program bytes in every map.")
c.showPage()

title(3,"What survives the controls?",
      "The fly topology helped the storage model. Shuffling the weights on that same topology often gave similar savings, which limits the biological interpretation.")
section(604,"Equal prices in the storage code")
table(574,["Map","Saved bits","Shuffled counts","Rewired graph"],
      [("Worm chemical","0","0","0"),("Fly axon to dendrite","2,046","1,942","0")],[56,258,419,555])
paragraph(491,"The two control columns give mean savings across 99 refits each. Shuffling preserved every edge and each sender's count distribution. Rewiring preserved both degree sequences and each sender's count distribution. Each reference starts from the same animal.")
paragraph(431,"For the fly, the one-sided empirical P value was 0.25 for weight shuffling and 0.01 for rewiring (0.04 after adjustment across four tests). Both worm P values were 1. These comparisons concern the prespecified storage statistic. The later combined program comparison is exploratory.")
section(364,"Checking translation at two scales")
paragraph(340,"The polynomial compiler searched 963 worm and 23,755 fly segments at four prices, using up to four variables per segment. It checked exact rational coefficients. Increasing the price from 1 to 2 changed the winning program in one worm segment and 90 fly segments.")
paragraph(280,"The whole-graph reader then provided a separate check of the complete models. A second parser expanded each saved formula and compared all 77,841 worm and 8,714,304 fly entries per map, including zeros. The search for a globally shortest symbolic expression remains open.")
section(211,"Data and provenance")
paragraph(187,"Varshney et al. (2011), PLoS Computational Biology 7, e1001066. Winding et al. (2023), Science 379, eadd9330, supplementary data S1. The pinned source hashes, model reader and tests accompany this brief.")
paragraph(137,"SAN base a967c68c. Primary comparison d91c337f. Whole equations ddcaabe5. The digest below covers the eight neutral and mixed model files concatenated in filename order.")
sha=sha256()
for p in sorted(folder.glob("*.cgm")):
    if "_selected" not in p.name:
        sha.update(p.read_bytes())
label(56,87,"SHA-256",9,True,teal)
label(119,87,sha.hexdigest(),9)
c.showPage()
c.save()
