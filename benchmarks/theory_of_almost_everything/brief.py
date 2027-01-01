"""Editable, directly labelled vector summary. Run beside the sealed TSVs."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

PROMPTS=["is there a most compressed theory of physics that combines math and graph, like you theorise?","so given error e, can you use HASA with real data to find it?","fun, call it the theory of almost everything"]
W,H=612,840
C=Canvas("The_Theory_of_Almost_Everything.pdf",pagesize=(W,H),invariant=1,pageCompression=1)
C.setTitle("The Theory of Almost Everything")
C.setCreator('Self-abstracting networks')
C.setSubject('Quantised explanations for eleven measured atomic spectra')
C.setAuthor("OpenAI Codex, GPT-6")
ink,teal,ochre,blue,grey="#222222","#14776D","#956214","#45628A","#536069"
L,R=43,569


def line(x,t,xx,tt,color=ink,width=.8):
    C.setStrokeColor(HexColor(color)); C.setLineWidth(width)
    C.line(x,H-t,xx,H-tt)


def label(x,t,s,size=12,bold=False,color=ink,align="left"):
    font="Helvetica-Bold" if bold else "Helvetica"
    s=str(s)
    width=stringWidth(s,font,size)
    x=x-(width/2 if align=="center" else width if align=="right" else 0)
    assert x>=28 and x+width<=W-28 and t<=H-20,(t,s,x,width)
    C.setFillColor(HexColor(color)); C.setFont(font,size)
    C.drawString(x,H-t,s)


def paragraph(top,text,limit,size=12.5,color=ink):
    row=""
    for word in text.split():
        nxt=(row+" "+word).strip()
        if stringWidth(nxt,"Helvetica",size)>R-L:
            label(L,top,row,size,color=color)
            top+=size*1.44
            row=word
        else:
            row=nxt
    label(L,top,row,size,color=color)
    assert top<=limit,(text,top,limit)


def start(page,topic,title,lead):
    C.setFillColorRGB(1,1,1); C.rect(0,0,W,H,fill=1,stroke=0)
    label(L,34,"Self-abstracting networks",12,True,teal)
    label(R,34,topic,12,False,grey,"right")
    line(L,48,R,48,teal,1.6)
    label(L,85,title,24,True)
    paragraph(111,lead,165,13)
    line(L,788,R,788,grey,.7)
    label(L,811,"Research notes    /    1 January 2027",11.5,color=grey)
    label(R,811,f"{page}   /   4",11.5,True,grey,"right")


def panel(t,a,title):
    label(L,t,a,15,True,teal)
    label(L+24,t,title,15,True)


def bars(t,items,domain,fmt,step=33,ticks=None,left=220):
    right=501
    bottom=t+(len(items)-1)*step+22
    line(left,t-16,left,bottom)
    line(left,bottom,right,bottom)
    for x in ticks or [0,domain/2,domain]:
        pos=left+(right-left)*x/domain
        line(pos,bottom,pos,bottom+4)
        label(pos,bottom+19,f"{x:g}",12,False,ink,"center")
    for j,(name,n,c) in enumerate(items):
        assert 0<=n<=domain
        y=t+j*step
        label(left-10,y+4,name,12,False,ink,"right")
        C.setFillColor(HexColor(c))
        C.rect(left+.45,H-y-6.5,(right-left-.45)*n/domain,13,fill=1,stroke=0)
        label(R,y+4,fmt(n),12,False,c,"right")


def table(y,headers,records,xs,step=26):
    for i,(head,x) in enumerate(zip(headers,xs)):
        label(x,y,head,12,True,grey,"left" if not i else "right")
    line(L,y+9,R,y+9,grey,.6)
    for i,vals in enumerate(records):
        for j,(s,x) in enumerate(zip(vals,xs)):
            label(x,y+step*(i+1)+5,s,12,False,ink,"left" if not j else "right")


def source(y,caption,url):
    label(L,y,caption,11.5,color=blue)
    C.linkURL(url,(L,H-y-2,R,H-y+12),relative=0,thickness=0)


def pick(rs,**criteria):
    match=[r for r in rs if all(r[k]==str(v) for k,v in criteria.items())]
    assert len(match)==1,(len(match),criteria)
    return match[0]


import gzip
import math
from statistics import median

def rows(name):
    path=Path("results",name+".tsv")
    with (path.open() if path.exists() else gzip.open(str(path)+".gz","rt")) as f:
        return list(csv.DictReader(f,delimiter="\t"))


def first():
    f=rows("frontier")
    start(1,"Spectroscopy    /    Conditional compression","The Theory of Almost Everything",
          "How much of a spectrum can we explain if a little error is allowed? We tested equations, graphs and equations with exceptions on 1,591 measured transitions across eleven atomic spectra.")
    for x,v,desc in [(L,"177 bytes","fitted model, pooled budget"),
                     (249,"99.81","pooled RMS error"),(420,"4,905 bytes","state and edge list")]:
        label(x,198,v,21,True,teal)
        label(x,219,desc,12)
    line(L,239,R,239,grey,.6)
    panel(268,"a","Fewest model bytes at a given pooled error limit")
    headers=["Limit","Formula","Graph","Either","With corrections"]
    def entry(policy,e):
        m=pick(f,policy=policy,e=e)
        return f"{int(m['upper_bytes']):,}" if m['upper_bytes'] else "No fit"
    table(298,headers,[[f"{e:,}",*[entry(k,e) for k in ("formula","graph","either","all")]]
          for e in (1,10,100,1000,5000)],[L,207,309,404,R],24)
    paragraph(454,"Errors are in inverse centimetres. Each spectrum can use a separate model. The last column also allows a formula with individually encoded changes to selected energy levels.",491,12)
    panel(527,"b","When are the corrections worth their cost?")
    paragraph(553,"At an error limit of 10, allowing corrections cut the shortest code from 875 to 463 bytes. At 100 the saving shrank to 11 bytes. A different charge for the decoder could change that close result.",609,12.5)
    panel(647,"c","What was minimised")
    paragraph(673,"A search over 5,687 fitted programs gave the shortest combination from this catalogue. Each code includes its model tag, precision, parameters and exception addresses. The shared decoder, physical constants and state assignments are given.",737,12)
    paragraph(763,"Every result on this page describes measurements that the model has already seen.",770,12,blue)
    C.showPage()


def second():
    start(2,"Measurement    /    Closure","When a loop does not close",
          "A spectral line measures the gap between two energy levels. If one number belongs to each level, every route between the same two levels must give the same gap.")
    panel(184,"a","Four observed magnesium ion transitions")
    # Two parallel paths through upper states. The lower states are shared.
    x1,x2=161,451
    y1,y2=253,393
    for x in (x1,x2):
        for xx in (x1,x2):
            line(x,y2,xx,y1,teal if xx==x1 else blue,1.7)
    for x,y,name in [(x1,y1,"9p   J = 3/2"),(x2,y1,"7p   J = 3/2"),
                     (x1,y2,"3s   J = 1/2"),(x2,y2,"4d   J = 5/2")]:
        C.setFillColor(HexColor(ink));C.circle(x,H-y,4.2,stroke=0,fill=1)
        label(x,y-14 if y==y1 else y+24,name,12,True,ink,"center")
    label(x1-12,328,"114,916.11",12,False,teal,"right")
    label(x2+12,328,"16,897.41",12,False,blue)
    label(264,267,"21,588.13",12,False,teal,"center")
    label(355,267,"110,204.98",12,False,blue,"center")
    label(306,449,"Two estimates of the 3s to 4d gap, in inverse centimetres",12,False,grey,"center")
    label(166,480,"93,327.98",18,True,teal,"center")
    label(448,480,"93,307.57",18,True,blue,"center")
    label(306,506,"The difference is 20.41",13,True,ink,"center")
    panel(549,"b","An error floor for the entire graph")
    paragraph(577,"Adding more parameters to the level formula cannot erase a disagreement around a loop. Combining the loops in each measured spectrum gave the following lower bounds on RMS error.",621,12)
    table(646,["Ion","Beryllium","Magnesium","Strontium"],
        [["Lower bound","1.060","1.260","1.155"]],[L,276,426,R],24)
    paragraph(717,"All three exclude an error limit of 1 for any single energy per assigned level. Measurement uncertainty, rounding, unresolved structure or a mistaken assignment can each produce disagreement.",765,12,grey)
    C.showPage()


def third():
    p=[x for x in rows("predictive") if x["regime"]=="primary"]
    r=rows("stability")
    start(3,"Prediction    /    Six new spectra","Can a short program predict a missing line?",
          "The director learned from five species. For each new species, specialists fitted its own training lines. A prediction counted only if both validation and unseen transitions met the requested RMS error.")
    panel(191,"a","Species passing both tests, out of six")
    def counts(k,e):
        return sum(int(v["success"]) for v in p if v["policy"]==k and int(v["e"])==e)
    table(223,["Limit","Formula","Graph","Hybrid","H-ASA","Full search"],
          [[f"{e:,}",*[str(counts(k,e)) for k in ("formula","graph","hybrid","hasa","all")]]
           for e in (1,10,100,1000,5000)],[L,173,260,346,433,R],24)
    paragraph(380,"At a limit of 100, H-ASA admitted three spectra. Only magnesium passed the test. Including the rejected fallbacks, RMS error across all 198 unseen lines was 123.60.",423,12)
    panel(460,"b","The strongest individual case was sensitive to the split")
    paragraph(488,"For magnesium at a limit of 10, H-ASA chose a 76-byte formula with 12 level corrections. Its test error was 6.97 on 51 lines. Formula alone gave 16.80. H-ASA passed again on 9 of 24 new partitions of the same data.",544,12)
    label(L,586,"Passes at a limit of 100 across 144 repeated species and split pairs",12,True)
    bars(615,[(name,sum(int(v["success"]) for v in r if v["policy"]==k and v["e"]=="100"),c)
        for name,k,c in [("Formula","formula",ochre),("H-ASA","hasa",blue),("Hybrid","hybrid",teal)]],
        144,lambda x:str(x),step=29,left=172)
    paragraph(742,"The repeated splits overlap. Their counts measure sensitivity to partition choice. The simpler fixed hybrid did better than the director on this endpoint.",770,12,grey)
    C.showPage()


def fourth():
    start(4,"Methods    /    Reproducibility","Where the word ‘almost’ matters",
          "The common decoder knows the assigned states, species and candidate laws. Describing one energy per node can work well for familiar states. A formula can also reach a state with no training edges.")
    panel(186,"a","What travels with the model")
    table(216,["Budget at 100","Model","Design","Total bytes"],[
        ["Pooled RMS limit","177","4,905","5,082"],
        ["Every spectrum passes","216","4,905","5,121"],
        ["Literal 32-bit values","6,364","4,905","11,269"]],[L,331,432,R],24)
    paragraph(328,"A literal list uses more precision than required. The byte counts depend on the coding convention. The graph design includes the transition assignments. The program to decode the files is shared.",377,12)
    panel(405,"b","Evidence and limits")
    paragraph(434,"The pooled minima were checked by a second dynamic program with rational bounds. When whole training and validation groups were shuffled, the director passed no species at 100. In a separate reference-held-out test it passed two of five eligible species.",499,12)
    panel(523,"c","Research request")
    for y,txt in zip((551,591,616),PROMPTS):
        paragraph(y,txt,y+19,12,grey)
    source(656,"NIST Atomic Spectra Database    /    observed vacuum wavelengths    /    DOI 10.18434/T4W30F","https://doi.org/10.18434/T4W30F")
    source(679,"NIST    /    Atomic spectroscopy, term series and quantum defects","https://www.nist.gov/pml/atomic-spectroscopy-compendium-basic-ideas-notation-data-and-formulas/atomic-spectroscopy-term")
    source(702,"jutaipal/self-abstracting-networks    /    rsgl-replicated-graph-injection","https://github.com/jutaipal/self-abstracting-networks/tree/rsgl-replicated-graph-injection/benchmarks/theory_of_almost_everything")
    label(L,731,"SHA-256 prefixes    /    pooled d932d5155526    /    design 1198db808f99",11.5,color=grey)
    label(L,756,"OpenAI Codex (GPT-6)    /    Intel Xeon Platinum 8370C    /    CPU only",11.5,color=grey)
    C.showPage()


if __name__=="__main__":
    first()
    second()
    third()
    fourth()
    C.save()
