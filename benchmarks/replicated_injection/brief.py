"""Editable, directly labelled vector summary. Run beside the sealed TSVs."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

PROMPT="OK, commit. Now, see what the math to graph language and feature injection threads are doing, and contribute to that, work autonomously 1h min, 3 h max on solving the important theoretical and engineering problems. Mission is still the original one from self-abstracting-networks (the 2 paras I wrote)"
W,H=612,840
C=Canvas("Graph_transfer.pdf",pagesize=(W,H),invariant=1,pageCompression=1)
C.setTitle("What transfers when a feature changes sign?")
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


def rows(name):
    with Path("results/"+name+".summary.tsv").open() as f:
        return list(csv.DictReader(f,delimiter="\t"))


def pick(rs,**criteria):
    match=[r for r in rs if all(r[k]==str(v) for k,v in criteria.items())]
    assert len(match)==1,(len(match),criteria)
    return match[0]


def graph_page():
    g=pick(rows("graph"),mode="interior",graphs=4)
    value=lambda k:1000*float(g[k])
    start(1,"Transfer across contexts","What transfers when a feature changes sign?",
          "A new task may use the same computation with an unknown sign. Averaging the two possible outputs can preserve useful information even when the average coefficient is zero.")
    for x,v,desc in [(L,f"{100*(1-value('output_mean')/value('rollback')):.1f}%","lower test error"),
                     (225,"126 / 128","correct sites ranked first"),(421,"100 / 128","exact edits retained")]:
        label(x,195,v,23,True,teal)
        label(x,216,desc,12)
    line(L,234,R,234,grey,.6)
    panel(264,"a","Placement of the unknown sign")
    label(L,295,"Before the square",12,True,blue)
    label(205,295,"Average (h + az)² and (h - az)²",12)
    label(R,295,"h² + a²z²",12,True,teal,"right")
    label(L,321,"After the square",12,True,blue)
    label(205,321,"Average h² + az and h² - az",12)
    label(R,321,"h²",12,True,ink,"right")
    paragraph(350,"Here h is the parent signal and az is the proposed change. Only the first position leaves a shared contribution when the signs cancel.",382,12)
    panel(410,"b","Mean squared error on new graphs, times 1,000")
    bars(444,[(n,value(k),c) for n,k,c in [
        ("Zero coefficient","rollback",ochre),("Expanded readout","expanded",blue),
        ("Average outputs","output_mean",teal),("True midpoint","oracle_cold",blue),
        ("One labelled graph","one_anchor_graph",teal)]],10,lambda n:f"{n:.2f}")
    panel(654,"c","What the test establishes")
    paragraph(680,"Each panel supplied a known parent graph and a grammar of 14 expressions. The search tested three sites, five strengths and both signs. Target graphs were denser, with the two possible signs weighted equally.",723,12)
    paragraph(750,"For specialists   The paired 95% interval for the error reduction was 0.00572 to 0.00785. The after-square control gave zero gain. Results are synthetic.",772,12,grey)
    C.showPage()


def admission_page():
    v=rows("confirm")
    def main(k):
        return pick(v,mode="RandomSign_ZeroMean_CEx",scale=.35,n=600,arm=k)
    start(2,"Discovery and admission","Training had already found the weak effects",
          "An eight-task benchmark supplied one linear feature and one interaction among 249 candidates. The training screen ranked both first on every fresh panel. Most losses occurred when deciding what to keep.")
    panel(191,"a","Exact feature pairs with no extras, out of 128")
    bars(228,[(name,128*float(main(k)["exact"]),c) for name,k,c in [
        ("Original rule","parent_support",ochre),("Signed confirmation","confirm_signed",blue),
        ("Joint confirmation","ranked",teal),("First two unconditionally","eager2",blue)]],
        128,lambda x:f"{x:.0f}",step=35)
    panel(414,"b","Prediction and false activations")
    table(445,["Method","Test R²","Permuted","Pure noise"],[
        [n,f"{float(main(k)['native_parent_r2' if k=='parent_support' else 'r2']):.5f}",
         *[str(round(float(pick(v,mode=m,scale=.35,n=600,arm=k)["fwer"])*256))+" / 256"
           for m in ("permuted","R5_PureNull")]]
        for n,k in [("Original rule","parent_support"),("Signed confirmation","confirm_signed"),
                    ("Joint confirmation","ranked"),("First two unconditionally","eager2")]],
        [L,298,427,R])
    paragraph(595,"Freezing the directions on training data allowed a fresh check of their combined effect. The joint rule recovered more exact pairs, but the simpler signed check predicted better. The original rule was more conservative.",638,12)
    panel(666,"c","When clipping hides the mean")
    paragraph(693,"In a separate control, rare large responses exactly compensated the common effect. Both robust methods selected a spurious mean effect on 32 of 32 panels. Symmetric noise controls alone missed this failure.",734,12)
    source(768,"Related work    Wasserman & Roeder (2009)    /    High dimensional variable selection","https://doi.org/10.1214/08-AOS646")
    C.showPage()


def query_page():
    v=rows("active")
    def score(k,n,case="mix",metric="mse"):
        return 1000*float(pick(v,case=case,policy=k,budget=n)[metric])
    start(3,"Choosing what to measure","One chosen node versus a whole graph",
          "The new context could use a positive effect, a negative effect or no effect. The adviser compared predictions across 288 unlabelled nodes. It could then ask for the response at one of them.")
    panel(189,"a","Mean squared error after acquisition, times 1,000")
    bars(223,[(name,score(k,n),c) for name,k,n,c in [
        ("Random node","random",1,ochre),("Random graph, 24 nodes","random",24,ochre),
        ("Expected gain, 1 node","gain",1,teal),("Disagreement, 1 node","disagreement",1,blue),
        ("Expected gain, 4 nodes","gain",4,teal)]],3,lambda x:f"{x:.3f}",step=31)
    paragraph(423,"The one-label advantage over a random graph was 0.00079, with paired 95% interval 0.00040 to 0.00121. Simple predictive disagreement performed just as well as integrating over possible responses.",465,12)
    panel(503,"b","What happens if the feature is absent?")
    table(534,["One acquisition","Inactive error","Active error"],[
        [n,f"{score(k,1,metric='inactive_mse')/1000:.5f}",f"{score(k,1,metric='active_mse')/1000:.5f}"]
        for n,k in [("Two signs only","binary"),("Include an inactive state","gain")]],
        [L,408,R])
    paragraph(632,"A third state reduced damage from transferring an absent feature. If the mechanism itself changed, the one-label error rose to 0.00272. All three states and the noise scale were supplied to the adviser.",673,12)
    paragraph(710,"For specialists   The benchmark reused a fitted computation. The random 24 nodes shared a graph. Label counts exclude computation and unlabelled inputs.",735,12,grey)
    source(766,"Related work    Chaloner & Verdinelli (1995)    /    Bayesian experimental design","https://doi.org/10.1214/ss/1177009939")
    C.showPage()


def sequence_page():
    v=rows("pwm")
    def get(arm,control="signal"):
        r=pick(v,n=6144,bank="real",arm=arm,control=control)
        return [f"{float(r['clean_mse']):.2f}",f"{100*float(r['rare']):.1f}%",
                f"{100*float(r['specificity']):.1f}%"]
    start(4,"Sequence benchmark","The prior alone predicted better",
          "The sequence test used real motif matrices with simulated outcomes. Even after shuffling training and confirmation labels, the neural network appeared to recover 12.3% of rare weak effects.")
    panel(191,"a","Average prediction and the rare-effect control")
    table(224,["Model","Clean MSE","Rare recovered","Specificity"],[
        ["CNN, shuffled labels",*get("raw_net","permuted")],
        ["CNN, real labels",*get("raw_net")],
        ["Guarded hybrid",*get("hybrid_safe")],
        ["Ordinary stacking",*get("hybrid_stack")],
        ["Guarded prior alone",*get("prior_safe")]],
        [L,311,451,R],23)
    paragraph(381,"Ten panels used 6,144 training and 2,048 confirmation rows each. The hybrid kept a poor CNN on five panels. The prior reduced prediction error, but even its rare-effect estimates had more squared error than predicting zero change.",432,12)
    panel(469,"b","Choosing 256 labels helped within the same budget")
    batch=rows("batch")
    def score(policy):
        return float(pick(batch,policy=policy,arm="admit")["clean_mse"])
    paragraph(496,f"On 24 fresh panels, mean squared error was {score('gain'):.2f} with expected-gain acquisition, {score('random'):.2f} with 256 random labels and {score('random4'):.2f} with 1,024 random labels. The proposed saving of one third of total labels failed. These data do not establish transfer to real measurements.",550,12)
    panel(587,"c","Research request and provenance")
    paragraph(614,PROMPT,683,11.5,grey)
    source(704,"JASPAR 2024    /    CORE vertebrates    /    SHA-256 prefix 2a6c7c24afb0","https://doi.org/10.1093/nar/gkad1059")
    source(730,"jutaipal/self-abstracting-networks    /    rsgl-replicated-graph-injection","https://github.com/jutaipal/self-abstracting-networks/tree/rsgl-replicated-graph-injection/benchmarks/replicated_injection")
    label(L,758,"OpenAI Codex (GPT-6)    /    Intel Xeon Platinum 8370C    /    CPU only",11.5,color=grey)
    C.showPage()


if __name__=="__main__":
    graph_page()
    admission_page()
    query_page()
    sequence_page()
    C.save()
