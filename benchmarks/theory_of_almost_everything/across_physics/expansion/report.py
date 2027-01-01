"""Generate the four-page research note using the parent vector template."""
from pathlib import Path
import csv,json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import brief
from brief import start, panel, label, paragraph, table, bars, source, line, ink, blue, teal, grey, ochre, L, R
from reportlab.pdfgen.canvas import Canvas

C=brief.C=Canvas("Quantum_Matter_and_Gravity.pdf",pagesize=(612,840),invariant=1,pageCompression=1)
C.setTitle("The Theory of Almost Everything | Quantum matter and gravity")
C.setCreator("Self-abstracting networks")
C.setAuthor("OpenAI Codex, GPT-6")
base=Path("results")
def rows(s):
    with (base/(s+".tsv")).open() as fp:
        return list(csv.DictReader(fp,delimiter="\t"))
lab=json.loads((base/"lab.json").read_text())
cost={(r['mode'],r['e']):int(r['bytes']) for r in rows('sharing')}
assert (base/"unified.bin").stat().st_size==3913
assert sum(int(r['success']) for r in rows('transfer') if r['option']=="clean_core")==9
assert sum(float(r["normalised"])<=.1 for r in rows("new_core"))==3

start(1,"The Theory of Almost Everything    /    01","Quantum matter and gravity",
      "Could a demand for one description make a solved problem look unsolved? We compared a common rule, specialised rules and a single expression that can represent those specialisations.")
panel(188,"a","Five laboratory studies of the response to gravity")
paragraph(217,"One experiment measured neutron states above a mirror. Four used frequency shifts in clocks. We compared each result with the expected response to gravity at its location.",271,12)
label(L,300,"Measured minus predicted, in units of reported uncertainty",12,True)
left,right=185,493
def xp(v):return left+(v+1)*(right-left)/3
line(left,320,left,500)
line(left,500,right,500)
for x in [-1,0,2]:
    line(xp(x),500,xp(x),504)
    label(xp(x),521,str(x),12,False,ink,"center")
for i,(name,row) in enumerate(zip(["Grenoble neutron","Boulder clock","JILA clock","Wisconsin clock","Tokyo clock"],lab["measured"])):
    v=row["pull"]
    c=teal if i==0 else blue
    t=340+33*i
    label(left-12,t+4,name,12,False,ink,"right")
    line(xp(0),t,xp(v),t,c,2)
    C.setFillColor(brief.HexColor(c))
    C.circle(xp(v),840-t,4,stroke=0,fill=1)
    label(R,t+4,f"{v:+.2f}",12,True,c,"right")
panel(575,"b","Where one response stops fitting")
paragraph(603,"A common response needs a tolerance of at least 1.40 standard errors. At a limit of one, separate responses fit in 12 bits. One rule with two cases fits in the same 12 bits. At 1.5, the original predictions pass without adjustment.",671,12.5)
paragraph(718,"These experiments test quantum matter in a classical field. They cannot determine whether the gravitational field itself is quantum.",765,12,blue)
C.showPage()

start(2,"The Theory of Almost Everything    /    02","Is there evidence of a conflict?",
      "The neutron and clock estimates differed by 1.43 combined standard errors. The clock estimate is dominated by Tokyo. The two neutron transitions came from the same fit and count as one study.")
panel(188,"a","A strict limit often rejects a correct common law")
paragraph(216,"We generated 100,000 sets of five measurements under one common response, assuming independent Gaussian errors with the published uncertainty scales.",274,12)
table(303,["Limit","Common fit fails","Only split responses fit"],
      [[f"{r['e']:g}",f"{100*r['common_fail']:.1f}%",f"{100*r['only_split']:.1f}%"] for r in lab["simulations"][0]["rates"]],[L,352,R],26)
paragraph(455,"In 49.7% of simulations the smallest tolerance allowing a common response was at least as large as the observed one. This model of the measurement errors is an assumption.",516,12)
panel(550,"b","A second test with 76 white dwarfs")
paragraph(581,"Electron degeneracy pressure resists gravity. We adjusted a cold-star approximation for temperature and used it to predict masses in eclipsing binaries and gravitational redshifts in a different sample.",647,12)
table(664,["Held-out fractional RMS","Stars","Shared fit","Separate fits"],
      [["Eclipse masses",5,"13.7%","15.1%"],["Gravitational shifts",10,"14.0%","13.1%"]],[L,295,435,R],23)
paragraph(751,"The ranking reversed across samples. Shuffled fits often did as well.",776,12,blue)
C.showPage()

start(3,"The Theory of Almost Everything    /    03","Where specialisation paid",
      "On 1,007 transitions across 13 ions, we tested whether an orbital correction should be shared by all ions, shared only within electron-core families, or fitted separately for every ion.")
panel(184,"a","Bytes including the remaining errors")
bars(239,[(k,cost[m,"0.1"],c) for k,m,c in [
    ("Pooled model","global",ochre),("One per ion","local",grey),("One per family","specialists",teal),
    ("One polynomial", "nested",blue)]],700,lambda x:str(x),step=38,left=176)
assert int(rows("polynomial")[1]["bytes"])==cost["nested","0.1"]
paragraph(428,"The best of 999 random groupings took 471 bytes. The physical grouping took 408. A single cubic expression matched it by retaining the same four sets of coefficients.",482,12)
panel(530,"b","One expression can still contain four separate answers")
paragraph(560,"We fitted a fixed four-term correction using only the other ions. When data from the same core were available, 9 of 13 ions passed the RMS threshold, even after removing shared source references.",631,12.5)
paragraph(658,"When we withheld an entire family, a quadratic through the three remaining cores passed for only 3 of 13 ions. Rewriting the known cases as one formula gave us no guarantee about a new case.",738,12.5)
paragraph(763,"Both tests used 10% of each ion's discovery standard deviation.",779,12,blue)
C.showPage()

start(4,"The Theory of Almost Everything    /    04","What the expanded archive contains",
      "Thirteen ionic spectra and two stellar samples brought the benchmark to 42 tasks. Five small laboratory summaries have their own uncertainty-based test and are counted separately.")
panel(184,"a","The same error budget across 12,663 values")
table(219,["Description","Target bytes","Shared inputs"],[
    ["Direct with graph option","4,562","69,332"],["Frozen H-ASA with fallback","4,305","69,332"],
    ["With the spectral family formula","3,913","69,332"]],[L,422,R],25)
paragraph(338,"All target values decoded within their limits. The unmodified H-ASA policies passed both validation and unseen tests on only 1 of 15 added tasks. The spectral family formula was supplied separately.",406,12)
panel(437,"b","Research request")
for t,p in zip((466,491,515),["OK, can you just expand the physics datasets? would that help compress as per the theory?","and the known breach is between QM and gravity, look specifically into that","the whole idea is that the unresolved is just the case if single axiomatic set is demanded"]):
    paragraph(t,p,t+19,12,grey)
source(581,"Laboratory sources    /    Cronenberg, Chou, Bothwell, Zheng and Takamoto, with links in the record","https://github.com/jutaipal/self-abstracting-networks/tree/rsgl-replicated-graph-injection/benchmarks/theory_of_almost_everything/across_physics/expansion")
source(608,"Stars    /    Parsons et al. (2017), Raddi et al. (2025)    /    Spectra    /    NIST ASD","https://github.com/jutaipal/self-abstracting-networks/blob/rsgl-replicated-graph-injection/benchmarks/theory_of_almost_everything/across_physics/expansion/sources.tsv")
source(636,"jutaipal/self-abstracting-networks    /    rsgl-replicated-graph-injection","https://github.com/jutaipal/self-abstracting-networks/tree/rsgl-replicated-graph-injection/benchmarks/theory_of_almost_everything/across_physics/expansion")
label(L,701,"SHA-256 prefixes    /    archive 3c2ea247f41d    /    sample f602e8d5c440",12,color=grey)
label(L,739,"OpenAI Codex (GPT-6)    /    Intel Xeon Platinum 8370C    /    CPU only",12,color=grey)
C.showPage()
C.save()
