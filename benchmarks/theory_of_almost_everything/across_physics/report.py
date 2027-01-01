"""Vector brief. Run here after the experiment or using the committed results."""
from pathlib import Path
import csv
import gzip
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import brief
from brief import start, panel, label, paragraph, table, bars, source, blue, teal, grey, ochre, L, R
from reportlab.pdfgen.canvas import Canvas
from edges import chunks

C=brief.C=Canvas("Across_Physics.pdf",pagesize=(612,840),invariant=1,pageCompression=1)
C.setTitle("The Theory of Almost Everything across physics")
C.setCreator("Self-abstracting networks")
C.setAuthor("OpenAI Codex, GPT-6")
root=Path("results")
with gzip.open(root/"predictions.tsv.gz","rt") as f:
    pred=[p for p in csv.DictReader(f,delimiter="\t") if p["suite"]!="development"]
with (root/"trees.tsv").open() as f:
    trees=list(csv.DictReader(f,delimiter="\t"))
def select(e="0.1",policy="hasa",null="0"):
    return [p for p in pred if p["policy"]==policy and p["e"]==e and p["null"]==null]
def passes(e,policy,null="0"):
    return sum(int(p["success"]) for p in select(e,policy,null))
def size(k):
    return (root/(k+".bin")).stat().st_size
assert size("combined")==3400 and size("design")==65866 and passes("0.1","hasa")==5
packets=list(chunks((root/"design.bin").read_bytes(),(root/"combined.bin").read_bytes()))
def way(p):
    k=13+6*p[12]
    if p[k]&32:
        assert p[12]==0
        return "Tree"
    return "Formula" if p[12] else "Direct"
start(1,"Physics    /    27 observational tasks","The Theory of Almost Everything",
      "How small a description can we give of measured physics? We tried a shared language of equations and graphs on 11,580 values. The hardest test was predicting data we had kept aside.")
for x,n,desc in [(L,"3,400 bytes","target archive"),(247,"65,866 bytes","shared inputs"),(426,"5 of 17","prediction passes")]:
    label(x,198,n,20,True,teal)
    label(x,220,desc,12)
panel(267,"a","Reconstructing every value at a fixed tolerance")
paragraph(294,"Each error had to stay within 10% of that task's training standard deviation. To meet this limit we also stored the part that the model could not explain.",337,12)
bars(369,[(name,size(k),c) for name,k,c in [
    ("Direct","direct",ochre),("H-ASA","hasa",blue),("Direct with tree","direct_graph",ochre),
    ("H-ASA with tree","hasa_graph",blue),("Cheaper per task","combined",teal)]],
    4000,lambda x:f"{x:,}",step=29,left=163)
paragraph(551,"The last three rows add an exploratory graph encoding. It reduced the direct baseline too. Against that stronger baseline the final saving was 250 bytes, or 6.8% of the target archive.",597,12)
panel(640,"b","What those bytes buy")
paragraph(668,"Of 3,400 bytes, 405 describe models, 324 frame the data and 2,671 encode residuals and their flags. With shared inputs included the saving falls to 0.36%. The decoder is common to both sides.",724,12.5)
paragraph(759,"A compact description of a measurement can still be a poor prediction of the next one.",778,12,blue)
C.showPage()

start(2,"Prediction    /    Frozen director","What passed on unseen observations?",
      "We trained the H-ASA director on ten tasks. Each new task supplied its own training observations. Both validation and test RMS errors had to be at most 0.10 in training standard deviations.")
panel(180,"a","Eleven additional tasks beyond atomic spectra")
pretty={"Thurber":"Electron mobility","Hahn1":"Copper expansion","Kirby2":"Microscopy calibration",
        "Eckerle4":"Optical transmittance","SPARC":"Galaxy rotation speeds","Pantheon":"Supernova distance moduli",
        "AME":"Nuclear binding energy","Planck":"Microwave background","CMS":"Dimuon spectra",
        "CO2":"Atmospheric CO2","Sunspots":"Annual sunspots"}
def score(p):
    return [pretty[p["name"]],p["n_test"],f'{float(p["validation"]):.3f}',f'{float(p["test"]):.3f}',"Yes" if int(p["success"]) else "No"]
table(213,["Task","Test count","Validation","Test","Both pass"],[score(p) for p in select() if p["suite"]=="new"],[L,290,395,476,R],23)
paragraph(510,"Ba II was the fifth pass, from the six spectra previously studied with a different language and absolute error limits. We kept rejected fallbacks in the error report.",557,12)
panel(593,"b","Passes among all 17 evaluation tasks")
table(627,["Limit","Formula","Graph","Hybrid","H-ASA","Sign control"],
      [[e,*[passes(e,k) for k in ("formula","graph","hybrid","hasa")],passes(e,"hasa","1")]
       for e in ("0.03","0.1","0.3")],[L,187,268,351,445,R],23)
paragraph(740,"At 0.10, H-ASA tied the fixed formula. The sign control refitted each model after disturbing whole groups. Its failure is a check against chance structure.",774,12,grey)
C.showPage()

start(3,"Coding    /    Graphs and equations","Where did graph structure help?",
      "The graph connects each point to the nearest earlier point in the input coordinates. Saving the change along an edge sometimes took fewer bytes than storing the residual itself.")
panel(177,"a","What survived the size comparison")
table(209,["Stored representation","Tasks","Values","Bytes"],
      [[k,len(part),f'{sum(len(x) for x,p in part):,}',f'{sum(len(p) for x,p in part):,}']
       for k in ("Formula","Tree","Direct") for part in [[(x,p) for name,x,p in packets if way(p)==k]]],
      [L,344,451,R],25)
paragraph(332,"Eight tasks kept fitted formulas. Eleven used the new tree. No task kept both at this tolerance. Direct storage also allows first differences along the original row order.",386,12)
panel(424,"b","Four examples of the choice, in bytes")
data={}
for r in trees:
    data[r["task"],r["policy"]]=[int(r["original"]),int(r["chosen"])]
table(459,["Task","Direct","H-ASA","Direct + tree","Final"],
      [[pretty[n],data[n,"direct"][0],data[n,"hasa"][0],data[n,"direct"][1],min(data[n,"direct"][1],data[n,"hasa"][1])]
       for n in ("SPARC","AME","Pantheon","CO2")],[L,284,365,485,R],24)
paragraph(599,"Galaxy measurements benefited more from the tree than from the fitted equation. Binding energy saved another 111 bytes with a formula, accounting for 44% of the final 250-byte advantage.",650,12)
paragraph(699,"The director picked from a supplied library. At the original coding stage formula-only matched its 3,482 bytes. Searching all emitted models saved one more byte. These data do not establish that two languages are necessary.",763,12,blue)
C.showPage()

start(4,"Scope    /    Reproducibility","What remains outside the code?",
      "The archive covers selected targets, including processed quantities and binned spectra. Inputs, task definitions and the decoder are shared. It cannot establish a universal shortest description of physics.")
panel(181,"a","What was held out")
paragraph(207,"We separated entire galaxies, elements, collision runs, repeated settings and multiplets. We used contiguous future periods for the two time series. Measurements still share instruments, calibrations and data processing. A chosen tolerance need not match measurement uncertainty.",278,12)
panel(317,"b","How to check the result")
paragraph(344,"The archive includes the decoder, split manifest, all candidate validation errors, selected packets and checksums. Rebuilding from both the sources and the stored inputs reproduced the results. The tree comparison came after seeing the first results.",407,12)
source(448,"Code and data    /    jutaipal/self-abstracting-networks    /    rsgl-replicated-graph-injection","https://github.com/jutaipal/self-abstracting-networks/tree/rsgl-replicated-graph-injection/benchmarks/theory_of_almost_everything/across_physics")
source(476,"Measurement sources    /    NIST ASD and StRD, SPARC, Pantheon+, AME2020, Planck,","https://github.com/jutaipal/self-abstracting-networks/blob/rsgl-replicated-graph-injection/benchmarks/theory_of_almost_everything/across_physics/README.md")
source(494,"CMS, NOAA and R sunspot data    /    links, credits and filters in the research record","https://github.com/jutaipal/self-abstracting-networks/blob/rsgl-replicated-graph-injection/benchmarks/theory_of_almost_everything/across_physics/README.md")
panel(545,"c","Research request")
paragraph(574,"but run on broad observational set across physics, like the other threads, compress it all to math and graph using H-ASA. can we do?",624,12,grey)
paragraph(644,"fun, call it the theory of almost everything",680,12,grey)
label(L,719,"SHA-256 prefixes    /    combined 834a96cd9c70    /    design f71a29ee65fa",12,color=grey)
label(L,753,"OpenAI Codex (GPT-6)    /    Intel Xeon Platinum 8370C    /    CPU only",12,color=grey)
C.showPage()
C.save()
