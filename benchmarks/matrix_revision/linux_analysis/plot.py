"""Editable figure from the archived Linux sweep tables."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent
net = pd.read_csv(root/"net.tsv",sep="\t")
hard = net.query("rho == .97 and tau == 1.65 and ratio == 120")
ink, teal, slate, gold = "#222222", "#087C74", "#485F83", "#9C6616"
plt.rcParams.update({"font.family":"Liberation Sans","font.size":14,"svg.fonttype":"none",
                     "svg.hashsalt":"linuxfog","text.color":ink,"axes.edgecolor":ink,
                     "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":1.3})
fig, (a,b) = plt.subplots(1,2,figsize=(12,4.3))
fig.subplots_adjust(left=.055,right=.96,wspace=.28,bottom=.245,top=.76)
for ax,title,unit in [(a,"a   Positive mean skill across the grid","Conditions out of 72"),
                      (b,"b   Rare effects at 120:1, ρ = 0.97","Seeds out of 60 with positive skill")]:
    ax.text(-.07,1.29,title,transform=ax.transAxes,fontsize=17,weight="bold")
    ax.text(-.07,1.1,unit,transform=ax.transAxes)
    ax.tick_params(length=5,width=1.2,pad=7)
names = ["all_joint","expand_gate","soft_gate"]
labels = ["Joint","Staged with\ninhibition","Staged with\ninhibition and\nshrinkage"]
colors = [slate,gold,teal]
for i,(m,c) in enumerate(zip(names,colors)):
    g = net[net["mode"]==m]
    total = (g["mean"]>0).sum()
    a.bar(i,total,width=.63,color=c)
    a.text(i,total+1,str(total),ha="center",va="bottom",color=c)
a.set(ylim=(0,74),yticks=[0,36,72],xlim=(-.52,2.67))
a.set_xticks(range(3),labels)
for i in [0,1,2]:
    m,c = names[i],colors[i]
    v = hard[hard["mode"]==m].sort_values("n").positive.to_numpy()
    b.plot(range(3),v,marker=["s","^","o"][i],color=c,lw=2.6,ms=8)
    b.text([.64,.70,.04][i],[5,24,52][i],["Joint","Staged with\ninhibition","Staged with inhibition\nand shrinkage"][i],color=c,va="center")
b.set(ylim=(-2,62),yticks=[0,30,60],xlim=(-.07,2.07),xlabel="Fitting examples")
b.set_xticks(range(3),["256","1,024","4,096"])
fig.savefig(root/"fog.svg",metadata={"Date":None})
