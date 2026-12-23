"""Optional vector plot of all 30 trajectories per method."""
import gzip
import json
import numpy as np
import matplotlib.pyplot as plt

with gzip.open("inhibition_paths.jsonl.gz","rt") as f:
    rows=[r for r in map(json.loads,f) if r["case"]=="equal"]
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Liberation Sans","Arial","DejaVu Sans"],
                     "font.size":15,"text.color":"#222222","axes.edgecolor":"#222222",
                     "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none",
                     "svg.hashsalt":"shoulder-inhibition"})
fig,axes=plt.subplots(1,3,figsize=(13.2,4.3),sharey=True)
fig.subplots_adjust(left=.14,right=.98,top=.81,bottom=.22,wspace=.16)
for ax,mode,title,col in zip(axes,("scalar","cosine","gated"),
        ("a  Uniform damping","b  Cosine penalty","c  Learned inhibition"),
        ("#455D89","#AD7028","#187C78")):
    group=[r for r in rows if r["mode"]==mode]
    w=np.array([r["w"] for r in group])[:,:,1]
    assert w.shape==(30,9)
    ax.plot(w.T,color=col,lw=.9,alpha=.47)
    ax.plot(np.median(w,axis=0),color=col,lw=2.7)
    ax.set_title(title,loc="left",fontweight="bold",fontsize=17,pad=14)
    ax.set(xlim=(0,8),xticks=[0,4,8],yticks=[-3,1,4])
    ax.tick_params(axis="both",colors="#222222",direction="out")
fig.text(.01,.53,"Weak feature\nposition",ha="left",va="center")
fig.text(.56,.045,"Update",ha="center")
fig.savefig("inhibition.svg",metadata={"Date":None})
