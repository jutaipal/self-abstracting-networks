"""Optional editable figure of routing profiles. Requires Matplotlib."""
import csv
import numpy as np
import matplotlib.pyplot as plt

with open("local_weights.tsv") as f:
    tab=csv.reader(f,delimiter="\t")
    grid=np.array(next(tab)[3:],float)
    records=list(tab)

plt.rcParams.update({"font.family":"sans-serif",
    "font.sans-serif":["Liberation Sans","Arial","DejaVu Sans"],
    "svg.fonttype":"none","svg.hashsalt":"route","font.size":15,
    "axes.spines.right":False,"axes.spines.top":False,
    "axes.edgecolor":"#222222","text.color":"#222222",
    "xtick.color":"#222222","ytick.color":"#222222","axes.labelcolor":"#222222",
    "axes.linewidth":1.2})
fig,axs=plt.subplots(2,4,figsize=(15,5.2))
fig.subplots_adjust(top=.85,left=.11,right=.98,bottom=.21,hspace=.32,wspace=.30)
for j,(case,title) in enumerate([("shoulder","Keep the shoulder"),("polish","Move both"),("split","One feature splits"),("merge","Share a detector")]):
    for i,(colour,name) in enumerate([("#475E93","Strong"),("#007E78","Weak")]):
        ax=axs[i,j]
        block=np.array([r[3:] for r in records if r[0]==case and r[2]==str(i)],float)
        assert block.shape==(30,len(grid)) and (block.sum(1)>0).all()
        fractions=block/block.sum(axis=1,keepdims=True)
        ax.bar(grid,fractions.mean(0),width=.17,color=colour)
        ax.set(xlim=(-1.15,2.35),ylim=(0,1.02),yticks=[0,.5,1],xticks=[0,1,2])
        if i==0:
            ax.set_title("abcd"[j]+"  "+title,fontsize=17,fontweight="bold",loc="left",pad=14)
            ax.tick_params(labelbottom=False)
        if j==0:
            ax.text(-.29,.52,name,color=colour,ha="right",va="center",transform=ax.transAxes)
        else:
            ax.tick_params(labelleft=False)
fig.text(.54,.045,"Detector position",ha="center")
fig.savefig("routes.svg",metadata={"Date":None})
