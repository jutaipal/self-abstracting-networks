"""Regenerate the preliminary comparison from IRON without a panel cache."""
from balance import score
from controls import simulate
from iron import catalog,transfers
from pilot import interval
from transfer import panels


def main():
    reg,frames = catalog()
    keys, = [k for k in transfers(reg,frames) if k[0][0]=="ISCA"]
    p = panels([frames[k] for k in keys],"concurrent")
    with open("exploration.tsv","w") as dst:
        print("seed","separation","balanced_p",sep="\t",file=dst)
        for seed in range(83300,83332):
            z = simulate(p,"source",.55,seed)
            a,b = [interval([(x[(s==i)&(d==0)], y[(s==i)&(d==0)]) for s,d,x,y in z[:3]]) for i in (0,1)]
            print(seed,max(a[0]-b[1],b[0]-a[1]),score(z),sep="\t",file=dst)


if __name__=="__main__":
    main()
