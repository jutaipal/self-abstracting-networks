"""Fixed panel for the fresh Linux evaluation."""
from experiment import PILOT, Setting
from predictive import MODES, WARM

ARMS = MODES+WARM


def grid():
    panel = list(PILOT)
    seen = {(p.n,p.ratio,p.rho,p.tau) for p in panel[:5]}
    for n in (256,512,1024,2048,4096):
        for rho in (.9,.97):
            for ratio in (4,48,120):
                if (n,ratio,rho,1.65) not in seen:
                    panel.append(Setting(f"rare_{n}_{ratio}_{rho}",n=n,ratio=ratio,rho=rho,tau=1.65))
    panel.extend([Setting("middle",tau=1.35),Setting("accurate",error=0),
                  Setting("separated",rho=.35),Setting("null_rare",tau=1.65,null=True),
                  Setting("permuted_edge",tau=1.65,rho=.97,ratio=120,permute=True)])
    return tuple(panel)


SEARCH = grid()
