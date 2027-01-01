"""Compare sign tails to enumeration and slope costs to direct constrained OLS."""
from controls import simulate
from iron import catalog,transfers
from transfer import panels
from san.hasa.crossed_response import decide_matched
from verify import check_tails, check_costs


def main():
    print("Sign tails",check_tails())
    reg,frames = catalog()
    checked = 0
    for i,keys in enumerate(transfers(reg,frames)):
        p = panels([frames[k] for k in keys],"concurrent")
        for key in ("source","detector","both","common"):
            for amp in (.55,.15):
                q = simulate(p,key,amp,83100+i*100)
                _,detail,_ = decide_matched(*q[:3])
                check_costs(q,detail)
                checked += 4
    assert checked==96
    print("Cost checks",checked)


if __name__=="__main__":
    main()
