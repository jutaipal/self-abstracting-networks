"""Probe the ambiguity of graph programs on the original 5A split. No model tuning."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np


def pinned(name, checksum):
    raw = Path(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Use the pinned {name} (see replay.sh)")
    return raw.decode()


def setup():
    src = pinned("go_task.py", "6a33b586c7e9f8e85cf4f1d94703e381d02e55cbb45d8225aef8f84f8aa3a224")
    # Isolate the exact task 5A builder. Omit unrelated 5B game rollouts, replace
    # the data container with a namespace. Keep the original oracle and split.
    src = src.replace("from .harness import DomainTask",
                      "from types import SimpleNamespace as DomainTask")
    src = src[:src.index("    # Task 5B:")] + "    return tasks\n"
    env = {}
    exec(compile(src, "go_task.py", "exec"), env)
    pinned("graph_primitives.py", "65f1ee334e7f39144732165e6d315d063dc3d878e8625bd92128f42ee5cf9ca7")
    import graph_primitives as gp
    return env["build_go_tasks"](seed=2026)[0], env, gp


def programs(x, root):
    """Compile a finite library from state predicates, adjacency, union and reduction."""
    i = np.arange(25)
    d = abs(i[:,None]//5 - i//5) + abs(i[:,None]%5 - i%5)
    adj = (d == 1).astype(np.int8)
    reach = np.broadcast_to(i == root, x.shape)
    same = x == x[:, [root]]
    pred = {}
    for name,mask in (("same",same), ("other",~same), ("any",True)):
        reached = reach.copy()
        for k in range(25):
            nbr = (reached @ adj) > 0
            nxt = reached | (mask & nbr)
            closed = np.array_equal(nxt,reached)
            at = ([str(k)] if k <= 2 else []) + (["closure"] if closed else [])
            for depth in at:
                shell = nbr & ~reached
                counts = dict(size=reached.sum(1), boundary=shell.sum(1))
                for state in [-1,0,1]:
                    counts[str(state)] = (shell & (x==state)).sum(1)
                for read,v in counts.items():
                    key = f"{name}/{depth}/{read}"
                    pred[key] = v.astype(float)
                    pred[key+"/scaled"] = v * (adj[root].sum()/4.)
            if closed and k >= 2:
                break
            reached = nxt
    return pred


def choose_query(fits):
    """Minimize the largest group of indistinguishable programs, then stone count."""
    probes = []
    for k in range(1,6):
        for r in (0,2):
            for c in range(6-k):
                board = np.zeros((5,5),dtype=np.int8)
                board[r,c:c+k] = 1
                root = 5*r+c
                q = programs(board.reshape(1,25),root)
                guesses = {name:float(q[name][0]) for name in fits}
                worst = int(np.unique(list(guesses.values()),return_counts=True)[1].max())
                probes.append(((worst,k,r,c),board,guesses))
    cost,board,guesses = min(probes,key=lambda t:t[0])
    return cost,board,guesses,len(probes)


def probe(task, env, gp):
    # Freeze the version space on train data. No holdout row used to design a query.
    train = programs(task.X_train,12)
    fits = [name for name,v in train.items() if np.array_equal(v,task.y_train)]
    assert len(train) == 120
    assert len(fits) == 4 and "same/closure/0" in fits
    (worst,k,r,c),board,guesses,nq = choose_query(fits)
    assert (worst,k,r,c) == (1,4,0,0)
    truth = len(env["_group_and_liberties"](board,r,c)[1])
    chosen = [k for k,v in guesses.items() if v==truth]
    assert len(chosen) == 1
    # Counterfactual task with a genuinely capped walk would give a different answer.
    capped = [k for k,v in guesses.items() if v==guesses["same/2/0"]]
    assert capped == ["same/2/0"]
    print("Surviving hypotheses and query outputs",guesses,"truth",truth)
    stats = {}
    keys = set()
    with open("go_rows.csv","w",newline="") as f:
        log = csv.writer(f,lineterminator="\n")
        log.writerow(["split","board","truth","primitive"]+fits)
        for split in ("train","val","test_id","test_ood"):
            x = getattr(task,"X_"+split)
            y = getattr(task,"y_"+split)
            pred = programs(x,12)
            for row,b in enumerate(x.astype(np.int8)):
                key = env["_d4_canonical_key"](b.reshape(5,5))
                assert key not in keys
                keys.add(key)
                assert key != env["_d4_canonical_key"](board)
                states,adj = gp.grid_to_graph(b.reshape(5,5))
                v,names,_ = gp.extract_seed_walk_features(states,adj,12)
                direct = v[names.index("walk_boundary_state_0")]
                assert direct == y[row]
                log.writerow([split,"".join("W.B"[int(t)+1] for t in b),int(y[row]),int(direct)]
                             +[int(pred[k][row]) for k in fits])
            stats[split] = {}
            for name in fits:
                e = pred[name]-y
                stats[split][name] = dict(n=len(e), wrong=int((e!=0).sum()),
                                         rmse=round(float(np.mean(e**2)**.5),6),
                                         bad_2=int((abs(e)>=2).sum()))
            print(split,stats[split]["same/2/0"],stats[split]["same/closure/0"])
            assert stats[split][chosen[0]]["wrong"] == 0
    result = dict(seed=2026, programs=len(train), exact_train=fits,
                  query_count=nq, worst_survivors=worst,
                  forcing_input="BBBB. then four empty rows, top left seed",
                  predictions=guesses, label=truth, retained=chosen, capped_control=capped,
                  metadata=task.metadata, results=stats)
    Path("go_probe.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    probe(*setup())
