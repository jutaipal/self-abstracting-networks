"""Fresh paired checks after replay.py. Run as a script from the repo root."""
import numpy as np

from san.hasa import MissionSpec, PillarProposal, StableRelease, Tier0Gatekeeper
from replay import DAYS, TAIL, aggregate, metrics, releasing, rng, write_table


def scale(seed):
    yield from releasing(seed)
    for r in releasing(seed, bounded=True):
        if r["arm"] == "stable":
            yield {**r, "arm": "bounded"}


def candidates(seed):
    # In development the extra covariate w is present. Its coefficient
    # steadily improves. A second small coefficient alternates.
    def draw(stream):
        gen = rng(seed, stream)
        x, z, w = gen.choice([-1., 1.], (3, 512))
        y = .6*x + .78*w + gen.uniform(-.01, .01, 512)
        return y, lambda i: .6*x + .06*i*w + .03*(i % 2)*z

    ys, ps = draw(100)
    yc, pc = draw(101)
    gate = Tier0Gatekeeper(MissionSpec("wiggle", "MAE", catastrophic_threshold=2*TAIL),
                           yc, y_screen=ys)
    return [gate.evaluate_and_gate(
        PillarProposal(str(i), "2A_symbolic_asa", ps(i), pc(i), n_params=3), cycle_idx=i
    ) for i in range(1, 13)]


def jitter(seed):
    events = candidates(seed)
    n, target = 64, .0505625
    for case in ("stationary", "changed_day7"):
        def truth(t):
            return int(case == "changed_day7" and t >= 7)

        policies = ("tier0", "point", "stable", "bounded", "frozen")
        live = dict.fromkeys(policies, "0")
        paths = {a: ["0"] for a in policies}
        guards = {a: StableRelease("0", target=target, catastrophic=TAIL)
                  for a in ("stable", "bounded")}
        for t, ev in enumerate(events, 1):
            if ev.accepted:
                k = ev.proposal_name
                live["tier0"] = k
                for arm, g in guards.items():
                    # On deployment support w=0. A .03 change in the z
                    # coefficient changes absolute error/2 by at most .015.
                    g.begin(ev, against=g.live, paired_bound=.015000000001 if arm == "bounded" else 1.)
                gen = rng(seed, t+200)
                z = gen.choice([-1., 1.], n)
                eps = gen.uniform(-.2, .2, n)

                def loss(idx):
                    return np.abs(eps + .03*(truth(t) - int(idx) % 2)*z)/2

                new, old = loss(k), loss(live["point"])
                if new.mean() < old.mean() and np.mean(new >= TAIL) <= np.mean(old >= TAIL):
                    live["point"] = k
                for arm, g in guards.items():
                    g.review(candidate=k, against=g.live, group_ids=[f"{t}-{j}" for j in range(n)],
                             incumbent_loss=loss(g.live), candidate_loss=new)
                    live[arm] = g.live
                    g.close()
            for arm in policies:
                paths[arm].append(live[arm])

        # Exact independent population scoring after decisions. For
        # U uniform [-h,h], E|U+d|/2 = h/4 + d^2/(4h) for |d|<=h.
        accepted = sum(int(ev.accepted) for ev in events)
        for arm, path in paths.items():
            points = [(t, .05 + (.03*(truth(t) - int(k) % 2))**2/.8)
                      for t, k in enumerate(path)]
            yield dict(seed=seed, case=case, arm=arm, **metrics(points, target),
                       choices="|".join(path),
                       releases=sum(a != b for a, b in zip(path, path[1:])),
                       accepted=accepted, audit_groups=0 if arm in ("tier0", "frozen") else n*accepted,
                       tail_days=.25*DAYS, terminal_tail=.25, decisions="")


def main():
    summary = []
    for name, run in (("scale", scale), ("jitter", jitter)):
        rows = [record for seed in range(79001, 79017) for record in run(seed)]
        write_table(name + ".csv", rows)
        summary.extend(aggregate(name, rows))
    write_table("followup.tsv", summary, "\t")


if __name__ == "__main__":
    main()
