"""Replay every legacy decision and record which checks rejected it."""
from pathlib import Path
import csv
import numpy as np
from controls import simulate
from iron import catalog, transfers
from transfer import panels, decide
from san.hasa.forecast import ForecastGatekeeper


class Trace(ForecastGatekeeper):
    events = []

    def evaluate_and_gate(self, proposal, **kwargs):
        ev = super().evaluate_and_gate(proposal, **kwargs)
        e = ev.overfit_report.get("forecast_evidence", {})
        if ev.accepted:
            reason = "pass"
        elif ev.net_mdl_gain_bits <= 0:
            reason = "MDL"
        elif "p_sign" not in e:
            reason = "other_veto"
        else:
            bad = []
            if not .5 <= e["slope"] <= 1.5:
                bad.append("scale")
            if e["screen_gain"] <= 0:
                bad.append("screen")
            if min(e["halves"]) <= 0:
                bad.append("half")
            if not all(v["observed"]*v["predicted"]>0 and v["gain"]>0 for v in e["sides"]):
                bad.append("sign")
            if e["p_sign"] > e["limit"]:
                bad.append("blocks")
            assert bad
            reason = "+".join(bad)
        Trace.events.append((ev.proposal_name, reason, e.get("p_sign",""),
                             "|".join(ev.overfit_flags) if reason=="other_veto" else ""))
        return ev


def main():
    old = Path(__file__).resolve().parents[1]/"controls.tsv"
    with old.open() as src:
        cases = list(csv.DictReader(src, delimiter="\t"))
    reg, frames = catalog()
    with open("trace.tsv","w") as out:
        print("site","seed","truth","amp","family","active","reason","block_p","other_flags",
              sep="\t", file=out)
        for keys in transfers(reg, frames):
            name = keys[0][0]
            parts = panels([frames[k] for k in keys], "concurrent")
            for c in cases:
                if c["site"] != name:
                    continue
                data = simulate(parts,c["truth"],float(c["amplitude"]),int(c["seed"]))
                Trace.events.clear()
                call,detail,_ = decide(*data[:3],2,gate_type=Trace)
                assert call == c["call"] and len(Trace.events)==2
                for family,reason,p,flags in Trace.events:
                    bits = c["site_bits" if family=="source" else "serial_bits"]
                    np.testing.assert_allclose(detail[family][1],float(bits),atol=1e-9)
                    active = int(c["truth"] in (family,"both"))
                    print(name,c["seed"],c["truth"],c["amplitude"],family,active,reason,p,flags,
                          sep="\t", file=out)
            out.flush()
            print(name,flush=True)


if __name__=="__main__":
    main()
