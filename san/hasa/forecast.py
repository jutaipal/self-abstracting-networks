"""H-ASA Tier 0 for squared-error conditional means.

The ordinary effect-fidelity gate remains available for other scientific tasks.
A low conditional spread can only be accepted with evidence on unused blocks.
"""
from copy import copy
from dataclasses import replace
import numpy as np
from .gates import Tier0Gatekeeper

_SUPPRESSION = "variant_effect_suppression"
_SIGN = "negative_effect_overoptimism"


def forecast_evidence(y, p, ref_errors, screen, pred_screen, ref_screen, selection_bits):
    """Paired loss sign randomization, conditional on independent symmetric block gains.

    16 contiguous blocks are a diagnostic for time series. Serial dependence across
    them invalidates exactness. Freeze the proposal before seeing these outcomes.
    """
    result = dict(passed=False)
    if screen is None or pred_screen is None or ref_screen is None:
        return result
    y,p,e,s,ps,rs = (np.asarray(v,float).ravel() for v in
                     (y,p,ref_errors,screen,pred_screen,ref_screen))
    if (len(y)<32 or not len(s) or y.shape!=p.shape or y.shape!=e.shape or
        s.shape!=ps.shape or s.shape!=rs.shape or
        not all(np.isfinite(v).all() for v in (y,p,e,s,ps,rs))):
        return result
    delta = e**2-(y-p)**2
    sg = float(np.mean((s-rs)**2-(s-ps)**2))
    spread = p-p.mean()
    variance = spread @ spread
    if variance<=0:
        return result
    slope = float(spread @ (y-y.mean())/variance)
    halves = [float(a.mean()) for a in np.array_split(delta,2)]
    # Under observation noise, a calibrated negative forecast need not predict
    # the sign of every negative outcome. Check BOTH forecast directions.
    sides = []
    for mask in (p<0,p>0):
        if mask.sum()<16:
            return result
        sides.append(dict(n=int(mask.sum()),observed=float(y[mask].mean()),
                          predicted=float(p[mask].mean()),gain=float(delta[mask].mean())))
    directional = all(a["observed"]*a["predicted"]>0 and a["gain"]>0 for a in sides)
    sums = np.array([a.sum() for a in np.array_split(delta,16)])
    null = np.zeros(1)
    for value in sums:
        null = np.concatenate((null-value,null+value))
    # Include ties and the observed sign assignment, even at floating precision.
    threshold = sums.sum()-1.e-12*np.sum(np.abs(sums))
    probability = float(np.mean(null>=threshold))
    cutoff = 2.0**(-selection_bits)
    return dict(passed=bool(0.5<=slope<=1.5 and sg>0 and min(halves)>0 and
                            directional and 0<probability<=cutoff),slope=slope,halves=halves,sides=sides,
                screen_gain=sg,p_sign=probability,limit=cutoff)


class ForecastGatekeeper(Tier0Gatekeeper):
    """Explicit conditional-mean policy. No broad change to variant-effect tasks."""

    def evaluate_and_gate(self, proposal, *, cycle_idx, require_beat_champion=True, X_confirm=None):
        kwargs = dict(cycle_idx=cycle_idx,require_beat_champion=require_beat_champion,
                      X_confirm=X_confirm)
        if self.mission.primary_metric!="mse" or self.groups_confirm is not None:
            return super().evaluate_and_gate(proposal,**kwargs)

        # Stage the ordinary decision, isolating all mutable event logs. Counters
        # and champion/shadow references change only once in the live gate.
        stage = copy(self)
        stage.history,stage.active_doubt_events = [],[]
        verdict = Tier0Gatekeeper.evaluate_and_gate(stage,proposal,**kwargs)
        evidence = None
        if (_SUPPRESSION in verdict.overfit_flags and set(verdict.overfit_flags)<={_SUPPRESSION,_SIGN}
            and _SIGN not in self.mission.hard_block_flags and not verdict.accepted and
            verdict.net_mdl_gain_bits>0 and len(verdict.rejection_reasons)==1 and
            verdict.rejection_reasons[0].startswith(("overfit_hard_block(","overfit_flag_cap("))):
            champ = self.champion_proposal if require_beat_champion else None
            baseline = (np.full_like(self.y_screen,self.y_screen.mean())
                        if self.y_screen is not None else None)
            evidence = forecast_evidence(
                self.y_confirm,proposal.pred_confirm,
                self._champion_errors if require_beat_champion else self._baseline_errors,
                self.y_screen,proposal.pred_screen,
                champ.pred_screen if champ is not None else baseline,
                verdict.kraft_selection_bits)
        if evidence is not None and evidence["passed"]:
            # The spread flag and its noisy sign diagnostic remain in the report.
            flags=verdict.overfit_flags.copy()
            # Reuse upstream scoring, shadow accounting and all remaining gates.
            stage=copy(self)
            stage.history,stage.active_doubt_events=[],[]
            stage.mission=replace(self.mission,
                hard_block_flags=tuple(f for f in self.mission.hard_block_flags if f!=_SUPPRESSION),
                max_overfit_flags=len(flags))
            verdict=Tier0Gatekeeper.evaluate_and_gate(stage,proposal,**kwargs)
            if verdict.overfit_flags!=flags:
                raise RuntimeError("Non-reproducible proposal evaluation")
        if evidence is not None:
            verdict.overfit_report["forecast_evidence"]=evidence
        self.history.extend(stage.history)
        self.active_doubt_events.extend(stage.active_doubt_events)
        # Publish scalar counters and replacement references only, never a
        # reduced MissionSpec. The unmodified gate appends to the two lists above.
        for name,value in vars(stage).items():
            if name not in ("history","active_doubt_events","mission"):
                setattr(self,name,value)
        return verdict
