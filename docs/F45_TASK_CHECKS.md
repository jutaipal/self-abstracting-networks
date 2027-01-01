# F45 checks for task distinctions

The [reasoning helper extension](https://github.com/jutaipal/reasoning_helper/tree/ace3d40be9ff358c473d6fb1d9c1eb1ce773cb7d) formalises exact sufficiency and the limits of a finite challenge set. API since [H-ASA](https://github.com/jutaipal/self-abstracting-networks/commit/d21531975657b8e5f82e84c2da8dc174b964058a) and [urH-ASA](https://github.com/jutaipal/self-abstracting-networks/commit/81838441afd67e444c9aecd86d12cc8b1def4a89). See the [voice study](https://github.com/jutaipal/self-abstracting-networks/tree/urHASA/benchmarks/urhasa/voice/multisinger/f45). F45-01 records the prior gap.

An instrument can omit a relevant observation, a representation can collapse it, or a decision can ignore it. Determine the earliest equality. A decoder using the same input alone cannot separate a collapsed pair. Changing the decision can help only if the distinction survives. Intentional invariance to irrelevant changes is useful.

```python
import numpy as np
from san.hasa import Contrast, audit_contrasts, f45_check, sequence_probes
from san.advisers.reasoning_helper import ReasoningHelperAdviser

x = np.arange(16.)
probes = list(sequence_probes(x))
audit = audit_contrasts(probes, lambda x: x, np.sum,
                        required=[p.name for p in probes])
assert any(p.outcome == "readout" for p in audit.failed)
assert "F45" in ReasoningHelperAdviser().audit_context({"f45": audit}).triggered_failure_modes
```

The generated edits are sensitivity challenges. Review deliberately conserved quantities and match negative controls before using any as vetoes. For a real gate, predeclare critical names independently of what the evaluator manages to provide. Compare the decoded live state to an independently checked reference. Include side information in the observation. Numeric arrays must be finite. Require fixed readout coordinates, comparable units, deterministic callbacks and an absolute tolerance set before evaluation. Integer classes use tolerance zero.

```python
from san.hasa import backtrack_perceptual

def guarded(raw, packets, restore, listener, reference, decode, feature, decision):
    def report(live):
        # This example requires the output decision to stay the same.
        return audit_contrasts(
            [Contrast("retention", reference, decode(live), change=False)],
            feature, decision, required=["retention"])
    return backtrack_perceptual(raw, packets, restore=restore, listen=listener,
                                invariants={"F45": f45_check(report)})
```

The guard refuses a failed or missing required probe even if another score improves. No fallback is certified by this function. Validate the original separately. An empty or incomplete report cannot authorise a reduction. A diagnostic adviser message alone is advisory. Supply the guard to enforce the decision. Existing callers without F45 evidence retain their previous behaviour. A passed audit is restricted to the named probes.

Tests use `nohup python -m unittest discover -s tests -p 'test_f45.py'` and `nohup python -m unittest discover -s tests -p 'test_perceptual.py'`. Both branches passed 5 and 3 tests respectively. No pytest dependency is needed for these suites.
