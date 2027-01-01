"""Prefer the repeatable track with broad coverage, without a syllable count."""
import numpy as np
from .resonance import rebounds
from .timing import locate, features, evaluate


def detect(feat):
    def cost(pair):
        peaks, period = pair
        if len(peaks)<2:
            return np.inf
        errors = np.diff(peaks)/period-1
        # Penalise skipped pulses and implausibly long unused heads or tails.
        missed = max(0, peaks[0]/period-.85) + max(0,(len(feat[0])-peaks[-1])/period-1.25)
        return np.mean(abs(errors)) + .25*missed
    candidates = [locate(feat), rebounds(feat)]
    chosen = int(cost(candidates[1]) < cost(candidates[0]))
    return *candidates[chosen], chosen


if __name__ == '__main__':
    import sys, json
    from pathlib import Path
    from .bank import load
    items, audio = load(Path(sys.argv[1]))
    output = []
    for item, x in zip(items, audio):
        peaks, gap, chosen = detect(features(x))
        output.append(dict(period=gap, choice=chosen, **evaluate(peaks,item['marks'])))
    print(json.dumps(output, indent=2))
