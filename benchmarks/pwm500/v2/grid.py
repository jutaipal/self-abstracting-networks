"""Factorial exposure-by-effect panel. No benchmark truth enters training.

PowerPanel samples insertion frequency as rank**-1.35 and effect size as a
120->1 geometric decay, independently.  That spreads motifs unevenly over the
(exposure, effect) plane: several cells hold under 40 motifs and the
well-exposed strong corner is empty, so the detection frontier is resolved only
in the middle.

GridPanel places motifs deliberately on a 5x5 grid of target insertion count by
effect size, with an equal number per cell, to resolve the frontier everywhere.
It buys that resolution by discarding the power-law frequency distribution, so
it is a diagnostic instrument, not a more realistic benchmark.

Pair interaction effects keep PowerPanel's count of 96 but may reuse a motif,
since the grid's weak class is smaller than 96 disjoint pairs would require.

Insertion counts are accumulated over all n sequences, 8 per sequence on
average, so the budget is 8*n.  Rates are normalised so that realised counts
equal the targets exactly at REFERENCE_N; at another n they scale by
n / REFERENCE_N.  Decoys absorb whatever the actives leave, which is most of
the budget: they carry zero weight and exist to measure specificity.
"""
import numpy as np

from data import M, Panel

REFERENCE_N = 16384
SLOTS_PER_SEQUENCE = 8          # L//W = 16 bins, each occupied with probability .5
AMPLITUDES = (1.0, 2.0, 4.0, 8.0, 16.0)
TARGET_COUNTS = (3, 10, 30, 100, 300)
PER_CELL = 17                   # 5 * 5 * 17 = 425 active, 203 decoys
STRONG_AT = 4.0                 # kind 2 iff amplitude >= 4, as in PowerPanel
RARE_COUNTS = (3, 10)
COMMON_COUNTS = (100, 300)


class GridPanel(Panel):
    def __init__(self, path, seed, mode='independent'):
        super().__init__(path, seed)
        if mode != 'independent':
            raise ValueError(f'GridPanel has no coupled modes: {mode}')
        rng = self.rng(806)
        n_active = len(AMPLITUDES) * len(TARGET_COUNTS) * PER_CELL
        # Draw from the motifs Panel already gave weights and a role to: a motif
        # outside that set has all-zero weights, and the np.sign rescale below
        # would leave it silent.
        eligible = np.where(self.kind > 0)[0]
        if n_active > len(eligible):
            raise ValueError(f'{n_active} active motifs exceeds the {len(eligible)} '
                             'that Panel made active')
        active = rng.permutation(eligible)[:n_active]
        decoys = np.setdiff1d(np.arange(M), active)

        amp = np.repeat([a for a in AMPLITUDES for _ in TARGET_COUNTS], PER_CELL)
        target = np.repeat([c for _ in AMPLITUDES for c in TARGET_COUNTS], PER_CELL)

        # Rates: actives at their targets, decoys sharing the rest of the budget.
        budget = SLOTS_PER_SEQUENCE * REFERENCE_N
        spent = float(target.sum())
        if spent > budget:
            raise ValueError(f'grid needs {spent:.0f} insertions of {budget}')
        units = np.zeros(M)
        units[active] = target
        units[decoys] = (budget - spent) / len(decoys)
        self.rate = units / units.sum()

        # Effect sizes: rescale in place, so the role mask set by Panel survives
        # (np.sign leaves the contexts this motif does not act in at zero).
        self.kind = np.zeros(M, int)
        self.kind[active] = np.where(amp >= STRONG_AT, 2, 1)
        self.weights[decoys] = 0.0
        self.roles[decoys] = 'decoy'
        self.weights[active] = np.sign(self.weights[active]) * amp[:, None]
        silent = active[~(self.weights[active] != 0).any(1)]
        if len(silent):
            raise ValueError(f'{len(silent)} active motifs have no active context')

        self.target_count = np.zeros(M, int)
        self.target_count[active] = target
        self.amplitude = np.zeros(M, np.float32)
        self.amplitude[active] = amp
        self.rare = np.isin(self.target_count, RARE_COUNTS)
        self.common = np.isin(self.target_count, COMMON_COUNTS)
        self.groups = {f'{r}_{a}': mask & (self.kind == k)
                       for r, mask in [('rare', self.rare), ('common', self.common)]
                       for a, k in [('strong', 2), ('weak', 1)]}
        if not all(mask.any() for mask in self.groups.values()):
            raise ValueError('Empty frequency by effect cell')
        # Pair effects among this panel's weak actives, as Panel does for its own.
        # The grid has 170 weak motifs, fewer than the 192 distinct ones that 96
        # all-distinct pairs would need, so a motif may appear in more than one
        # pair - which is what Panel's own comment describes, though its code
        # draws them all distinct from a larger weak pool.
        weak = active[self.kind[active] == 1]
        self.pairs = np.array([rng.choice(weak, size=2, replace=False)
                               for _ in range(96)])
        self.inter = rng.choice([-3.0, 3.0], (96, len(self.weights[0]))).astype(np.float32)
        self.mode = mode
