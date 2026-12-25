"""Factorial exposure-by-effect panel. No benchmark truth enters training.

PowerPanel samples insertion frequency as rank**-1.35 and effect size as a
120->1 geometric decay, independently.  That spreads motifs unevenly over the
(exposure, effect) plane: several cells hold under 40 motifs and the
well-exposed strong corner is empty, so the detection frontier is resolved only
in the middle.

GridPanel places motifs deliberately on a grid of target insertion count by
effect size, with an equal number per cell, to resolve the frontier everywhere.
It buys that resolution by discarding the power-law frequency distribution, so
it is a diagnostic instrument, not a more realistic benchmark.

Decoys carry zero weight and are the null: a motif inserted into a sequence
moves the prediction even with no effect of its own, because the insertion
displaces whatever else the slot held.  That artefact is what a detection bar
has to clear, so the decoys are spread across the same insertion-count ladder as
the actives, giving every cell a null matched on exposure.  A single pooled
decoy bar cannot do this, which is why the first version of this grid could not
score its well-exposed cells honestly.

Pair interaction effects keep PowerPanel's count of 96 but may reuse a motif,
since the weak class is smaller than 96 disjoint pairs would require.

Insertion counts are accumulated over all n sequences, 8 per sequence on
average, so the budget is 8*n.  Rates are normalised so that realised counts
equal the targets exactly at REFERENCE_N; at another n they scale by
n / REFERENCE_N.  Motifs outside the grid get no insertions at all.

Effect sizes start at 8 and the bar is absolute, so STRONG_AT splits this grid's
own range: it is not PowerPanel's threshold of 4, under which every cell here
would be strong and the weak groups empty.
"""
import numpy as np

from data import M, Panel

REFERENCE_N = 16384
SLOTS_PER_SEQUENCE = 8          # L//W = 16 bins, each occupied with probability .5
AMPLITUDES = (8.0, 16.0, 32.0, 64.0, 128.0)
TARGET_COUNTS = (10, 30, 100, 300, 1000)
PER_CELL = 12                   # 5 * 5 * 12 = 300 active
DECOYS_PER_COUNT = 31           # 5 * 31 = 155 zero-weight motifs, one set per rung
STRONG_AT = 32.0
RARE_COUNTS = (10, 30)
COMMON_COUNTS = (300, 1000)


class GridPanel(Panel):
    def __init__(self, path, seed, mode='independent'):
        super().__init__(path, seed)
        if mode != 'independent':
            raise ValueError(f'GridPanel has no coupled modes: {mode}')
        rng = self.rng(806)
        n_active = len(AMPLITUDES) * len(TARGET_COUNTS) * PER_CELL
        n_decoy = len(TARGET_COUNTS) * DECOYS_PER_COUNT
        # Actives must come from the motifs Panel already gave weights and a role
        # to: outside that set the weights are all zero and the np.sign rescale
        # below would leave the motif silent.
        eligible = np.where(self.kind > 0)[0]
        if n_active > len(eligible):
            raise ValueError(f'{n_active} active motifs exceeds the {len(eligible)} '
                             'that Panel made active')
        shuffled = rng.permutation(eligible)
        active = shuffled[:n_active]
        rest = np.setdiff1d(np.arange(M), active)
        if n_decoy > len(rest):
            raise ValueError(f'{n_decoy} decoys exceeds the {len(rest)} left over')
        decoy = rng.permutation(rest)[:n_decoy]
        inert = np.setdiff1d(rest, decoy)

        amp = np.repeat([a for a in AMPLITUDES for _ in TARGET_COUNTS], PER_CELL)
        target = np.repeat([c for _ in AMPLITUDES for c in TARGET_COUNTS], PER_CELL)
        decoy_target = np.repeat(list(TARGET_COUNTS), DECOYS_PER_COUNT)

        # Rates straight from the targets; whatever is unassigned is never inserted.
        budget = SLOTS_PER_SEQUENCE * REFERENCE_N
        spent = float(target.sum() + decoy_target.sum())
        if spent > budget:
            raise ValueError(f'grid needs {spent:.0f} insertions of {budget}')
        units = np.zeros(M)
        units[active] = target
        units[decoy] = decoy_target
        self.rate = units / units.sum()

        # Effect sizes: rescale in place, so the role mask Panel set survives
        # (np.sign leaves the contexts this motif does not act in at zero).
        self.kind = np.zeros(M, int)
        self.kind[active] = np.where(amp >= STRONG_AT, 2, 1)
        self.weights[decoy] = 0.0
        self.weights[inert] = 0.0
        self.roles[decoy] = 'decoy'
        self.roles[inert] = 'decoy'
        self.weights[active] = np.sign(self.weights[active]) * amp[:, None]
        silent = active[~(self.weights[active] != 0).any(1)]
        if len(silent):
            raise ValueError(f'{len(silent)} active motifs have no active context')

        # target_count covers decoys too, so an analysis can match a cell's null
        # to that cell's exposure.
        self.target_count = np.zeros(M, int)
        self.target_count[active] = target
        self.target_count[decoy] = decoy_target
        self.amplitude = np.zeros(M, np.float32)
        self.amplitude[active] = amp
        self.is_decoy = np.zeros(M, bool)
        self.is_decoy[decoy] = True
        self.rare = np.isin(self.target_count, RARE_COUNTS) & (self.kind > 0)
        self.common = np.isin(self.target_count, COMMON_COUNTS) & (self.kind > 0)
        self.groups = {f'{r}_{a}': mask & (self.kind == k)
                       for r, mask in [('rare', self.rare), ('common', self.common)]
                       for a, k in [('strong', 2), ('weak', 1)]}
        if not all(mask.any() for mask in self.groups.values()):
            raise ValueError('Empty frequency by effect cell')
        weak = active[self.kind[active] == 1]
        self.pairs = np.array([rng.choice(weak, size=2, replace=False)
                               for _ in range(96)])
        self.inter = rng.choice([-3.0, 3.0], (96, len(self.weights[0]))).astype(np.float32)
        self.mode = mode
