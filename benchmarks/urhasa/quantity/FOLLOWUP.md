# Exploratory training intervention

After seeing the primary results, test the possibility that the transformer
can learn reversal when each prefix is observed with both polarities.
Replace half the EA, FD training pairs with ED, FA. Use one of two
layouts per length and unordered count pair, keeping both twins
together. Label ED the opposite of D and FA the opposite of A.
All 180 lists still receive six questions. The new combinations EB, FC
are still withheld. Fix initialization, batch order, list layouts,
number of updates, optimiser, original validation rows and selection rule.
Test the standard encoder across the same six paired seeds. This alters
the combinations and reduces the frequency of EA, FD. It cannot identify
a pure context effect. Reuse the same test panels for exploration only.
