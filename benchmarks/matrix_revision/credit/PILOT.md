# Initial development pilot

Eight paired synthetic seeds 4001–4008, eight conditions, 14 methods, 896 fits.
[Raw metrics, settings and paired summaries](pilot.zip). Code a44c8ae.
No independent validation claims.

| Mean clean MSE / net skill | Prior staged soft | Staged deletion | Joint deletion at end | Recurrent deletion |
|---|---:|---:|---:|---:|
| Primary | .00455 / .885 | .00363 / .967 | .00087 / .992 | .00069 / .994 |
| Rare | .00324 / .715 | .00174 / .952 | .00185 / .915 | .00204 / .805 |
| Rare 120 to 1, overlap .97, 1,024 rows | .00964 / −.172 | .00742 / .444 | .03418 / −.151 | .00899 / .181 |
| Same with 256 rows | .03906 / −2.95 | .02702 / .003 | 13.903 / −3547 | .40951 / −65.95 |

The primary gains did not transfer uniformly. Feedback from the first step
can fail spectacularly. A constant large penalty on unknowns achieves
positive net skill in all eight seeds of the last row while recovering
almost no signal (hidden skill .024). Report magnitudes and hidden-only
skill alongside signs. With 256 rows and ratio 4, the old staged method
beat all three proposed variants on both mean metrics. On permuted labels
all four mean test R² values were negative.

Try four anchor-only updates before admitting candidates, then four
joint updates. Test frozen versus recurrent penalties, and regulating
relative to conditional feature energy instead of raw energy. Reuse the
development seeds to compare, then freeze a new search on fresh seeds.
