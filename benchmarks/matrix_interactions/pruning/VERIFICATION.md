# Verification
- 280 unique condition/seed/method results; no nonfinite cells.
- Exact generator draw order and splits from archived overnight source; maximum difference from the eight comparable archived conditional excess MSE values: 1.5732661465261977e-08.
- `test_prune.py` alias/zero-column unit tests pass.
- Newly added overnight audit script reproduced aggregate.tsv byte-for-byte from the source ZIP and counted selected true/null sparse terms directly.
- Prior 8 seed IDs may have influenced methodological direction; results separately stratified by fresh 12 seeds.
