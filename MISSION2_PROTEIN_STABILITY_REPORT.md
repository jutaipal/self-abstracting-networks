# Mission 1 & Mission 2 — Dual-Audience Reports Index

Per SAN's dual-audience reporting standard ([`REPORT_STYLE_GUIDE.md`](REPORT_STYLE_GUIDE.md)), this study is published as **two paired reports** backed by the exact same immutable JSON results (`results/mission1_permutation_and_integrity_audit.json`, `results/mission2_protein_stability_results.json`) and commits (`92777f1`, `e97a011`):

1. **For Human Scientists (Protein Biophysicists + General Scientific Reader, *Nature*/*Science* Research Brief style):**  
   → **[`SAN_Protein_Stability_Report.pdf`](SAN_Protein_Stability_Report.pdf)** (4-page airy visual brief with 2-panel *Nature*-style figures, plain-English overview, specialist leakage/MDL callout box, verdict table, open boundaries, collegial citations, and provenance).
2. **For AI Agents, Automated Verifiers & Technical Reviewers:**  
   → **[`SAN_Protein_Stability_Agent_Report.md`](SAN_Protein_Stability_Agent_Report.md)** (YAML provenance header, exact API/code contract deltas, full integrity assertions, unabridged 13-model MegaScale + 3-fold CV + 8-model MGnify + 6-model Domainome scoreboards, exact rule serialization, structured `DISPROVEN` vs. `DEFERRED` wall registry, and exact reproduction commands).
