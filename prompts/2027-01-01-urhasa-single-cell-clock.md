# Temporal and dose-dependent single-cell RNA-seq

Study date 2027-01-01. OpenAI Codex (GPT-6). Reasoning setting unavailable.

## Context prompt

OK, can you explain how this all could be used for temporal or dose-dependent analysis of single-cell RNA-seq

## Study prompt

OK, can you find a real scRNA-seq dataset with both time and dose, and use H-ASA, urH-ASA and SC to test whether dose and time compress to a single biological clock? Hold out whole time points and doses and commit to a new SAN branch. then write another PDF to explain and instruct a student to use the tools to go furtner

## Research record

jutaipal/self-abstracting-networks on urhasa-single-cell-clock under benchmarks/urhasa/single_cell_clock.

- Base urHASA f8c91dd2ce80eb008292baffa1a98ddd8badf0c1
- Prior protocol 01ca0ee465d40bc30f82cbe61499cc7f9622d80b
- Adapter and design 931e3d5dff19017c3bde84da42d3a5e1a9a71b83
- Aggregate counts 6cfc7fe2f10dbfb57d7f138fa419a1ffbafc3538
- Frozen prediction hashes afbd0a774edbe7dc3da7a36cc7bd5456dd82692e
- Scores fdeabd2a6240597d3c7c029aecac98c1b73b75c7
- Follow-up plan e7958cf99ed3277e4d340f32bbf8e50d0db19288
- Diagnostics and replay db0cbf6495a691e3181e57d7de24fb4d50b8a73e
- Supplementary effect metrics 7c06964b2568308eb7acf683fb3894467590dde1
- Student example 634440c99c241e7b4d67b4baece0d9aa167ab5e7
- Report and practical d6c7772704cca7b6366657cd10c5efe4c250ff06

The study uses public sci-Plex 3 A549 counts and checks a supplied family of shared log-exposure coordinates. The unit product clock lost to dose alone for all 39 primary compounds in held-dose error. Whole-time transfer has only one training visit.
