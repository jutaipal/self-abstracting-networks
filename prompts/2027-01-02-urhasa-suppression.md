# Multiome correction under suppressed variation

2 January 2027. OpenAI Codex (GPT-6), reasoning setting unavailable.

## User request

OK, fix the metadata check and rerun. Can urH-ASA derive when H-ASA should accept SC corrections despite suppressed variation, without increasing false positives? Test on the independent dataset and commit on the same branch.

## Record

Branch urhasa-single-cell-clock. Directory benchmarks/urhasa/multiome_clock/gate.
Preceding request in prompts/2027-01-02-urhasa-multiome-clock.md.

- Starting revision 6373a1ec40ddf8f3b404bd2eb33878ad62380e79
- Exact metadata validator 2687d17d173548ea48f072a57dfcd18336cbf405
- Prospective test 5008939bf274fe5341e73b3d3ee12b426bcf8106
- Candidate calibrations 52d7626f971a79bd0eeda3d7df94214dc48395ef
- Frozen decisions and prediction hashes 305a6a3919b4f6da858b61ba559849d9c12bf87d
- Primary results 3478baf00a70c65db8cba4ef118f47ec704e541d
- Exploratory amplitude plan 3eb7b3c25bc94af9e9078661af01e9e7e3e57388
- Null archive and comparator reruns e2abac9a0a05733430d65205c8b40d6e13d83a99
- Exploratory scale results dc9fdf25a6b9b37effaab1d209186198125bba79
- Verification and replay b3384fbc29f84bdbc14dbda084bd090df4a9973c
- Research brief and interpretation 7aaefafcc5e826e058b8d356a207281ab1822078

Default gate unchanged. The sole primary exception failed on held day 2. The scaled rule improved accepted predictions but incurred one additional matched-null approval.
