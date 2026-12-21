# CPU validation, 21 December 2026

The initial 14-fit integration smoke ran on CPU PyTorch 2.16.0, full 628-motif catalog and reduced rows. All nine base fits plus the five control paths completed. Verified raw zip CRC and all 14 raw fit records. Source hashes and summary are retained here. These tiny numbers have no scientific interpretation. This run began before the equivalent attention pooling implementation change and later exposure, summary and compact archive additions. The final implementation passed a separate two-fit C/I exercise (16 training rows) with completed-job resume, both archive checks and paired output. Preflight tested gradients and per-sample invariance. The interrupted I replay agreed exactly on CPU. Training pool prefixes matched for the first 4096 of 16384 rows.

Linux CUDA 12.8 environment installation and large panels were not executed here. Do not use smoke durations as GPU estimates. Verify the actual pilot before running the main panel.
