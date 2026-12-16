# Internal AI/ML research review

[Editable PowerPoint](feature_first_ai_ml_review.pptx) · [Slide content](slides.json) · [Generator](build.py).

19 slides: five research directions, twelve discoveries, two novelty/next-test slides. Research snapshot: feature-abstraction-benchmark e59ad59aa72f349d14169dca93e5a8317a814232; grokking-testbed 28d33d92e277894baa358008507a2d432f727fca; motifscan-shoulder-pilot 3a88854aa4c370d09477271b3d76859a7ff3c6d1; main d3939a019a863c044a98ae53147ce9c884f8eeed. No experimental code or branch consolidation changes.

New findings: independent-query propagation threshold, iterative recovery in supplied layered graph (joint ALS remains stronger), noise echo from reused evidence, low-dimensional statistical-memory bottlenecks, adaptive rank selection. Strict reads do not constrain every stage of discovery. Noise-adapted holistic baselines are competitive; steep tails and private directions still pose challenges. Related precedents include belief propagation/Kesten–Stigum, AMP state evolution, shared-representation transfer, projection tests, DreamCoder, recursive feature machines and iRF. No academic priority or patentability claim. Results are from stored research notes/tables, not independent full reproduction.

Build: `python -m pip install python-pptx==1.0.2`; `python docs/ai_ml_review/build.py`. Workflow builds and commits the editable presentation when its source changes. Keep repository private.
