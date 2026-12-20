# Matrix feature revision and overlap

20 December 2026 · [Research branch](https://github.com/jutaipal/self-abstracting-networks/tree/matrix-feature-revision/benchmarks/matrix_revision)

Model variant and effort unavailable. The first record omits the trailing hardware information.

1. can you look into the objectives of the repo? In principle, what we are trying to do could also make the bitter lesson less bitter, enable using prior information together with end to end learning. Can you check what is known, and how our work relates? Specifically, I am interested in combining our biophysical features (TF binding motifs) with end to end learning to improve predictive power of sequence to function and sequence to expression models. But I think bespoke approaches may not get us very far, solving more general issue with self-abstraction would be needed. But sometimes general is learned from solving a particular problem. The problem what we have is that the biophysical features are slightly off, and the end to end finds minor improvements to very important features and drops the less important ones. Think about the theory first and what is known, and suggest a productive research direction.

2. OK, add a branch for this, and give me code. explain the objectives in the branch, also suggest main text if you think the branch should be in the main. Remember that the autoseed motifs are distinct, and they will glide to the large feature if they can, and there is no system that deals with feature overlap in a principled way. Please try to stay close to the matrices, as I suspect there is matrix algebra that can do all this, as human brain has evolved and is encoded by DNA, it does not do math natively. doing math is emergent from the graph, not the other way
