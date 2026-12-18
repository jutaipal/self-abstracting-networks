# Sahu sequence data attribution and retrieval

Original study: Sahu et al., *Sequence determinants of human gene regulatory elements*, Nature Genetics 54, 283–294 (2022), https://doi.org/10.1038/s41588-021-01009-4. Published model and data archive https://doi.org/10.5281/zenodo.5101420 explicitly carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); original GEO record https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180158. Credit the original authors and identify modifications when sharing.

Exact experimental inputs were fetched from the public autoseed repository:
- [STARRseq_promoter_80bp.seq](https://github.com/jutaipal/autoseed/blob/dbb14893464d0832880b303a3ed411544980a7d1/STARRseq_promoter_80bp.seq), Git blob cd89e9ccbc6593309c3ee22a91bce2839af1a44c.
- [80bpshuffled.seq](https://github.com/jutaipal/autoseed/blob/dbb14893464d0832880b303a3ed411544980a7d1/80bpshuffled.seq), Git blob 8277f670ff073c4f1e808bba4148f8fccd84baf5.

The autoseed README identifies the random library from the Sahu paper; the exact example-file correspondence to the licensed archive has not been independently verified. No explicit standalone autoseed licence was found. This notice does not relicense autoseed or assert rights over any additional material. If the exact example-file rights cannot be confirmed by the owner, publish link-only versions of sequence-bearing files from a clean snapshot rather than redistribute the copies from history. Results, original references, and derived analysis code should be retained.

Regenerate outputs by obtaining the pinned input files above, following SAHU_PROTOCOL.md and running paired_sahu.py (self-abstraction-rewrite), or experiments/sequence_feature_map.py and experiments/sequence_read_clusters.py (grokking-testbed). Sequence filtering, sampling, reverse complement canonicalization, paired split, feature extraction, and embedding constitute modifications of the data; the shuffle is a derived control rather than an independently measured inactive promoter. No endorsement implied.
