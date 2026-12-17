# Executable pooled-feature lookup — follow-up protocol

The sparse-matrix Python pooled implementation is slower at inference
than the compact dense CNN in the initial timing. Test a functionally
identical implementation, not a new predictor. Reconstruct the same
seed42006 supported bank and ridge head on identical D/train/V.
Store sorted canonical word IDs and two uint64 membership masks per
ID for 96 groups, allowing overlap. Use a compiled C rolling forward
and reverse-complement 9mer encoder, binary search dictionary,
OR matching group bits, then directly sum the appropriate context
coefficients. Check every test prediction agrees with the original
sparse-scan ridge to absolute tolerance 2e-5. Compare actual CPU
inference latency at batch sizes 1,256,1024 against original sparse
implementation and the same 96-filter CNN architecture at random
weights (timing only, NOT accuracy); also record CNN preconverted
tensor forward. Warmups, interleaved repeats, two threads for
PyTorch, C single-thread, same machine after long training ends.
Report storage bytes for lookup arrays and coefficients, not whole
process memory. C compile and model fitting are excluded from
inference. No claim of exact PWM speedup: this is exact union-of-word
motif detection only, and a dense CNN could be compiled/optimized
further. Record performance tradeoff including overhead and
equality. This is a test of actual execution of the representation,
not a claim from parameter counts or theoretical FLOPs alone.
