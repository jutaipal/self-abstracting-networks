import AutoseedTheory

/-!
# Formal Axiom & Zero-Sorry Audit for `AutoseedTheory`
Prints the exact axioms depended upon by every substantive theorem in `AutoseedTheory`.
All theorems must depend ONLY on standard Lean 4 axioms (`propext`, `Classical.choice`, `Quot.sound`)
with ZERO `sorryAx` and ZERO custom axioms.
-/

#print axioms AutoseedTheory.posPeak_iff_strictLocalMax
#print axioms AutoseedTheory.negPeak_iff_strictLocalMin
#print axioms AutoseedTheory.posShoulder_iff_strictMonotone_concave
#print axioms AutoseedTheory.negShoulder_iff_strictMonotone_convex
#print axioms AutoseedTheory.classification_unique_exhaustive
#print axioms AutoseedTheory.exponential_skirt_is_negShoulder
#print axioms AutoseedTheory.gaussian_tail_and_bell_paradox
#print axioms AutoseedTheory.multiplicative_square_vanishes_on_product
#print axioms AutoseedTheory.log_curv_vanishes_on_exponential
#print axioms AutoseedTheory.additive_concave_implies_log_concave
#print axioms AutoseedTheory.barycentric_background_bound
#print axioms AutoseedTheory.barycentric_noise_bound
#print axioms AutoseedTheory.background_noise_curv_bound
#print axioms AutoseedTheory.background_noise_bound_sharp
#print axioms AutoseedTheory.guaranteed_detection_sufficient
#print axioms AutoseedTheory.impossibility_below_threshold
#print axioms AutoseedTheory.smooth_feature_scale_impossibility
#print axioms AutoseedTheory.rejection_not_mechanism_identification
#print axioms AutoseedTheory.naive_nonuniform_linear_leakage
#print axioms AutoseedTheory.barycentric_vanishes_on_affine
#print axioms AutoseedTheory.graph_laplacian_strict_max
#print axioms AutoseedTheory.graph_laplacian_strict_min
#print axioms AutoseedTheory.graph_laplacian_noise_bound
#print axioms AutoseedTheory.saddle_invisible_to_isotropic_laplacian
#print axioms AutoseedTheory.classification_positive_affine_invariant
#print axioms AutoseedTheory.classification_negation_duality
#print axioms AutoseedTheory.recursive_avg_pooling_erases_detectable_feature
#print axioms AutoseedTheory.recursive_avg_pooling_loss_nonempty
#print axioms AutoseedTheory.empPValue_rank_fwer_bound
#print axioms AutoseedTheory.min_replicates_required
#print axioms AutoseedTheory.silent_fallback_destroys_fwer
