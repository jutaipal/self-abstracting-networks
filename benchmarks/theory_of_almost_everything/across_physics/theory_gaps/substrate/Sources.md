# Replay and sources

The core replay is offline with NumPy, SciPy and Lean 4.16.0. From this directory use `nohup sh verify.sh > /tmp/substrate.log 2>&1`. Supply the absolute AME file path as the first argument for the optional split check. To replay the Delft extraction from the pinned [mirror](https://github.com/berkay-yueksel-sayim/generic-chsh-fibonacci-braiding-landscape/blob/025347c0d9a6f438ea0a18385fa42aaef90119cc/hensen_data/bell_open_data.txt) pass an empty output directory and that file as arguments to `nohup python3 marginal.py`. Preserve original line endings. The SHA-256 check is in the script. [delft.csv](delft.csv) and [vienna.csv](vienna.csv) suffice for the statistical replay. In additional checks Fisher probabilities matched SciPy within 10⁻⁸ on 60 small and intermediate tables drawn with NumPy default_rng(872111), 20 tables at each of 10, 100 and 5000 as the exclusive integer upper bound for each cell.

## Replaying Gemini's scripts

Use a separate checkout of [3cc2a306](https://github.com/jutaipal/self-abstracting-networks/tree/3cc2a306a9182c69523a5eb11efb5e6e822738cd) and an empty output directory. The original model script refers to an author's private scratch paths. [external.py](external.py) points the unchanged functions at the files below. The cosmology and nuclear files must have the specified names. The NIST table is included. The stellar constraints are constants in the code.

* [Pantheon+SH0ES](https://github.com/PantheonPlusSH0ES/DataRelease/blob/82af1443540fa9e046c317545c9b93cbbad573f8/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat) as `pantheon_plus_sh0es.dat`.
* [AME2020](https://github.com/openmc-dev/openmc/blob/cedaee7073941fbba7e3ca39457095a3265a20d9/openmc/data/mass_1.mas20.txt) as `ame2020_mass.txt`. Both file digests are checked in the replay.
* [NIST ASD v5.12, H I](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?biblio=1&conf_out=1&j_out=1&lande_out=1&level_out=1&perc_out=1&spectrum=H+I&term_out=1), Kramida et al., [DOI](https://doi.org/10.18434/T4W30F). [Numeric extract](nist_HI_levels.csv) records the leading principal number from configuration, carrying labels over blank fine-structure continuations, energy in reciprocal centimetres, and bracket status for 105 bound rows. Omit the ionization limit. The flag fit means square brackets, including interpolation and extrapolation. Theory indicates parentheses. Other rows have neither marker and can include group centres. No guarantee of independent experimental origin. Gemini's fit reads only the second column.

```sh
nohup env OPENBLAS_NUM_THREADS=1 python3 external.py "$GEMINI_ROOT" "$INPUT_DIR" "$OUTPUT_DIR" > /tmp/finite-world.log 2>&1
```

The local replay used the three original projector modules (math_graph_projector, finitist_graph_mdl and frame_consolidator) with a minimal import surface exporting UniversalMathGraphProjector and setting the unused CrossRepresentationDetector import to None. No detector is invoked by the audited functions. This verifies the functions in isolation and does not exercise the entire package initializer. [Simulator output](simulator.json) differs from the repository at the level of roundoff in the recombined three-amplitude test, 3.21 × 10⁻²⁴ here versus 1.86 × 10⁻²⁴ there. The experimental blueprint JSON matched. [Four domain fits](ladder.json) and the simulator repeated exactly on this CPU. The input sources reproduce the scores, although the original author's scratch files cannot be verified byte for byte.

## Proof and test notes

The explicit equality of the two charged transition functions was already present at d83ace3d. The new controller proof initially exhausted Lean's reduction depth on integer products. Explicit simplification closed both checks. In the visibility control an initial test assumed the lower eigenvalue of the off-diagonal block was always the minimum. A diagonal population can be smaller. The final check compares all four eigenvalues with the analytic spectrum and tests positivity directly. Neither change modifies the simulated dynamics.

For the external Lean checks use `nohup lean -DwarningAsError=true` on each standalone module in the [nine-file list](https://github.com/jutaipal/self-abstracting-networks/blob/9629852e5ec9c02cf6162e3f4721ed0f1731a771/SAN_Compositional_Physics_Agent_Report.md). [Axiom output](gemini-lean.log) is in alphabetical filename order. Original physical model files and the main branch remain unchanged.
