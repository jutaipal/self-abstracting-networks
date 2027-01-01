# Layer 1 vocabulary pilot

Exploratory, opt-in. No solver defaults changed. Scores are conditional on the disclosed language, task bank and compute model. Two distinct tests follow.

## Pricing multiple languages

A primitive is irreducible only relative to the other descriptions, their costs and feasible work. Unlike integer primes there is no unique factorization here. We compare exact Boolean functions, with direct tables always available. One radius-two table admits 32 input rows. Enumerating all 256 elementary rules applied twice gives 244 distinct functions. A two-step computation uses four local applications per output. At one unit per direct lookup it cannot dominate the table in both dimensions. At four units it can win in bits. The first binary comparison in ca.json omits shorter local tables. Adding those in context_check leaves 231 strict iterative wins over direct. The later portfolio has different headers.

Fixed three-bit language IDs in languages.py compare literals, central radius-one literals, iteration, Boolean polynomials over GF(2), unions of coordinate subcubes and unions of Hamming balls. One complement bit for each math expression, gamma(count+1), fixed-width indices. Greedy covers are upper bounds. Only n=2 is tested for radius two. Algebra is multilinear, no factoring. All functions decoded exactly. Library tests use the 244 outputs, density-preserving permutations, all non-full balls, non-universal cubes and nonempty parity masks. These are constructed to include the available languages. No universal claim about mathematics follows.

portfolio.py deduplicates within each bank and groups reversal and output complements before splitting. Other related functions can cross splits. A four-bit manifest chooses among 16 subsets, fixed-width language index per function, one radius selector for direct tables. Charge installation once per standalone batch. No cross-language calls. Train selects by total bits. Test optimizes each function code under that frozen vocabulary. portfolio.txt columns are bank, train/test sizes, fee, choice and bits, single choice and bits, direct, all, hindsight minimum, train and test vectors. At 256 bits per optional language the mixed choice is iteration, sets and geometry. At 4096 bits it is direct alone. Shuffled bank selects direct alone throughout. Free installation overfits parity (353 vs 345 bits).

source_charge.py replaces hypothetical fees with UTF-8 semantic function source lengths in decoders.py. Assumes shared Python, field parser, calling convention, direct lookup and input representation. No translation fee because each returns a bit directly. Formatting, interpreter choice and omitted parsing costs matter. No runtime frontier for math. Output columns seed, test size, chosen mask and bits, selected single and bits, direct and all, then test scores for masks 0..15. Flags 1 iteration, 2 algebra, 4 sets, 8 geometry. All 21 overlapping splits beat even the hindsight best single option, median saving 7.14% versus training-selected single. Mask 11 wins training 19 times. Seed 8039 uses 11593 vs 12109 bits. This is compression of new truth tables, not label prediction. Test on external operations with measured interpreter and translation costs before adoption.

## Wave 0 instrument experiment

Fresh SC fits on the existing UCI Air Quality daily block protocol in optimal-wormhole-theory at 79065e8a469e70d97d2b5a706df31439dcee0701 (SIEVE_PROTOCOL.md). Same single site and test period previously explored. No claim of independent replication. Chronological fit, screen, confirmation and test with seven-day gaps. Three gases by three seeds (2719, 3571, 4513), plus within-split rolls by 7 and 21 valid dates for seed 2719. No shifted promotion in six cases. 64 masks plus 64 radius or excess ablations per run. Repeat raw and full fits matched. Python 3.12.16, numpy 2.3.5, sklearn 1.8.0, pandas 2.2.3.

Intern exact SC model records with global feature IDs as finite nullary symbols. The sieve retains 63 of 576 unshifted candidates after fitting, preserving screen optimum across all 525 budget/error checks including controls. Budget counts loaded families with fast peeling required by full topology. No fitting speedup implied. The baseline layers_macro queries eight cumulative masks including raw and fast groups. Screen by Rice bits plus macro price, then RMSE and simplicity. Require lower confirmation SSE and bits than raw. Live charges only referenced families. Weights adds parameter cost. Live alone is a heuristic because unused inputs can influence the search. On layers it improves one test RMSE and ties eight. Adding parameter charges wins one and loses one. Forward macro also beats layers twice and loses once. No uniformly superior predictor. Dummy zero column matched raw nine times. NO2 seed 3571 gained through changing the fitted raw-only expression. Do not attribute that gain to a directly executed squared term.

control.txt partitions 288 paired subset contrasts per family by actual reference. Radius enters 32, all on NOx seed 4513. Excess enters none. Full topology enters 92 with 74 test improvements, 15 losses and 3 ties. Fast groups enter 23 with 20 wins. H and T have two sign reversals among 144 paired backgrounds. These are dependent descriptive contrasts. This uses reversible peeling and clipped radial excess, not adaptive serial peeling or subtraction of an entire noise vector. The finite language comparison has not been integrated into real-valued SC search.

## Replay

Use SAN sieve branch root on PYTHONPATH. From this directory run

    nohup python recursive_ca.py > replay.json
    nohup python languages.py replay.json math.json
    nohup python language_controls.py replay.json
    nohup python portfolio.py replay.json
    nohup python source_charge.py replay.json
    nohup tar xzf fits.tar.gz
    nohup python context_check.py fresh replay.json

For SC also append the pinned optimal-wormhole-theory benchmarks/optimal_wormholes directory to PYTHONPATH. Use the CSV verified by sieve_wave.read and match the pinned layer1.sha256 and wave_sc.sha256. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1.

    nohup python frontier_fit.py air1.csv replay_fits
    nohup python frontier.py fresh > replay_summary.json
    nohup python summarize_frontier.py replay_summary.json
    nohup python frontier_control.py air1.csv fresh

Arm vectors are proposed mask, kept mask, referenced mask, queries, survivors, test RMSE, extreme count, peak, bias, Rice bits, loaded and referenced work. Replaying the analysis produced identical JSON.
