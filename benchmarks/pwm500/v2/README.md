# PWM500 v2

Run from this directory with the existing PWM500 environment.

    nohup bash launch.sh pilot independent > "$HOME/pwm500-power.log" 2>&1 &

Use smoke for CPU only. Pilot and long run on CUDA after CPU preflight. Outputs are under ~/pwm500-power/MODE/STAGE. Resume by repeating the command. Archive and method conventions follow [revision](../revision/README.md). The older two_tracks.sh still runs version 1.

Prioritise rare strong signed sensitivity, retention after the midpoint, active-context effect MSE and extreme paired-effect errors above three noise SD. Report common weak, rare weak and common strong separately along with decoy specificity, aggregate test error and catastrophic prediction errors. Equal motif probes prevent frequent motifs dominating the mechanism metrics.

Motif insertion probabilities follow rank^-1.35 over 628 motifs. The 500 nonzero maximum absolute effects follow a separate power law from 120 to 1. Strong means at least 4. Rare and common are the bottom and top frequency quartiles. Modes independent, aligned and opposed shuffle ranks independently or partially couple them in either direction. Actual training insertion counts, including repeated sites, are grouped as 0, 1–2, 3–9, 10–49 and 50+. They do not measure incidental PWM matches. Zero exposure is a transfer test. No exposure labels enter the learner.

These exponents are stress tests. They were not fitted to causal effects in experiments. At seed 67001 with 4096 training sequences, the independent panel had 28 rare strong identities with 0–5 insertions each, aligned had 5 and opposed 58. All four groups were populated in all three modes. The 112 smoke rows check execution only. The [feature-kept ground truth pilot](../../feature_keeping/README.md) is separate.
