# Trainable split sanity check

Freeze one additional inexpensive check. Seeds 9701–9716, 256 training
and 1,024 independent evaluation rows. One known scalar root x, six
standard normal context inputs Z and an unknown unit vector u drawn
isotropically per seed. The target is 120x + x tanh(Zu) with .30 noise
SD in training. The direction w starts along coordinate one. Make 20
normalised gradient ascent steps of size .5 on squared ungated detail
evidence divided by n. Hold the predictive gate out of exploration.
Compare absolute cosine, prediction and context replacement skill to
the starting direction. Repeat with training labels permuted. This is
a deliberately well-specified one-feature feasibility test. The held-out
gradient norm checks graph connectivity, with no parameter updates on
those rows. No time or accuracy claim versus other optimisers.
