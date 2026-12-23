"""Reversible bounded feedback on detector gradients. No benchmark truth enters training.

Dimensions are fixed and explicit:
  M  detectors, one per candidate motif                     data.M
  C  expression outputs                                     data.C
  D  detector parameters, 4*W flattened                     4*data.W
  z  detector activations                        (n, M)
  b  effective per-detector effects              (M, C)
  G  detector gradient matrix                    (M, D)     rows index detectors
  S  suppression matrix                          (M, M)     symmetric PSD, spectrum in [0,1]

Feedback acts on the detector axis of the gradient:

    G' = (I_M - lambda S) G

The handoff writes G' = G(I - lambda P); that is the same operator applied to G^T.
Here the detector axis is the row axis of G, so the operator multiplies on the left.

Suppression touches plasticity only. It never edits weights, the head, the effective
effect matrix, or any detector's permission to predict. Three quantities are tracked
separately and never substituted for one another: activation frequency, predictive
evidence (two-hit, from independent partitions) and historical representation memory.
"""
import math
import torch
from data import M, C, W
from models import unit, correlation

D = 4 * W
SLOPE = 1.0
# Confirmation asks whether a detector predicts at all, so it is a significance
# question. Its statistic is a maximum over C outputs for each of M detectors, so
# the null depends on n, C and M and cannot be compared with a fixed cutoff; it is
# measured against a within-partition permutation null at a family-wise upper
# quantile, which keeps confirmation conservative.
MARGINAL_REFERENCE = .999
# Protection asks whether a detector carries predictive power that no other
# detector supplies, which is a question of size rather than significance: at
# large n an exactly duplicated detector still passes a significance test on its
# vanishing unique share. The statistic is therefore the share of a detector's
# marginal association that survives conditioning on every other detector, and a
# detector is protected when at least RETAIN of it survives in both partitions.
# Replication across partitions, not a p-value, controls noise here.
RETAIN = .25
SPREAD = .10


def gate(v):
    """Map a calibrated margin in t units to a bounded weight in [0.01, 1]."""
    return .01 + .99 * (.5 + .5 * torch.tanh(v / SLOPE))


def evidence(z, y, seed=0, ridge=1e-2):
    """Per-detector marginal and unique predictive evidence on one partition.

    z (n, M) activations, y (n, C) targets. Returns two margins, both in gate units:
      s (M,) marginal association, as a t statistic less its permutation reference,
      u (M,) share of that association surviving conditioning, less RETAIN.
    A detector whose signal is fully carried by peers has large s and small u.
    A nested specialisation keeps a large u, which is what protects it below.
    The permutation moves whole label rows, so dependence across outputs survives.
    Both margins are read on the output where the marginal association is largest,
    so the two questions are asked about the same contrast.
    """
    n = len(z)
    x = (z - z.mean(0)) / z.std(0).clamp_min(1e-3)
    yc = y - y.mean(0)
    sd = yc.std(0).clamp_min(1e-6)
    gram = x.T @ x / n
    eye = torch.eye(M, device=z.device, dtype=z.dtype)
    prec = torch.linalg.solve(gram + ridge * eye, eye)     # (M, M)
    # Residual standard deviation of each detector given every other detector.
    spread = prec.diagonal().clamp_min(1e-9).sqrt()        # (M,)

    def statistics(target):
        cross = x.T @ target / n                           # (M, C)
        corr = cross / sd                                  # marginal correlation
        # Semi-partial correlation: the regression coefficient of a detector in the
        # joint fit, rescaled by the part of that detector peers cannot predict.
        part = (prec @ cross) / sd / spread[:, None]
        return corr, part

    corr, part = statistics(yc)
    order = torch.randperm(n, generator=torch.Generator(device='cpu').manual_seed(seed))
    null, _ = statistics(yc[order.to(yc.device)])
    marginal = corr.abs().amax(1) * math.sqrt(n)
    reference = torch.quantile(null.abs().amax(1) * math.sqrt(n), MARGINAL_REFERENCE)
    pick = corr.abs().argmax(1)
    rows = torch.arange(M, device=z.device)
    share = (part[rows, pick].abs() / corr[rows, pick].abs().clamp_min(1e-6)).clamp(0., 1.)
    return marginal - reference, (share - RETAIN) / SPREAD


def two_hit(first, second):
    """Confirmation requires a hit in both independent partitions, so the
    weaker of the two margins decides. Repeated epochs cannot supply this."""
    return (gate(torch.minimum(first[0], second[0])),
            gate(torch.minimum(first[1], second[1])))


def redundancy_affinity(z, b):
    """Symmetric PSD affinity: detectors are redundant when they co-fire AND
    act in parallel on the outputs. Hadamard product of two Gram matrices of
    unit vectors is PSD (Schur product theorem) with unit diagonal."""
    corr = correlation(z)                                 # co-firing  (M, M)
    peer = unit(b) @ unit(b).T                            # effect agreement
    return corr * peer


def normalise(r):
    """Scale an affinity so its spectrum lies in [0, 1]. For a PSD matrix the
    spectral radius is bounded by the largest absolute row sum (Gershgorin)."""
    scale = r.abs().sum(1).amax().clamp_min(1.)
    return r / scale


def suppression(r, q):
    """S = diag(q) R diag(q) with q in [0,1]. PSD, spectrum in [0,1].

    q_i = e_i (1 - r_i) is the confirmed-redundant weight: detector i is
    suppressed only when its activity is confirmed predictive (e_i) and it adds
    no independent residual predictive power (r_i). Independent residual
    directions therefore keep q_i near zero and are not suppressed."""
    q = q.clamp(0., 1.)
    return q[:, None] * r * q[None, :]


class Feedback:
    """Bounded, reversible suppression of already explained learning directions.

    lam < 1 keeps (I - lam S) symmetric positive definite with eigenvalues in
    (1 - lam, 1], so the operator is invertible and its inverse is bounded by
    1/(1 - lam). One application can be undone exactly by `invert`. The whole
    mechanism can be switched off with `enabled = False`, which restores plain
    gradients, and `release` returns the gradient mass withheld so far.
    """

    def __init__(self, lam=0., rho=.9, source='direct', device=None, dtype=torch.float32):
        if not 0. <= lam < 1.:
            raise ValueError('lam must satisfy 0 <= lam < 1 for bounded inversion')
        if not 0. <= rho < 1.:
            raise ValueError('rho must satisfy 0 <= rho < 1')
        if source not in ('direct', 'memory', 'combined', 'none'):
            raise ValueError(source)
        self.lam = float(lam)
        self.rho = float(rho)
        self.source = source
        self.enabled = lam > 0. and source != 'none'
        self.device = device
        self.dtype = dtype
        zeros = torch.zeros(M, M, device=device, dtype=dtype)
        self.current = zeros.clone()        # S_t, this epoch
        self.memory = zeros.clone()         # Mem_t, historical representation memory
        self.held = torch.zeros(M, D, device=device, dtype=dtype)  # withheld gradient
        self.evidence_memory = torch.zeros(M, device=device, dtype=dtype)
        self.activation_rate = torch.zeros(M, device=device, dtype=dtype)
        self.updates = 0
        self.steps = 0
        self.removed = 0.
        self.total = 0.

    @torch.no_grad()
    def observe(self, z, b, confirmed, independent):
        """Refresh S_t and the historical memory from one epoch's statistics.

        z (n, M) activations, b (M, C) effects, confirmed/independent (M,) gates.
        Mem_t = rho Mem_{t-1} + (1 - rho) S_t is a convex combination of matrices
        that are PSD with spectrum in [0,1], so the memory inherits both bounds.

        Predictive evidence and activation frequency are summarised for every arm,
        since both are reported and the memory arm reads the first of them. The
        representation memory is formed only where suppression can use it, so an
        arm without feedback leaves no suppression artifact and pays no cost for
        one; the difference in cost is reported rather than padded out.
        """
        self.evidence_memory = self.rho * self.evidence_memory + (1. - self.rho) * confirmed
        self.activation_rate = (self.rho * self.activation_rate
                                + (1. - self.rho) * z.mean(0).to(self.dtype))
        self.updates += 1
        if self.source == 'none':
            return
        r = normalise(redundancy_affinity(z, b).to(self.dtype))
        self.current = suppression(r, confirmed * (1. - independent))
        self.memory = self.rho * self.memory + (1. - self.rho) * self.current

    def matrix(self):
        """The suppression matrix actually in force, by source. The combined arm
        mixes the two sources convexly so its total suppression budget matches
        the single-source arms rather than doubling it."""
        if self.source == 'direct':
            return self.current
        if self.source == 'memory':
            return self.memory
        if self.source == 'combined':
            return .5 * (self.current + self.memory)
        return torch.zeros_like(self.current)

    @torch.no_grad()
    def apply(self, g):
        """G' = (I - lam S) G, computed as G - lam (S G). Shape preserving."""
        if g.shape != (M, D):
            raise ValueError(f'expected detector gradient of shape {(M, D)}, got {tuple(g.shape)}')
        self.steps += 1
        self.total += float(g.norm())
        if not self.enabled:
            return g
        cut = self.lam * (self.matrix().to(g.dtype) @ g)
        self.held += cut.to(self.dtype)
        self.removed += float(cut.norm())
        return g - cut

    @torch.no_grad()
    def invert(self, g, matrix=None):
        """Recover G from G' exactly. (I - lam S) is SPD for lam < 1."""
        if not self.enabled:
            return g
        s = self.matrix() if matrix is None else matrix
        eye = torch.eye(M, device=g.device, dtype=g.dtype)
        return torch.linalg.solve(eye - self.lam * s.to(g.dtype), g)

    @torch.no_grad()
    def release(self):
        """Hand back the gradient mass withheld so far and reset the ledger, so a
        suppressed direction can be restored instead of being lost."""
        out = self.held.clone()
        self.held.zero_()
        return out

    @torch.no_grad()
    def clear_memory(self):
        self.memory.zero_()
        self.evidence_memory.zero_()

    def report(self):
        return dict(source=self.source, lam=self.lam, rho=self.rho, enabled=self.enabled,
                    updates=self.updates, steps=self.steps,
                    removed_fraction=self.removed / self.total if self.total else 0.,
                    held_norm=float(self.held.norm()),
                    current_trace=float(self.current.diagonal().sum()),
                    memory_trace=float(self.memory.diagonal().sum()))

    def state_dict(self):
        return dict(current=self.current, memory=self.memory, held=self.held,
                    evidence_memory=self.evidence_memory, activation_rate=self.activation_rate,
                    updates=self.updates, steps=self.steps,
                    removed=self.removed, total=self.total)

    def load_state_dict(self, state):
        self.current = state['current'].to(self.device)
        self.memory = state['memory'].to(self.device)
        self.held = state['held'].to(self.device)
        self.evidence_memory = state['evidence_memory'].to(self.device)
        self.activation_rate = state['activation_rate'].to(self.device)
        self.updates = int(state['updates'])
        self.steps = int(state['steps'])
        self.removed = float(state['removed'])
        self.total = float(state['total'])


# Arm table. permission is the gate handed to the evaluation head; lam and source
# control plasticity. Baseline permits every detector and suppresses nothing.
ARMS = {
    'base': dict(permission='all',    lam=0.,  source='none'),
    'hit':  dict(permission='twohit', lam=0.,  source='none'),
    'mem':  dict(permission='memory', lam=0.,  source='none'),
    'dir':  dict(permission='twohit', lam=.5,  source='direct'),
    'mmf':  dict(permission='twohit', lam=.5,  source='memory'),
    'comb': dict(permission='twohit', lam=.5,  source='combined'),
}
ORDER = ['base', 'hit', 'mem', 'dir', 'mmf', 'comb']
