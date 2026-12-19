"""Graph program search. Only observed training and validation rows enter fit()."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Data:
    graph: np.ndarray       # example, source node, colour -> next node
    start: np.ndarray
    flags: np.ndarray
    y: np.ndarray           # observed destination only


@dataclass(frozen=True)
class Model:
    common: int
    other: int = -1
    flag: int = -1


def destinations(graph, start, words, length):
    """Evaluate many words per example. The most significant digit is applied first."""
    arity = graph.shape[2]
    row = np.arange(len(start))[:, None]
    node = start[:, None]
    for pos in range(length - 1, -1, -1):
        node = graph[row, node, (words // arity**pos) % arity]
    return node


def predict(model, graph, start, flags, length):
    if model is None:
        return np.full(len(start), -1)
    words = np.full(len(start), model.common)
    if model.flag >= 0:
        words[flags[:, model.flag]] = model.other
    return destinations(graph, start, words[:, None], length)[:, 0]


def frontier(graph, start, length, reverse=False):
    node = start[:, None]
    row = np.arange(len(start))[:, None]
    for _ in range(length):
        node = graph[row, node]
        if reverse:    # prepend a new colour when traversing inverse edges
            node = node.transpose(0, 2, 1)
        node = node.reshape(len(start), -1)
    return node


def exhaustive(d, length):
    ends = frontier(d.graph, d.start, length)
    return np.nonzero(ends == d.y[:, None])


def meet(d, length):
    """Return sparse (training example, successful word) hits. Requires permutations."""
    n, v, _ = d.graph.shape
    left = frontier(d.graph, d.start, length // 2)
    inv = np.argsort(d.graph, axis=1)
    if not np.all(np.take_along_axis(d.graph, inv, axis=1) == np.arange(v)[None, :, None]):
        raise ValueError('Training transitions must be permutations')
    right = frontier(inv, d.y, length - length // 2, reverse=True)
    # Encode (example, middle node). Repeated endpoints must contribute every pair.
    offset = v * np.arange(n)[:, None]
    a, b = (left + offset).ravel(), (right + offset).ravel()
    order = np.argsort(b, kind='stable')
    keys = b[order]
    lo = np.searchsorted(keys, a, side='left')
    count = np.searchsorted(keys, a, side='right') - lo
    i = np.repeat(np.arange(len(a)), count)
    rank = np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)
    j = order[lo[i] + rank]
    word = (i % left.shape[1]) * right.shape[1] + j % right.shape[1]
    return i // left.shape[1], word


def score_hits(d, rows, words, size):
    """Columns give total hits and hits on each subset where a switch is active."""
    all_hits = np.bincount(words, minlength=size)
    return np.column_stack([all_hits] + [
        np.bincount(words[active[rows]], minlength=size) for active in d.flags.T])


def proposals(length, arity, groups):
    return 4 * groups * (1 + 4 * length * (arity - 1))


def sampled(d, length, rng, local):
    arity = d.graph.shape[2]
    mask = np.column_stack([np.ones(len(d.y), dtype=bool), d.flags])
    groups = mask.shape[1]
    if not local:
        amount = proposals(length, arity, groups)
        return np.unique(rng.integers(arity**length, size=amount))
    # One population for all rows and one per active flag. Each gets four starts.
    parent = rng.integers(arity**length, size=(groups, 4))
    history = [parent.ravel()]
    power = np.repeat(arity ** np.arange(length), arity - 1)
    shift = np.tile(np.arange(1, arity), length)
    group = np.arange(groups)[:, None]
    restart = np.arange(4)
    for _ in range(4):
        old = parent[:, :, None]
        digits = old // power % arity
        neighbours = old + (((digits + shift) % arity) - digits) * power
        history.append(neighbours.ravel())
        choices = np.concatenate([old, neighbours], axis=2)
        results = destinations(d.graph, d.start, choices.reshape(-1), length)
        hits = (results == d.y[:, None]).reshape(len(d.y), *choices.shape)
        scores = np.sum(hits & mask[:, :, None, None], axis=0)
        parent = choices[group, restart, scores.argmax(axis=2)]
    return np.unique(np.concatenate(history))


def choose(vocab, counts, valid, length):
    total, on = counts[:, 0], counts[:, 1:]
    top = total.argmax()
    single = Model(int(vocab[top]))
    off = total[:, None] - on
    gain = off.max(axis=0) + on.max(axis=0) - total[top]
    k = int(gain.argmax())
    def hits(model):
        return np.count_nonzero(predict(model, valid.graph, valid.start,
                                        valid.flags, length) == valid.y)
    chosen, best = single, hits(single)
    if gain[k] >= 4:
        pair = Model(int(vocab[off[:, k].argmax()]), int(vocab[on[:, k].argmax()]), k)
        score = hits(pair)
        if score >= best + 2:
            chosen, best = pair, score
    return chosen if 4 * best >= len(valid.y) else None


def fit(method, train, valid, length, rng):
    arity = train.graph.shape[2]
    if method in ('full', 'meet'):
        vocab = np.arange(arity**length)
        rows, words = (exhaustive if method == 'full' else meet)(train, length)
    elif method in ('local', 'random'):
        vocab = sampled(train, length, rng, method == 'local')
        ends = destinations(train.graph, train.start, vocab, length)
        rows, words = np.nonzero(ends == train.y[:, None])
    else:
        raise ValueError(method)
    counts = score_hits(train, rows, words, len(vocab))
    return choose(vocab, counts, valid, length), len(vocab)
