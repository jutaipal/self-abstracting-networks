"""Independent simulator. No designer imports, response vectors or model fitting."""
import numpy as np

SEEDS = (710231, 710299)
SIZES = (128, 1024)
REPEATS = 64
TARGETS = ["null"] + [a+r for a in "xyp" for r in ("G","O","I","GO","select")]


def press(word, x, y):
    # The reset swaps the two fresh bits into x,y leaving prepared z=0.
    z = np.zeros_like(x)
    for pulse in word:
        if pulse == "U":
            y, z = 1-z, y
        elif pulse == "V":
            x, y = 1-y, x
        else:
            p = np.array(list(map(int, pulse)))
            assert sorted(p) == [0,1,2,3]
            x, y = np.divmod(p[x*2+y], 2)
    return z


def place(axis, bit, pad):
    if axis == "x":
        return bit, pad
    if axis == "y":
        return pad, bit
    assert axis == "p"
    return pad, pad ^ bit


def schedules(batch):
    for extra in (False,True):
        for probe in batch:
            for arm in probe["arms"]:
                if extra:
                    arm = arm[:2].translate(str.maketrans("+-","-+"))+arm[2]
                yield probe["word"], arm


def parameters(target, rep):
    reverse = rep % 2
    flips = 2-(rep//2)%3 if target[1:] in ("G","O","I") else 0
    return reverse, flips


def simulate(seed, n, target, commands, copy=False):
    """One independent PCG64 stream per size, panel, replication and arm.
    copy=True couples the observer-side counterfeit to a field world.
    """
    j = TARGETS.index(target)
    count = np.empty((REPEATS,len(commands)), dtype=int)
    for rep in range(REPEATS):
        reverse, flips = parameters(target, rep)
        for k, (word,arm) in enumerate(commands):
            rng = np.random.Generator(np.random.PCG64([seed,n,j,rep,k]))
            draws = rng.integers(8, size=(7,n), dtype=np.uint8)
            # Delivered signs are latent. No perfect replay.
            g, o, i = [(draws[t]<2) ^ (c=="+") for t,c in enumerate(arm)]
            pad = draws[3] < 4
            if target == "null":
                x, y = pad, draws[4] < 4
            else:
                if copy:
                    # The observer receives a copy of the G command and
                    # uses its own biased coin. No input from the field.
                    assert target[1:] == "G"
                    bit = (draws[0] >= 2) if arm[0]=="+" else (draws[0] < 2)
                else:
                    bit = {"G":g, "O":o, "I":i, "GO":g ^ o,
                           "select":np.where(draws[5]<4,g,o)}[target[1:]]
                bit = bit ^ (draws[6]<flips) ^ bool(reverse)
                x,y = place(target[0], bit, pad)
            count[rep,k] = press(word, x.astype(int), y.astype(int)).sum()
    return count


def permute(seed, n, target, count):
    # Exact hypergeometric shuffle of individual binary observations
    # within each replicate, word and panel. Preserve total ones and n.
    rng = np.random.Generator(np.random.PCG64([seed,n,TARGETS.index(target),991]))
    out = np.empty_like(count)
    for start in range(0,count.shape[1],4):
        ones = count[:,start:start+4].sum(axis=1)
        for j in range(3):
            out[:,start+j] = rng.hypergeometric(ones,(4-j)*n-ones,n)
            ones -= out[:,start+j]
        out[:,start+3] = ones
    assert np.array_equal(out.reshape(-1,4).sum(1),count.reshape(-1,4).sum(1))
    return out
