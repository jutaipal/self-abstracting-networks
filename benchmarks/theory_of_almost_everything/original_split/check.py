"""Independent exhaustive finite checks, standard library only. No sampling."""
from itertools import product, groupby
import csv

if not __debug__:
    raise RuntimeError("Do not disable the verification assertions")

# Public addresses follow this order. Sibling slots can have different sizes.
addresses = [format(i, "02b") for i, n in enumerate((4, 4, 4, 3)) for _ in range(n)]
truth = "AAAAAAAABBBBCCC"
alphabet = "ABCD"
word = dict(zip(alphabet, ("00", "01", "10", "11")))


def generate(depth):
    yield from alphabet
    if depth:
        children = tuple(generate(depth - 1))
        yield from product(children, repeat=2)


def header(tree):
    if isinstance(tree, str):
        return "0" + word[tree]
    return "1" + header(tree[0]) + header(tree[1])


def predict(tree, address):
    for bit in address:
        if isinstance(tree, str):
            return tree
        tree = tree[int(bit)]
    return tree


def decode(bits):
    def read(depth):
        if next(stream) == "0":
            return letter()
        assert depth > 0
        return read(depth-1), read(depth-1)

    def letter():
        return alphabet[int(next(stream) + next(stream), 2)]

    stream = iter(bits)
    if next(stream) == "0":
        answers = [letter() for _ in addresses]
    else:
        tree = read(2)
        answers = [letter() if next(stream) == "1" else predict(tree, a)
                   for a in addresses]
    assert next(stream, None) is None
    return "".join(answers)


def check_code():
    raw = "0" + "".join(word[l] for l in truth)
    assert len(raw) == 31 and decode(raw) == truth
    trees = tuple(generate(2))
    headers = sorted("1" + header(t) for t in trees)
    assert len(headers) == 404
    assert all(not b.startswith(a) for a, b in zip(headers, headers[1:]))
    costs = {}
    with open("plans.tsv", "w", newline="") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n")
        wr.writerow(("header", "leaves", "prediction", "wrong", "lossless_bits"))
        for tree in trees:
            prefix = "1" + header(tree)
            leaves = len(prefix) // 4
            pred = "".join(predict(tree, a) for a in addresses)
            wrong = [i for i, (x, y) in enumerate(zip(pred, truth, strict=True)) if x != y]
            prices = []
            for e in range(len(addresses) + 1):
                # All repairs cost two extra bits. Skip up to e wrong positions.
                fix = set(wrong[e:])
                bits = prefix + "".join("1" + word[y] if i in fix else "0"
                                         for i, y in enumerate(truth))
                decoded = decode(bits)
                assert sum(x != y for x, y in zip(decoded, truth, strict=True)) == min(e,len(wrong))
                prices.append(len(bits))
                key = (e, leaves)
                costs[key] = min(costs.get(key, 1000), len(bits))
            wr.writerow((prefix, leaves, pred, len(wrong), prices[0]))
    with open("prices.tsv", "w", newline="") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n")
        wr.writerow(("allowed_errors", "one", "two", "three", "four", "raw", "winners"))
        for e in range(16):
            row = [costs[e, k] for k in range(1, 5)]
            assert row == [4*k + 15 + 2*max(0,miss-e)
                           for k,miss in enumerate((7,3,0,0),1)]
            assert min(row) < len(raw)
            winners = [k for k, v in enumerate(row,1) if v == min(row)]
            assert winners == [k for k, good in enumerate((e >= 5, 1 <= e <= 5, e <= 1), 1) if good]
            wr.writerow((e,*row,len(raw),",".join(map(str,winners))))
    # Enlarged grammar only. Tree headers retain 1. Runs use 01, raw uses 00.
    packet = "01" + "".join(format(len(list(g)), "04b") + word[l] for l,g in groupby(truth))
    assert packet == "01100000010001001110"
    restored = "".join(alphabet[int(packet[i+4:i+6], 2)] * int(packet[i:i+4],2)
                       for i in range(2, len(packet), 6))
    assert restored == truth and len(packet) == 20
    print("404 trees, 6464 verified tree packets, direct table and alternate 20-bit run packet")


def check_cut():
    total = 0
    for n in range(2, 9):
        for tag in product(range(2), repeat=n):
            if len(set(tag)) != 2:
                continue
            best = min(sum(d[b] != i for i,b in enumerate(tag))
                       for d in product(range(n),repeat=2))
            assert best == n - 2
            exact = {tuple(d[b] for b in tag) for d in product(range(2),repeat=2)}
            assert len(exact) == 4
            for target in product(range(2),repeat=n):
                same = all(len({y for b,y in zip(tag,target) if b == c}) == 1 for c in range(2))
                assert (target in exact) == same
            total += 1
    print(total, "nonconstant cuts on 2 through 8 states, all state decoders and Boolean questions")


if __name__ == "__main__":
    check_code()
    check_cut()
