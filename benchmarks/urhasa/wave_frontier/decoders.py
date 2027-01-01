"""Each standalone function consumes structured fields and returns one output bit."""
def iterate(x, n, rule):
    row = [(x >> i) & 1 for i in range(2*n + 1)]
    for _ in range(n):
        row = [(rule >> (a + 2*b + 4*c)) & 1 for a,b,c in zip(row,row[1:],row[2:])]
    return row[0]


def algebra(x, inv, ids):
    return inv ^ (sum((x & m) == m for m in ids) % 2)


def sets(x, inv, ids):
    cubes = [(m,v) for m in range(32) for v in range(32) if m & v == v]
    return inv ^ any((x & cubes[i][0]) == cubes[i][1] for i in ids)


def geometry(x, inv, ids):
    return inv ^ any((x ^ (i//6)).bit_count() <= i%6 for i in ids)
