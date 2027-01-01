"""Mask one coarse transition at a time. No fitted parameters or random draws."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import csv
import json
import sys

HERE = Path(__file__).resolve().parent


def predict(f, seen, value):
    """No access to the other output, or to any full-table compatibility flag."""
    possible = set()
    for p in product(range(2), repeat=4):
        if sum(p) != 2:
            continue
        if any(p[f[x]] != value for x in range(4) if p[x] == seen):
            continue
        missing = {p[f[x]] for x in range(4) if p[x] != seen}
        if len(missing) == 1:
            possible.update(missing)
    return ''.join(map(str, sorted(possible)))


def detector():
    """Withhold the second reading. Enumerate all orders and representatives."""
    pairs = [(0, 4), (1, 5), (2, 6), (3, 7), (8, 9)]
    history = json.loads((HERE / 'out/histories.json').read_text())['unordered']
    edges = {frozenset(e) for e in history['edges'] + history['extra']}
    free, linked = Counter(), Counter()
    for choice in product(*pairs):
        for h in permutations(choice):
            count = sum(x % 2 for x in h)
            free[count] += 1
            if all(frozenset(e) in edges for e in zip(h, h[1:])):
                linked[count] += 1
    assert free == {2: 1920, 3: 1920} and linked == {2: 2, 3: 8}
    return dict(sensor=free, sensor_plus_graph=linked)


def main():
    # First issue all predictions. Only then access the complete tables to score.
    answers = {(''.join(map(str, f)), i, str(v)): predict(f, i, v)
               for f in product(range(4), repeat=4)
               for i, v in product(range(2), repeat=2)}
    assert len(answers) == 1024
    dst = Path(sys.argv[1])
    dst.mkdir(exist_ok=True, parents=True)
    with (dst / 'predictions.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['fine', 'seen_input', 'seen_output', 'possible_other_outputs'])
        for key, result in answers.items():
            writer.writerow([*key, result or 'none'])

    with (HERE / 'out/tables.tsv').open() as stream:
        tables = list(csv.DictReader(stream, delimiter='\t'))
    assert len(tables) == len({(r['fine'], r['coarse']) for r in tables}) == 1024
    counts = {'all_pairs': Counter(), 'compatible_pairs': Counter()}
    for row in tables:
        f, g = row['fine'], row['coarse']
        compatible = int(row['bridges']) > 0
        for i in range(2):
            choices = answers[f, i, g[i]]
            target = g[1-i]
            assert compatible == (target in choices)
            for label, stats in counts.items():
                if label == 'compatible_pairs' and not compatible:
                    continue
                stats['cases'] += 1
                stats['rejected'] += int(not choices)
                stats['ambiguous'] += int(len(choices) == 2)
                if len(choices) == 1:
                    stats['issued'] += 1
                    stats['correct'] += int(target == choices)
                    stats['copy_correct_at_same_coverage'] += int(target == g[i])
                    stats['flip_correct_at_same_coverage'] += int(target != g[i])
    for stats in counts.values():
        assert stats['issued'] + stats['ambiguous'] + stats['rejected'] == stats['cases']
    assert counts['all_pairs']['correct'] * 2 == counts['all_pairs']['issued']
    assert counts['compatible_pairs']['correct'] == counts['compatible_pairs']['issued']
    report = dict(masked_update=counts, detector=detector())
    text = json.dumps(report, indent=2, sort_keys=True)
    (dst / 'summary.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
