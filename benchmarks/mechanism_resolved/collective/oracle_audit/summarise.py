import csv
from statistics import mean

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter='\t'))

rows = read('metrics.tsv')
cov = read('coverage.tsv')
assert len(rows) == 30 and len(cov) == 480
for model in sorted(set(d['model'] for d in rows)):
    data = [d for d in rows if d['model'] == model]
    assert len(data) == 5
    def total(k):
        return sum(int(d[k]) for d in data)
    def avg(k):
        return round(mean(float(d[k]) for d in data), 6)
    print(model, total('recovered'), '/', total('total'), 'rare', total('rare_recovered'), '/', total('rare_total'),
          'mean skill', avg('rare_skill'), 'mean excess', avg('excess_mse'), 'mean null', avg('null_mse'))
    print('Rare recoveries', [(int(d['rare_recovered']), int(d['rare_total'])) for d in data])
for lo in range(1, 97, 24):
    block = [d for d in cov if lo <= int(d['rank']) < lo+24 and int(d['active'])]
    assert len(block) == 105
    print('Ranks', lo, 'to', lo+23, 'active families', len(block),
          'at least one hit', sum(int(d['selected_major_variants']) > 0 for d in block),
          'all variants in bank', sum(d['selected_major_variants'] == d['unique_major_variants'] for d in block))
for name, excess in [('discovered', 1.236529), ('known_pwm', .159400)]:
    row = next(d for d in rows if d['seed'] == '42006' and d['model'] == name)
    assert abs(float(row['excess_mse']) - excess) < .00001
