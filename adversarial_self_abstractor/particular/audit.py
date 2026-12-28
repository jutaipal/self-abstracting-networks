"""Fixed 4096 extra paired null trials. Save seed, selected pair and exact p."""
from pilot import trial
import csv

with open('nulls.csv','w') as out:
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['seed','null_top','null_p','perm_top','perm_p'])
    for seed in range(283201,287297):
        row = [seed]
        for mode in ('null','perm'):
            r = trial(seed, mode)
            row.extend([r['top'],r['p']])
        writer.writerow(row)
