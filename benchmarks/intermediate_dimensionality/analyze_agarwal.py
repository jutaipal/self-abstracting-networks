import numpy as np, pandas as pd
d = pd.read_csv('agarwal_results/agarwal_summary.csv'); real = d[d.shuffled_y == 0]
m = real.pivot_table(index=['n_train', 'seed'], columns='arm', values='mean_r')
m.groupby('n_train').agg(['mean', 'std']).round(4).to_csv('agarwal_results/agarwal_means.csv')
C = [('free','leashed'),('fp_all','leashed'),('fp_all','fp_all_shuf'),('fp_all','fp_nofp'),('fp_atlas','fp_all'),
     ('fp_all_free','free'),('fp_all_free','fp_all_free_shuf'),('free_only','leashed')]
rows = []
for n in (4000, 30000):
    for a, b in C:
        x = (m.loc[n][a] - m.loc[n][b]).values
        rows.append((n, f'{a} - {b}', x.mean(), x.std(ddof=1) / np.sqrt(len(x)), int((x > 0).sum()), len(x)))
pd.DataFrame(rows, columns=['n_train', 'contrast', 'dr', 'se', 'n_pos', 'of']).round(5).to_csv('agarwal_results/agarwal_paired.csv', index=False)
print(pd.read_csv('agarwal_results/agarwal_paired.csv').to_string())
print(d[d.shuffled_y == 1].groupby(['n_train', 'arm']).mean_r.agg(['mean', 'min', 'max']).round(3).to_string())
