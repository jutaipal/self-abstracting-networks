"""Check the integration catalogue and provenance file paths; standard library only."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / 'benchmarks/catalogue.json').read_text())
seen = set()
for row in rows:
    assert row['id'] not in seen, row['id']
    seen.add(row['id'])
    for key in ('note', 'code', 'results'):
        if key in row:
            path = ROOT / row[key]
            assert path.is_file(), (row['id'], key, path)
print(f'Checked {len(rows)} benchmark entries; all declared paths exist.')
