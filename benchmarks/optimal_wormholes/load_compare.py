"""Cross-language checks. Compare action IDs, abstentions and retained forms."""
from pathlib import Path
import sys
from load_test import table

def run(out):
    assert (out/'brute.txt').read_bytes()==(out/'rules.txt').read_bytes()
    live=(out/'answers.txt').read_text().splitlines()
    expected=[]
    for r in table(out/'locked.tsv'):
        if r['method']=='joint':
            expected.append('_'.join(r[k] for k in ('job','B','level'))+' '+
                ' '.join(r[k] for k in ('paid','source','keep','bits','sse','run')))
    assert len(expected)==216 and expected==live
    print('All 12 rule tables match ordered exhaustive minimisation over 64^3 choices each.')
    print('216/216 joint outcomes match, including screen abstentions.')
if __name__=='__main__':run(Path(sys.argv[1]))
