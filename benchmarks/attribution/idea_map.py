"""Generate the evidence trail for both minimal bases."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
report=json.loads((here/'idea_results.json').read_text())
ledger=json.loads((here/'attribution.json').read_text())
rows={x["id"]:x for x in ledger["records"]}
lines=['# Which ideas are needed and who contributed them?', '',
       '[How the minimum is defined](IDEA_BASIS.md) · [Detailed basis](#detailed-basis) · [Broad basis](#broad-basis) · [Underlying source index](INDEX.md)', '',
       'A numbered row is a requirement. Pick one of the options with that number. A **required** entry is the only provider of a witness. A **selected** entry minimises description length. A **tie** has the same cost as the selection, and **alternative** preserves the count while costing more bits. The linked acts tell you which roles were actually recorded. Two people linked to the same option can have different roles. The options are interchangeable only for this summary.', '',
       'A witness is one capability in one research group that no other numbered row can supply. The action lists are interpreted features. An option can supply additional capabilities to other groups. The cost includes the feature set and its group destinations. Common vocabulary and decoder costs appear in the report.', '']
for resolution in ['detailed','broad']:
    d=report[resolution]
    a=d['candidates']
    score=d['codecs']['subset']
    lines.extend(['## '+resolution.title()+' basis','',
                  str(d['positive']['minimum'])+' requirements, '+str(len(d['positive']['forced']))+' with one option each. The order follows the recorded group that witnesses the requirement.'])
    group=''
    for number,(clause,options) in enumerate(zip(d['positive']['certificate'],score['optimal_options']),1):
        g,t=clause['cell']
        name=d['groups'][g]
        if group!=name:
            group=name
            lines.extend(['', '### '+group.title(), '', '| No. | Status and bits | Required capability | Contribution and evidence |', '|---:|---|---|---|'])
        for k in sorted(clause['options'],key=lambda j:(j!=options[0],j)):
            item=a[k]
            status=('required' if len(clause['options'])==1 else 'selected' if k==options[0]
                    else 'tie' if k in options else 'alternative')
            credit=[]
            for i in item['records']:
                x=rows[i]
                proof=x['evidence'][0]
                loc=ledger['sources'][proof['ref']]['url']+f"#L{proof['first']}-L{proof['last']}"
                who=x['actor']+' · '+x['role'].replace('_',' ')
                credit.append(f"[{who}]({loc}) {x['claim']} (`{i}`)")
            details=', '.join(f.replace('_',' ') for f in item['actions'])
            witness=d['vocab'][t].replace('_',' ')
            desc='<br>'.join(credit)+'<br>Features — '+details+'.'
            lines.append(f"| {number} | **{status}** · {score['prices'][k]} bits | {witness} | {desc} |")
    lines.append('')
(here/'IDEA_MAP.md').write_text('\n'.join(lines)+'\n')
