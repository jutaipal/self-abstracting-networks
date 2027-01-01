import json
import numpy as np
import sys
d=json.load(open(sys.argv[1]))
for shift in [False,True]:
    cases=[r for k,r in d.items() if (not k.endswith('_0'))==shift]
    print('shift',shift,'cases',len(cases),'left',sum(len(r['left']) for r in cases),
          'unique',sum(r['unique'] for r in cases))
    for key in cases[0]['arms']:
        a=np.array([r['arms'][key] for r in cases])
        b=np.array([r['arms']['layers_macro'] for r in cases])
        print(key, 'promoted',sum(a[:,1]>0),'W/T/L',sum(a[:,5]<b[:,5]),sum(a[:,5]==b[:,5]),
              sum(a[:,5]>b[:,5]),'large',int(a[:,6].sum()),'work',int(a[:,10].sum()),int(a[:,11].sum()),
              'rmse',np.round(a[:,5],4))
    if shift: continue
    for key in cases[0]['contrasts']:
        x=np.array([r['contrasts'][key] for r in cases])
        print(key,'test %',np.round(100*x[:,2],2),'all stages better',sum((x<0).all(1)))
    for k in cases[0]['effects']:
        x=np.array([r['effects'][k] for r in cases]).reshape(-1,3)
        print(k,'W/T/L',sum(x[:,2]<0),sum(x[:,2]==0),sum(x[:,2]>0),'range %',
              np.round(100*np.array([x[:,2].min(),x[:,2].max()]),2),'all stages better',sum((x<0).all(1)))
