"""Export an exact deployed linear PWMNet as text (trimmed effective PFM + readout)."""
import argparse,json
from pathlib import Path
import torch as T
from dream_scale import PWMNet,bank_tensor
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('checkpoint');ap.add_argument('out');args=ap.parse_args()
    d=T.load(args.checkpoint,map_location='cpu',weights_only=True);s=d['state_dict'];mode='shared' if len(s['raw_alpha'])==1 else 'motif'
    if d['name']=='fixed':mode='fixed'
    base,w=bank_tensor(d['pfms'],'cpu');leash=.1 if 'leash' in d['name'] else 0.
    m=PWMNet(base,w,mode,leash,n_bg=len(s['mean'])-len(w));m.load_state_dict(s)
    with T.no_grad():
        p=m.p();pa=m.alpha_p()
        result={'model':d['name'],'base_order':'ACGT','background_k':next(k for k in range(1,9) if sum(4**j for j in range(1,k+1))==len(s['mean'])-len(w)),'motifs':d['motifs'],'alpha':m.alpha().tolist(),'pfm_alpha':[pa[j,:wi].tolist() for j,wi in enumerate(w)],'pfm_effective':[p[j,:wi].tolist() for j,wi in enumerate(w)],'activation':'expm1(clip(max_over_both_strands(log_odds),0,5))','feature_mean':m.mean.tolist(),'feature_std':m.std.tolist(),'readout_weight':m.fc.weight.flatten().tolist(),'readout_bias':m.fc.bias.item(),'target_mean':d['target_mean'],'target_std':d['target_std']}
    Path(args.out).write_text(json.dumps(result,separators=(',',':'))+'\n')
