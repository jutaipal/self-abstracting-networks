"""Ground a learned acoustic hierarchy in paired training labels after fitting."""
import json
from pathlib import Path
import numpy as np

# Lexicon bindings only. No hand-specified L/R or M/W acoustic differences.
LEXICON = dict(a='ah',e='eh',i='iy',o='oh',u='oo')


def means(model,x,labels,*,depth=3,rank=None):
    predicted = model.project(x,depth=depth,rank=rank)
    labels = np.asarray(labels)
    if len(labels)!=len(x):
        raise ValueError("one training label per example required")
    return {k:predicted[labels==k].mean(0) for k in sorted(set(labels))}


class Controls:
    """Frozen control bank, with neither audio nor a per-example detail channel."""
    def __init__(self,onsets,vowels):
        self.onsets = {k:np.asarray(v,float) for k,v in onsets.items()}
        self.vowels = {k:np.asarray(v,float) for k,v in vowels.items()}
        for v in self.onsets.values():
            if v.ndim!=2 or v.shape[1]!=48 or len(v)<2 or not np.isfinite(v).all():
                raise ValueError("invalid onset grid")
        for v in self.vowels.values():
            if v.shape!=(48,) or not np.isfinite(v).all():
                raise ValueError("invalid vowel grid")

    @classmethod
    def ground(cls,onsets,vowels):
        # Remove shared timbre to avoid applying the glottal tilt twice.
        pooled = np.mean(list(onsets.values()),axis=0)
        diffs = {k:v-pooled for k,v in onsets.items()}
        pooled_v = np.mean(list(vowels.values()),axis=(0,1))
        colour = {LEXICON[k]:v.mean(0)-pooled_v for k,v in vowels.items()}
        return cls(diffs,colour)

    def save(self,path):
        obj = {k:{s:v.round(8).tolist() for s,v in getattr(self,k).items()}
               for k in ("onsets","vowels")}
        Path(path).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')

    @classmethod
    def load(cls,path):
        return cls(**json.loads(Path(path).read_text()))

    def apply(self,grid,t,onsets,nucleus,nuc_end,reference):
        # Defer unsupported clusters, diphthongs and codas to the existing renderer.
        if len(onsets)>1 or (onsets and onsets[0] not in self.onsets):
            return grid
        out = grid.copy()
        if nucleus in self.vowels:
            # Replace the old vowel contrast with the learned one, retaining
            # the onset-independent spectral slope provided by the caller.
            active = np.clip((nuc_end-t)/.055,0,1)
            target = reference+np.clip(self.vowels[nucleus],-2,2)
            out += (target[:,None]-out)*active
        if onsets:
            delta = self.onsets[onsets[0]]
            p = np.clip(t/.16,0,1)*(len(delta)-1)
            lo = p.astype(int)
            u = (p-lo)[:,None]
            motion = delta[lo]*(1-u)+delta[np.minimum(lo+1,len(delta)-1)]*u
            taper = np.clip((.16-t)/.045,0,1)
            out += np.clip(motion.T,-2,2)*taper
        return out
