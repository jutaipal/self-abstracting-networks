"""Vela, an optional acoustic feedback layer over the original rehearsal bank."""
from pathlib import Path
import json
import numpy as np
from .controls import Controls, LEXICON

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE/'vela_results'/'vela.json'
OLD = HERE/'results'/'bank.json'
VOWELS = tuple(LEXICON)
CONSONANTS = ('l','r','m','w')
ORIGINAL = (1.,1.,28)


class Vela:
    """The correction layers can be peeled back independently, without refitting."""
    def __init__(self, rounds=(), motion=(), base=None, source=ORIGINAL):
        self.source = tuple(source)
        air,tilt,n = self.source
        if not (0<=air<=2 and 0<=tilt<=2 and isinstance(n,int) and 1<=n<=64):
            raise ValueError('invalid source')
        self.base = Controls.load(OLD) if base is None else base
        self.rounds, self.motion = tuple(rounds), tuple(motion)
        for edits,shape in [(self.rounds,(5,48)),(self.motion,(4,12,48))]:
            for layer in edits:
                if layer.shape!=shape or not np.isfinite(layer).all():
                    raise ValueError('invalid correction layer')
        self.v = dict(zip(LEXICON.values(),np.sum(self.rounds,axis=0))) if self.rounds else {}
        self.delta = dict(zip(CONSONANTS,np.sum(self.motion,axis=0))) if self.motion else {}

    def source_settings(self,onsets,nucleus):
        if nucleus not in LEXICON.values() or len(onsets)>1 or (onsets and onsets[0] not in CONSONANTS):
            return ORIGINAL
        return self.source

    def rollback(self, vowels=0, onsets=0, keep_source=False):
        if not 0<=vowels<=len(self.rounds) or not 0<=onsets<=len(self.motion):
            raise ValueError('layer outside saved history')
        return Vela(self.rounds[:vowels],self.motion[:onsets],self.base,
                    self.source if keep_source else ORIGINAL)

    @classmethod
    def for_singing(cls):
        """Use learned onset motion only. Leave isolated vowel spectra and source unchanged."""
        full = cls.load()
        return full.rollback(onsets=len(full.motion))

    def apply(self,grid,t,onsets,nucleus,nuc_end,reference):
        out = self.base.apply(grid,t,onsets,nucleus,nuc_end,reference)
        if len(onsets)>1 or (onsets and onsets[0] not in CONSONANTS):
            return out
        if nucleus in self.v:
            out += self.v[nucleus][:,None]*np.clip((nuc_end-t)/.055,0,1)
        if onsets and self.delta:
            # Match the original interpolation grid, not the note's total duration.
            m = self.delta[onsets[0]]
            delta = np.array([np.interp(t,np.linspace(0,.16,len(m)),c) for c in m.T])
            out += delta*np.clip((.16-t)/.045,0,1)
        return out

    def save(self,path):
        d = dict(schema=1, source=self.source, vowels=[a.tolist() for a in self.rounds],
                 motion=[a.tolist() for a in self.motion])
        Path(path).write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')

    @classmethod
    def load(cls,path=DEFAULT_PATH):
        d = json.loads(Path(path).read_text())
        if d['schema']!=1:
            raise ValueError('unknown Vela bank')
        return cls([np.asarray(a) for a in d['vowels']],[np.asarray(a) for a in d['motion']],
                   source=d.get('source',ORIGINAL))
