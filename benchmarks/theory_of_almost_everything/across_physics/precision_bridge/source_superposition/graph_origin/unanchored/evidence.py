"""Wire record for two bounded readings. Public four hypotheses, instruments and precision."""
from instrument import ACTIONS,METERS,Search,generate,EPS
from functools import lru_cache


def encode(words,levels,values):
    if len(words) not in (1,2) or not 4<=levels<=7 or len(values)!=levels*len(words):
        raise ValueError("bad transcript")
    return str(len(words)-1)+format(levels-4,"02b")+"".join(words)+values


@lru_cache(None)
def registry():
    labels,probes = generate()
    return labels,{(p.word,p.sensor):p for p in probes}


def recover(bits):
    index = 0
    def take(n):
        nonlocal index
        index += n
        if index>len(bits):
            raise ValueError("truncated transcript")
        return int(bits[index-n:index],2)
    count = take(1)+1
    width = take(2)+4
    labels,library = registry()
    batch = []
    for i in range(count):
        word = tuple(take(4) for _ in range(take(2)))
        sensor = take(5)
        batch.append(library[word,sensor])
    readings = [(take(width)+.5)*2**(1-width)-1 for i in range(count)]
    if index!=len(bits):
        raise ValueError("trailing bits")
    return Search.compatible(labels,batch,readings,radius=EPS+2**-width)
