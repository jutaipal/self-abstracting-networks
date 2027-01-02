"""A sample envelope of relevant score differences, learned without labels."""
import struct
import sys
from pathlib import Path
import numpy as np
from . import data, codec, reader, gate, protected
from .score import references
from .freeze import all_logits


def calibrate(out):
    rows = {}
    for group in data.GROUPS:
        info,_,nets = references(out,group)
        d,meta = data.data(group)
        assert meta['ids']==info['ids']
        core = [codec.trim(m,7) for m in nets]
        stats = {}
        for k in ('donor_train','donor_validation'):
            x = d[k][0]
            diff = all_logits(nets,x).astype(float)-all_logits(core,x)
            stats[k] = np.ptp(diff,axis=-1).max(1).tolist()
        stats['threshold'] = max(max(stats[k]) for k in ('donor_train','donor_validation'))
        stats['code'] = info['gates']['p7']['learned']['code']
        rows[group] = stats
        print(group,stats['threshold'],flush=True)
    data.save(out/'envelope.json',rows)


def build(info,nets,stats):
    packets,prices = {},{}
    fee = codec.fee(codec.prefix_reader,reader,gate,protected)
    for f in (11,15):
        blob,detail = codec.nested(nets,7,f,info['book'])
        direct,_ = codec.nested(nets,f,f,info['book'])
        prices['direct'+str(f)] = codec.price(direct,codec.common('direct'))
        for mode in ('combined','range'):
            code = bytes.fromhex(stats['code']) if mode=='combined' else b''
            packet = struct.pack('<dB',stats['threshold'],len(code))+code+blob
            key = mode+str(f)
            prices[key] = codec.price(packet,fee,graph=len(blob),detail=detail,
                                      routing=9+len(code))
            packets[key] = packet,f
    return packets,prices


if __name__=='__main__':
    calibrate(Path(sys.argv[1]))
