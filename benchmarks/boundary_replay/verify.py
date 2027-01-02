"""Rebuild compact deployments and profile paired cold and warm execution."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np
from . import reader, protected, codec, data, stress
from .score import references
from .freeze import all_logits
from .envelope import build


def clock(fn):
    fn()
    ms = []
    for _ in range(9):
        start = perf_counter_ns()
        fn()
        ms.append((perf_counter_ns()-start)*1.e-6)
    return dict(ms=ms,median=float(np.median(ms)))


def verify(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    times,observations = {},{}
    envelope = json.loads((root/'envelope.json').read_text())
    for group in data.GROUPS:
        info,direct,nets = references(root,group)
        packets,prices = build(info,nets,envelope[group])
        packet = packets['combined15'][0]
        (dest/(group+'.bin')).write_bytes(packet)
        expected = data.fetch(root/(group+'_stress.json.gz'))
        assert expected['prices']==prices
        sets,_ = data.data(group)
        views,y,ids,_ = stress.stimuli(sets)
        assert ids==expected['kept']
        graph,_ = codec.nested(nets,15,15,info['book'])
        def always():
            pairs,_,_ = reader.unpack_graph(graph)
            return all_logits([m for m,_ in pairs],x)
        observations[group] = {}
        for tag,x in views.items():
            stored = expected['views'][tag]
            truth = all_logits(nets,x)
            native = np.stack([net.logits(x) for net in nets])
            scores,flag,used = protected.run(packet,x)
            assert codec.sha(scores.tobytes())==stored['rows']['combined15']['hash']
            assert np.packbits(flag).tobytes().hex()==stored['rows']['combined15']['mask']
            assert codec.sha(always().tobytes())==stored['direct']['15']['hash']
            def nll(z):
                return np.logaddexp.reduce(z.astype(float),axis=2)-z[:,np.arange(len(x)),y]
            delta = nll(scores)-nll(truth)
            observations[group][tag] = dict(
                native_changes=int((scores.argmax(2)!=native.argmax(2)).sum()),
                native_reference_changes=int((truth.argmax(2)!=native.argmax(2)).sum()),
                per_net_nll_delta=delta.mean(1).tolist(),
                worst_case_nll_increase=float(delta.max()),
                nll_worse_count=int((delta>0).sum()),
                used=used, n=int(flag.size),calls=int(flag.sum()))
        x = views['ordinary']
        # Same arithmetic kernel, all eight models, no teacher evaluation on the routed path.
        times[group] = dict(
            float32_unpack_and_run=clock(lambda:all_logits(reader.decode_collection(direct),x)),
            compact_unpack_and_run=clock(lambda:protected.run(packet,x)),
            direct15_unpack_and_run=clock(always),
            float32_resident=clock(lambda:all_logits(nets,x)))
        print(group, {k:round(t['median'],3) for k,t in times[group].items()}, flush=True)
    data.save(dest/'checks.json',observations)
    data.save(dest/'timings.json',times)


if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
