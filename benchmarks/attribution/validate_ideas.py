"""Independent checks and sensitivity to contextual links. No existing SAN code is changed."""
import argparse
import hashlib
from itertools import chain
import json
from pathlib import Path
import zlib

from attribution import Ledger
from idea_basis import (ROOT, inputs, feature_table, null_minimum, check)
from idea_credit import shapley
from idea_codec import recompose, read_stream, CODES, price


def tightened(book,scope,omit):
    ans={}
    for g in scope:
        stack=list(book.outputs[g])
        seen=set()
        while stack:
            i=stack.pop()
            if i in seen:
                continue
            seen.add(i)
            stack.extend(e["to"] for e in book.rows[i]["links"] if e["kind"] not in omit)
        ans[g]=seen
    return ans


def verify():
    orig=(ROOT/"attribution.json").read_bytes()
    untouched=Ledger(json.loads(zlib.decompress(zlib.compress(orig,9))))
    codes,scope=inputs(untouched)
    actor={i:x["actor"] for i,x in untouched.rows.items()}
    omit=json.loads((ROOT/"preamble_results.json").read_text())["link_sensitivity"]["without_weak"]["omitted"]
    tight=tightened(untouched,scope,set(omit))
    results=json.loads((ROOT/"idea_results.json").read_text())
    out={"removed_links":omit}
    for fine,name in [(False,"broad"),(True,"detailed")]:
        raw=(ROOT/("ideas_"+name+".bin")).read_bytes()
        # The SC reconstruction itself takes no source material.
        rebuilt=recompose(raw)
        q=results[name]
        views=feature_table(codes,scope,fine)
        for g in scope:
            answer=sorted(set(chain.from_iterable(views.get(i,()) for i in scope[g])))
            check(answer==rebuilt[g]==q["targets"][g],"wrong SC group")
        check(hashlib.sha256(raw).hexdigest()==q["codecs"][q["best_structural"]]["sha256"],
              "payload digest")
        # Read the lower bound as a list of independently required cells. Rebuild
        # provider sets directly from row content and original memberships.
        cert=q["positive"]["certificate"]
        alternatives=[]
        used=set()
        for c in cert:
            g,t=c["cell"]
            group=q["groups"][g]
            token=q["vocab"][t]
            observed={views[k] for k in scope[group] if token in views.get(k,())}
            options={frozenset(q["candidates"][idx]["actions"]) for idx in c["options"]}
            check(observed and options==observed and not options&used,"packing witness")
            used.update(options)
            alternatives.append(options)
        check(len(cert)==q["positive"]["minimum"],"wrong lower bound")
        vocab,names,_,items=read_stream(raw)
        check(len(cert)==len(items),"unattained lower bound")
        for idx,route in items:
            pattern=frozenset(vocab[j] for j in idx)
            check({names[j] for j in route}=={g for g,s in scope.items()
                  if any(views.get(i)==pattern for i in s)},"route mismatch")
        for opt in q["codecs"]["subset"]["optimal_options"]:
            check(all(k in used for k in [frozenset(q["candidates"][j]["actions"]) for j in opt]),
                  "unsupported template")
        # Validate every marginal by regenerating the code and independently decoding
        # all 512 coalitions for the main 15-output task.
        check(shapley(views,scope,actor,confirm=True)==q["table_mdl"],"coalition replay")
        reduced=feature_table(codes,tight,fine)
        control=shapley(reduced,tight,actor)
        out[name]=dict(n_records=len(reduced),n_min=null_minimum(reduced,tight),
                       tight_link_contributions=control,verified_coalitions=len(q["table_mdl"]["conditional_bits"]),
                       reconstructed_outputs=len(rebuilt),packing_bound=len(cert))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    record=verify()
    path=ROOT/"idea_checks.json"
    if args.write:
        path.write_text(json.dumps(record,indent=1,sort_keys=True)+"\n")
    else:
        check(json.loads(path.read_text())==record,"verification changed")
    print("Both resolutions passed")
