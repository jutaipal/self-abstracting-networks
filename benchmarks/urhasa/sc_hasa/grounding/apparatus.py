"""Experimental apparatus. The policy only receives the two marker bits."""
import random
from dataclasses import replace

from san.visionary.semantic_composer import SemanticComposer, StructuralConcept
from san.hasa.frame_consolidator import ProofRoute, frame_supports_route
from san.hasa.urhasa import Op, Language


SEEDS=range(91031,91043)
PATHS=6


def stream(seed, label):
    return random.Random(f"anonymous/{seed}/{label}")


def nonce(rng):
    return "v"+format(rng.getrandbits(96),"024x")


def concept(rng):
    return StructuralConcept(nonce(rng),"probe","continuous","slow_macro","linear_arc",
                             rng.random(),rng.random(),rng.random(),
                             macro_invariants=(nonce(rng),),injectable_motifs=(nonce(rng),))


def world(seed, mirror):
    slots = list(range(PATHS))
    stream(seed,"layout").shuffle(slots)
    modes = ["contrast_peel","nested_inject"]
    if stream(seed,"order").randrange(2)^mirror:
        modes.reverse()
    return slots, modes


def readout(slots, mode, mask, rng, modifiers=True):
    # Populate all fields, replacing filler by the same fresh sentinel only
    # where the intervention requests it. This code never branches on mode.
    instrument = SemanticComposer()
    probe = nonce(rng)
    fields = [nonce(rng) for _ in slots]
    for i,slot in enumerate(slots):
        if mask & (1<<i):
            fields[slot] = probe
    a,b = [replace(concept(rng),macro_invariants=(fields[i],),injectable_motifs=(fields[i+1],))
           for i in (0,2)]
    for i,key in enumerate(("masterpiece_archetype","kintsugi"),4):
        instrument.register(replace(instrument.library[key],macro_invariants=(fields[i],)))
    bp = instrument.compose(base=a,inject=[b],mode=mode,target_medium="science",
                            use_masterpiece_vector=modifiers,use_kintsugi_vector=modifiers)
    # A lexical presence detector, without looking at marker contexts or template names.
    hit = int(any(probe in line for line in bp.locked_crystal_invariants + bp.nested_injection_rules))
    return hit,tuple(bp.target_vector_7d)


def paired(seed, mirror, label, *, modifiers=True, reverse=False):
    slots,modes=world(seed,mirror)
    if reverse:
        modes.reverse()
    def observe(mask):
        # Both arms receive exactly the same nuisance inputs. No shared instrument state.
        return tuple(readout(slots,mode,mask,stream(seed,f"{label}/{mask}"),modifiers)[0]
                     for mode in modes)
    return observe


def route(assignment):
    return ProofRoute("opaque","verification",assignment,1,0)


def target():
    requirement = route({"a":False,"b":False})
    def check(x,y):
        return int(frame_supports_route({"a":bool(x),"b":bool(y)},requirement))
    return Language.finite("H-ASA",(0,1),[Op("test",2,check)])
