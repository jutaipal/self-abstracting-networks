"""SC binds supplied component names. urHASA searches the exact algebra of units."""
from fractions import Fraction as Q
import operator

from san.visionary import SemanticComposer, StructuralConcept
from san.hasa.urhasa import Language, Op, Writer, learn


def bind(base, injection):
    def component(name, fine):
        return StructuralConcept(name, 'science',
            'discrete_atomic' if fine else 'hierarchical',
            'fast_micro' if fine else 'slow_macro', 'branched_tree', .5, .5, .5)
    return SemanticComposer().compose(base=component(base, False),
        inject=[component(injection, True)], target_medium='science',
        context_gate='share one length scale across both components')


def join(plan):
    if plan.mode != 'nested_inject' or len(plan.injected_concepts) != 1:
        raise ValueError('expected a base plus one injected law')
    return plan.base_concept.name, plan.injected_concepts[0].name


def length(units):
    # Nullary generators are physical constants in the rational dimension
    # group. Equality here proves equal units, never equal numerical values.
    def zipop(fn):
        return lambda x,y: tuple(fn(a,b) for a,b in zip(x,y,strict=True))
    signatures = [Op(k, 0, lambda u=u:tuple(map(Q,u))) for k,u in units.items()]
    signatures += [Op('times',2,zipop(operator.add)), Op('over',2,zipop(operator.sub))]
    powers = dict(square=Q(2), cube=Q(3), root=Q(1,2), cbrt=Q(1,3),
                  fifth=Q(5), fourthroot=Q(1,4))
    for k,q in powers.items():
        signatures.append(Op(k,1,lambda a, q=q:tuple(q*t for t in a)))
    target = Language('units', signatures)
    source = Language('wanted', [Op('length',0,lambda: (Q(0),Q(1),Q(0)))])
    writer = learn(source, target, symbols=lambda n: (), max_ops=9,
                   budget=120000, rounds=2)
    if writer.missing:
        raise ValueError(('no length',units,writer.history[-1]))
    packet = writer.encode()
    replay = Writer.decode(packet,source,target,symbols=lambda n: ())
    expr = replay.write(('length',))
    assert target.evaluate(expr) == (0,1,0)
    def numeric(**values):
        def evaluate(t):
            k,*args = t
            if not args:
                return values[k]
            xs = [evaluate(a) for a in args]
            if k in powers:
                return xs[0]**float(powers[k])
            return {'times':operator.mul, 'over':operator.truediv}[k](*xs)
        return evaluate(expr)
    return numeric, dict(expr=expr, packet=packet, attempts=writer.history[-1].attempts,
                         stages=len(writer.history))


GAMMA = (Q(3,2), Q(8,5), Q(5,3), Q(2))


def scales():
    n = bind('gravity','quantum_motion')
    w = bind('hydrostatic','pressure')
    # The adapter maps roles to physical dimensions, ordered mass, length, time.
    registry = dict(gravity={'g':(0,1,-2)}, quantum_motion={'D':(0,2,-1)},
                    hydrostatic={'G':(-1,3,-2),'M':(1,0,0)})
    def merge(plan):
        left,right = join(plan)
        a,b = registry[left],registry[right]
        if a.keys() & b.keys():
            raise ValueError('overlapping names')
        return {**a,**b}
    neutron, proof = length(merge(n))
    records = dict(neutron=proof, maps=[n.to_dict(),w.to_dict()], dwarf={})
    fs = {}
    for gamma in GAMMA:
        registry['pressure'] = {'K':(1-gamma,3*gamma-1,-2)}
        dims = merge(w)
        # Both dimensional coefficients have the same nonzero time degree.
        # Eliminate it before search. M has time degree zero.
        assert dims['K'][2] == dims['G'][2] != 0 and dims['M'][2] == 0
        ratio = tuple(a-b for a,b in zip(dims['K'], dims['G'], strict=True))
        func, info = length({'K_over_G':ratio, 'M':dims['M']})
        fs[gamma] = lambda K,G,M, f=func: f(K_over_G=K/G, M=M)
        records['dwarf'][str(gamma)] = info
    return neutron,fs,records


if __name__ == '__main__':
    report = scales()[2]
    print(report['neutron'],report['dwarf'])
