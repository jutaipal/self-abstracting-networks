"""Layer 1 library encoding, conditional on the intrinsic.py kernel machine."""
from .intrinsic import VIEWS,OPS,WIDTH,opcode,encode,decode
from ..polynomial_codec import _gamma


def library_words(roots):
    """An ordered dictionary with tree/DAG choice per entry or one shared graph."""
    if not roots:
        raise ValueError('empty library')
    header=_gamma(len(roots))
    separate='0'+header+''.join(min(encode(t),key=len) for t in roots)
    nodes={}
    def add(t):
        if len(t)-1!=OPS[t[0]]:raise ValueError('arity')
        for a in t[1:]:add(a)
        nodes.setdefault(t,len(nodes))
    for t in roots:add(t)
    graph='1'+header+_gamma(len(nodes))
    for t,i in nodes.items():
        graph+=opcode(t[0])+''.join(format(nodes[c],f'0{max(1,(i-1).bit_length())}b') for c in t[1:])
    graph+=''.join(format(nodes[t],f'0{max(1,(len(nodes)-1).bit_length())}b') for t in roots)
    return separate,graph


def unpack_library(word):
    pos=0
    def read(n):
        nonlocal pos
        if pos+n>len(word):raise ValueError('short word')
        pos+=n
        return int(word[pos-n:pos],2) if n else 0
    def gamma():
        n=0
        while read(1)==0:n+=1
        return (1<<n)+read(n)
    def tree():
        k=tuple(OPS)[read(WIDTH)]
        return (k,*(tree() for _ in range(OPS[k])))
    def graph():
        nodes=[]
        for i in range(gamma()):
            k=tuple(OPS)[read(WIDTH)]
            nodes.append((k,*(nodes[read(max(1,(i-1).bit_length()))] for _ in range(OPS[k]))))
        return nodes
    shared,n=read(1),gamma()
    if shared:
        nodes=graph()
        roots=[nodes[read(max(1,(len(nodes)-1).bit_length()))] for _ in range(n)]
    else:
        roots=[graph()[-1] if read(1) else tree() for _ in range(n)]
    if pos!=len(word):raise ValueError('trailing bits')
    return roots


def install(rows,epsilon):
    """Minimise library + calls + exact model payload + screen residual over
    nonempty subsets. Multiple tasks share a dictionary, no test inputs.
    rows is a list of lists of candidate records, one list per task.
    """
    if len(rows)!=len(epsilon) or not rows:raise ValueError('need one limit per task')
    names=list(VIEWS)
    best=None
    for mask in range(1,1<<len(names)):
        allowed=[k for i,k in enumerate(names) if mask>>i&1]
        winners=[]
        for group,e in zip(rows,epsilon):
            valid=[r for r in group if r['rmse']<=e and r['id'] in allowed]
            if not valid:break
            winners.append(min(valid,key=lambda r:(r['model']+r['residual'],r['rmse'],r['id'],r['seed'])))
        if len(winners)!=len(rows):continue
        roots=[VIEWS[k] for k in allowed]
        dictionary=min(library_words(roots),key=len)
        bits=len(dictionary)+len(rows)*(len(allowed)-1).bit_length()+sum(
            r['model']+r['residual'] for r in winners)
        if best is None or bits<best[0]:
            best=bits,allowed,winners
    return best
