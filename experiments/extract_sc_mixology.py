"""Extract counts and genotype (demuxlet) labels of sce_sc_10x_5cl_qc from sc_mixology sincell_with_class_5cl.RData
(https://raw.githubusercontent.com/LuyiTian/sc_mixology/master/data/sincell_with_class_5cl.RData) without R, using
the rdata parser. Usage: python -I extract_sc_mixology.py sincell_with_class_5cl.RData out.pkl"""
import sys, numpy as np, pickle
from rdata.parser import parse_file
p = parse_file(sys.argv[1])
def plist(node):
    out = []
    while node is not None and node.value:
        tag = node.tag; nm = None
        if tag is not None:
            if getattr(tag, 'referenced_object', None) is not None: tag = tag.referenced_object
            v = tag.value; nm = v.value if hasattr(v, 'value') else v
            if isinstance(nm, bytes): nm = nm.decode()
        out.append((nm, node.value[0])); node = node.value[1] if len(node.value) > 1 else None
    return out
def attr(o, name):
    for k, v in plist(o.attributes): 
        if k == name: return v
def names_of(o):
    nm = attr(o, 'names')
    return [x.value.decode() if isinstance(x.value, bytes) else x.value for x in nm.value] if nm is not None else None
top = dict(plist(p.object)); sce = top['sce_sc_10x_5cl_qc']
print('slots', [k for k, _ in plist(sce.attributes)])
assays = attr(sce, 'assays'); print('assays slots', [k for k, _ in plist(assays.attributes)])
def find_counts(o, depth=0, seen=None):
    seen = seen if seen is not None else set()
    if o is None or id(o) in seen or depth > 12: return None
    seen.add(id(o))
    if getattr(o, 'referenced_object', None) is not None: return find_counts(o.referenced_object, depth + 1, seen)
    try:
        nm = names_of(o)
        if nm and 'counts' in nm: return o
    except Exception: pass
    kids = []
    if isinstance(o.value, list): kids += [c for c in o.value if hasattr(c, 'info')]
    if type(o.value).__name__ == 'EnvironmentValue':
        kids += [c for c in (o.value.frame, o.value.hash_table) if c is not None]
    if o.attributes is not None: kids.append(o.attributes)
    if getattr(o, 'tag', None) is not None: pass
    for c in kids:
        r = find_counts(c, depth + 1, seen)
        if r is not None: return r
ht = attr(assays, '.xData').value.hash_table; dat = None
for b in ht.value:
    if b is not None and b.value:
        for k, val in plist(b):
            if k == '.->data': dat = val
ld = attr(dat, 'listData'); print('assay names', names_of(ld))
cnt = ld.value[names_of(ld).index('counts')]
print('counts type', cnt.info.type, 'attrs', [k for k, _ in plist(cnt.attributes)][:8])
cd = attr(sce, 'colData'); cdl = attr(cd, 'listData'); print('colData columns', names_of(cdl))
col = names_of(cdl); store = {}
for k in ('cell_line', 'cell_line_demuxlet', 'demuxlet_cls', 'total_count_per_cell'):
    if k in col:
        v = cdl.value[col.index(k)]; arr = v.value
        lv = attr(v, 'levels')
        if lv is not None: arr = np.array([lv.value[i - 1].value.decode() for i in arr])
        elif hasattr(arr[0], 'value'): arr = np.array([x.value.decode() if x.value is not None else '' for x in arr])
        store[k] = np.array(arr); print(k, np.unique(store[k], return_counts=True) if len(np.unique(store[k])) < 20 else store[k][:5])
if cnt.info.type == 25:   # S4 dgCMatrix
    dim = attr(cnt, 'Dim').value; i = np.asarray(attr(cnt, 'i').value); pp = np.asarray(attr(cnt, 'p').value); x = np.asarray(attr(cnt, 'x').value)
    store['csc'] = (dim, i, pp, x)
else:
    dim = attr(cnt, 'dim').value; store['dense'] = np.asarray(cnt.value).reshape(dim[1], dim[0]).T if False else (dim, np.asarray(cnt.value))
dn = attr(cnt, 'dimnames') if cnt.info.type != 25 else attr(cnt, 'Dimnames')
store['genes'] = [x.value.decode() for x in dn.value[0].value]
print('dim', dim, 'genes', store['genes'][:3])
pickle.dump(store, open(sys.argv[2], 'wb'))
