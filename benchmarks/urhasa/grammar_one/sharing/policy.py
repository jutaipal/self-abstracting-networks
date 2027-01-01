"""Interactive learner. Every request is fixed before its single integer answer."""
from .learn import decode


def canonical(xs):
    ids={}
    return tuple(ids.setdefault(x,len(ids)) for x in xs)


class Session:
    def __init__(self,study,record,table,goal='label',strategy='exact'):
        self.study=study
        self.names=sorted(record['tests'])
        self.tests=record['tests']
        self.table=table
        self.actions=study['actions']
        self.goal=goal
        self.node=study[goal][strategy]['tree']
        self.live=list(study['worlds'])
        self.trace=[]

    def ask(self):
        if 'q' not in self.node:
            return None
        j,i=self.actions[self.node['q']]
        return self.tests[self.names[j]],i

    def observe(self,y):
        request=self.ask()
        if request is None:
            raise ValueError('already finished')
        bit=decode(request[0],y,self.table)
        q=self.node['q']
        updated=[w for w in self.live if w['row'][q]==bit]
        if not updated:
            raise ValueError('inconsistent experiment')
        self.live=updated
        self.trace.append((q,y,bit))
        self.node=self.node['children'][bit]

    def result(self):
        if self.ask() is not None:
            return None
        assert {z[self.goal] for z in self.live}=={self.node['label']}
        return tuple(self.live[0]['group']),tuple(tuple(h['bits']) for h in self.live)


def refresh(groups,tests,table,measure):
    # No prior on new states. One independently selected site per class.
    by_group={}
    trace=[]
    for j,(name,c) in enumerate(zip(sorted(tests),groups,strict=True)):
        if c not in by_group:
            y=measure(j,tests[name])
            by_group[c]=decode(tests[name],y,table)
            trace.append((j,y))
    return tuple(by_group[c] for c in groups),trace
