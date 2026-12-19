"""Check scalar implications over exact reals. Statistical assumptions are in THEORY.md."""
from z3 import Reals, SolverFor, And, Not, unsat, sat

def prove(name,assumptions,claim):
    s=SolverFor('QF_NRA')
    s.add(*assumptions)
    assert s.check()==sat, (name,'inconsistent premises')
    s.add(Not(claim))
    result=s.check()
    if result!=unsat:
        raise AssertionError((name,result))
    print('PASS',name)

q,c,a,b=Reals('q c a b')
def D(x):
    return q*x*x-2*c*x
prove('completion of square',[q>0,q*b==c],D(a)-D(b)==q*(a-b)**2)
prove('positive but excessive update',[q>0,c>0,2*c<q,q*b==c],
      And(D(b)<0,D(1)>0,b>0,2*b<1))
prove('interval of weights beating deletion',[a>0,q>0],(D(a)<0)==(a*q<2*c))
w,v,x,y=Reals('w v x y')
prove('cost of merging children',[w>0,v>0],
      (w+v)*(w*x*x+v*y*y)-(w*x+v*y)**2==w*v*(x-y)**2)
m,d,t,E,H=Reals('m d t E H')
prove('pooled model beats both endpoints',[m>d,d>=1,t>0,E>=0,H>=0],
      (And(H+d*t<m*t,H+d*t<E))==And(H<(m-d)*t,E-H>d*t))
prove('collective recovery window',[m>1,t>0,x*x<t,m*x*x>t],
      And(t<m*x*x,m*x*x<m*t))
k,S,B=Reals('k S B')
prove('pair energy plus noise equals mean energy',[k>1],
      k*(B-S)+(k*S-B)==(k-1)*B)
