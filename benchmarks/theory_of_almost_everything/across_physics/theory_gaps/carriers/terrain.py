"""Ticket-free finite machine. No inference or planner import.
Static placement, not shared resource arithmetic with the experiment writer.
"""
from dataclasses import dataclass


@dataclass
class Log:
    launch: int = 0
    applied: int = 0
    public_alu: int = 0
    sends: int = 0
    link: int = 0
    all_bits: int = 0

    def send(self, data, visible):
        assert set(data) <= {"0","1"}
        self.sends += 1
        self.all_bits += len(data)
        if visible:
            self.link += len(data)

    @property
    def steps(self):
        return self.launch + self.applied + self.sends


class Board:
    def __init__(self, arch, w, k, p, g, warm=False, backing=False):
        assert arch in ("PP","GG","PG","GP","H","EE") and min(p,g,w)>0
        self.w, self.k, self.arch = w,k,arch
        self.warm,self.backing = warm,backing
        a,b = "0"+self.bits(k), "1"+self.bits(k)
        particle,site,private = {},{},{}
        if arch=="EE":
            private.update(A=a,B=b)
        elif arch=="H":
            private["core"]=self.bits(k)
        else:
            for op,owner,data in zip("AB",arch,(a,b),strict=True):
                if owner=="P":
                    particle[op]=data
                else:
                    site[op]=data
        if warm:
            particle.update(A=a,B=b)
        self.particles=[particle.copy() for _ in range(p)]
        self.sites=[site.copy() for _ in range(g)]
        self.private=private
        self.log=Log()

    def bits(self,n):
        assert 0<=n<2**self.w
        return format(n,f"0{self.w}b")

    def occupied(self, public=False):
        places = list(self.particles)
        if not public or not self.warm or self.backing:
            places += self.sites
        if not public:
            places.append(self.private)
        return sum(len(v) for bank in places for v in bank.values())

    def step(self, p, g, op, x):
        self.log.launch+=1
        here,there=self.particles[p],self.sites[g]
        packet = ("0" if op=="A" else "1")+self.bits(x)
        remote = op not in here
        outside = False
        if not remote:
            self.log.public_alu+=1
            instr=here[op]
        else:
            self.log.send(packet,True)
            if op in there:
                instr=there[op]
                self.log.public_alu+=1
            elif "core" in self.private:
                # One constant. Mode is taken from the request.
                instr=packet[0]+self.private["core"]
            else:
                self.log.send(packet,False)
                outside=True
                instr=self.private[op]
        d=int(instr[1:],2)
        result=(int(packet[1:],2)+(d if instr[0]=="0" else -d))%(1<<self.w)
        self.log.applied+=1
        if outside:
            self.log.send(self.bits(result),False)
        if remote:
            self.log.send(self.bits(result),True)
        return result

    def execute(self, word, x):
        path = []
        for i,op in enumerate(word):
            x=self.step(i%len(self.particles),(i*2+1)%len(self.sites),op,x)
            path.append(x)
        return tuple(path)


def withdraw(a,w,k,x,channel,word,*,warm=False,backing=False,swapped=False):
    """Only the change in occupied bits, update tokens or link tokens
    is exposed, never the contents of a bank or any address."""
    p,g=2,3
    def new(i,j):
        return Board(a,w,k,i,j,warm,backing)
    b=new(p,g)
    if channel in ("P","G"):
        assert set(word)=={channel}
        bigger=new(p+word.count("P"),g+word.count("G"))
        return bigger.occupied(True)-b.occupied(True)
    if swapped:
        word=word.translate(str.maketrans("AB","BA"))
    b.execute(word,x)
    if channel=="E":
        return b.log.public_alu
    assert channel=="T"
    return b.log.link


def raw(debit, q, baseline, e0, e1):
    return baseline//q+e0,(baseline+debit)//q+e1
