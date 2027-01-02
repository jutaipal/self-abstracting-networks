"""Fixed decoder and sender. Python standard library only.
The input is six consecutive 100 ms means in mm/s², newest first.
The model packet starts with a one-byte instruction, a two-byte
training radius and three packed pairs of 4-bit prefix widths.
"""
import struct

TOL = (375,500,1000)
SIZE = 8192
ZERO = SIZE//2


def unpack(packet):
    op,r,*sizes = struct.unpack('>BHBBB',packet[:6])
    assert 0 <= op <= 65
    indices = [j for j in range(6) if op>2 and (op-2) & (1<<j)]
    weights = struct.unpack('>'+'h'*len(indices),packet[6:])
    widths = [(v>>4,v&15) for v in sizes]
    assert all(0<=c<=b<=a<=13 for a,b,c in zip(*widths))
    return op,r,widths,dict(zip(indices,weights))


def predict(op,coeff,h):
    if op==0:
        y=0
    elif op==1:
        y=h[0]
    elif op==2:
        y=2*h[0]-h[1]
    else:
        y=(sum(h[i]*v for i,v in coeff.items())+2048)//4096
    return min(ZERO-1,max(-ZERO,y))


def send(packet,h):
    op,_,widths,coeff=unpack(packet)
    if not -ZERO<=h[0]<ZERO:
        raise ValueError("current state outside the agreed domain")
    a,b=widths[0]
    return ((predict(op,coeff,h)+ZERO)>>(13-a),(h[0]+ZERO)>>(13-b))


def parent(packet,symbol,level):
    widths=unpack(packet)[2]
    return tuple(value>>(old-new) for value,old,new in
                 zip(symbol,widths[level],widths[level+1]))


def receive(packet,symbol,level):
    widths=unpack(packet)[2][level]
    assert all(0<=v<(1<<b) for v,b in zip(symbol,widths))
    return tuple((v<<(13-b))+((SIZE>>b)//2)-ZERO for v,b in zip(symbol,widths))
