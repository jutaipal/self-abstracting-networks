"""Literal protocol. A history contains three XYZ vectors, newest first."""


def score(history,feature):
    op,axis=divmod(feature,4)
    diff=[abs(v-(32 if op==0 else history[op][i])) for i,v in enumerate(history[0])]
    return max(diff) if axis==3 else diff[axis]


def start(model,history):
    b=model[0]&7
    gated=model[0]>=128
    ask=score(history,model[1])>=model[2] if gated else b>0
    return format(history[0][1],'06b')+(str(int(ask)) if gated else ''),b if ask else 0


def update(request,reading):
    return format(reading,'06b')[:request]


def read(model,message):
    gated=model[0]>=128
    ask=message[6]=='1' if gated else model[0]>0
    if not ask:
        return int(message[:6],2)
    b=model[0]&7
    step=64>>b
    return int(message[6+int(gated):],2)*step+step//2
