#pragma once
#include "meter.hpp"
#include <optional>

struct Box {
    Vec allowed;
    int shift;
    bool contains(const Vec& x) const {
        for(int i=0;i<int(x.size());++i) if(!(allowed[i]&(1<<x[i]))) return false;
        return true;
    }
};

Vec draw(mt19937& g,const Vec& masks,int q){
    Vec x(masks.size());
    for(int i=0;i<int(x.size());++i) {
        if(!masks[i]) throw logic_error("empty support");
        do {x[i]=int(g()%q);} while(!(masks[i]&(1<<x[i])));
    }
    return x;
}

// Fit with no access to region count, support size, axis identities or shift.
struct Repair {
    const Program& p;
    Meter& m;
    mt19937 g;
    int n,q;
    Vec all;
    set<Vec> seen;
    int witness=0,sweeps=0,discovery=0,checks=0;
    Repair(const Program& p,Meter& m,unsigned seed,int n,int q)
        :p(p),m(m),g(seed),n(n),q(q),all(n,(1<<q)-1){}
    int delta(const Vec& x){
        return (m.measure(x)-p.predict(x)+q)%q;
    }
    optional<Box> learn(){
        int start=m.calls;
        for(int step=1;step<=192;++step){
            Vec x=draw(g,all,q);
            if(count(x.begin(),x.end(),0)>n-4 || !seen.insert(x).second) {--step; continue;}
            if(m.once(x)==p.predict(x)) continue;
            int d=delta(x);
            if(!d || delta(x)!=d) continue;
            witness=step;
            discovery=m.calls-start;
            Box b{Vec(n),d};
            for(int i=0;i<n;++i) {
                b.allowed[i]=1<<x[i];
                for(int a=0;a<q;++a) if(a!=x[i]) {
                    Vec z=x;
                    z[i]=a;
                    seen.insert(z);
                    if(delta(z)==d) b.allowed[i]|=1<<a;
                }
            }
            sweeps=m.calls-start-discovery;
            return b;
        }
        discovery=m.calls-start;
        return nullopt;
    }
    bool validate(const Box& b){
        // Fresh matched and unmatched probes, with independent rechecks.
        for(bool inside:{true,false}){
            int taken=0;
            for(int attempts=0;taken<128 && attempts<4096;++attempts){
                Vec x=draw(g,inside?b.allowed:all,q);
                if(count(x.begin(),x.end(),0)>n-4 || b.contains(x)!=inside || !seen.insert(x).second)
                    continue;
                ++taken;
                ++checks;
                int want=(p.predict(x)+(inside?b.shift:0))%q;
                if(m.once(x)!=want && m.measure(x)!=want && m.measure(x)!=want) return false;
            }
            if(taken<128) return false;
        }
        return true;
    }
};

