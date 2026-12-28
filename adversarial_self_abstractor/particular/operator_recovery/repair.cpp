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

int main(){
    const int n=12,q=6;
    Vec all(n,(1<<q)-1);
    cout<<"seed,regions,base_fit,base_calls,first,search_calls,sweep_calls,validation_calls,passed,exact_region,pre_natural,post_natural,pre_trigger,post_trigger,proposal_masks,shift\n";
    for(unsigned s=286001;s<286129;++s){
        auto base=make_world(n,q,s,"shared");
        mt19937 r(s+1000000);
        Vec ax(n); iota(ax.begin(),ax.end(),0);
        shuffle(ax.begin(),ax.end(),r);
        Box a{all,1+int(r()%(q-1))};
        for(int k=0;k<4;++k){
            Vec vals{1,2,3,4,5};
            shuffle(vals.begin(),vals.end(),r);
            a.allowed[ax[k]]=k<2? 1<<vals[0] : (1<<vals[0])|(1<<vals[1])|(1<<vals[2]);
        }
        Box b=a;
        do {b.allowed[ax[0]]=1<<int(1+r()%(q-1));} while(b.allowed[ax[0]]==a.allowed[ax[0]]);
        b.shift=a.shift%(q-1)+1; // two disjoint regions need distinct corrections
        for(int regions=0;regions<=2;++regions){
            auto truth=[&](const Vec& x) {
                int d=(regions>=1 && a.contains(x))?a.shift:(regions==2 && b.contains(x)?b.shift:0);
                return (base.predict(x)+d)%q;
            };
            set<Vec> training;
            Meter m{[&](const Vec& x){training.insert(x);return truth(x);},mt19937(s+2000000),q,"two_agree"};
            Ask ask=[&](const Vec& x){return m.measure(x);};
            Program pred;
            try {
                Charts c(n,q,ask,true);
                pred=insert(c,ask,-1,s);
            } catch(const Reject&) {
                cout<<s<<','<<regions<<",0,"<<m.calls<<",0,0,0,0,0,0,0,0,0,0,,\n";
                continue;
            }
            int base_calls=m.calls;
            Repair learner(pred,m,s+3000000,n,q);
            auto prop=learner.learn();
            int before=m.calls;
            bool pass=prop && learner.validate(*prop);
            bool exact=pass && regions==1 && prop->shift==a.shift && prop->allowed==a.allowed;
            cout<<s<<','<<regions<<",1,"<<base_calls<<','<<learner.witness<<','<<learner.discovery
                <<','<<learner.sweeps<<','<<m.calls-before<<','<<pass<<','<<exact;
            mt19937 panel(s+4000000);
            for(int stress=0;stress<=1;++stress){
                int pre=0,post=0;
                for(int i=0;i<256;++i) {
                    const Vec& mask=stress?((regions==2 && i%2)?b.allowed:a.allowed):all;
                    Vec x=draw(panel,mask,q);
                    if(!training.insert(x).second) {--i;continue;}
                    int y=pred.predict(x);
                    pre+=y==truth(x);
                    post+=((y+((pass && prop->contains(x))?prop->shift:0))%q)==truth(x);
                }
                cout<<','<<pre<<','<<post;
            }
            cout<<',';
            if(prop) {
                for(int x:prop->allowed) cout<<x<<'/';
                cout<<','<<prop->shift;
            } else cout<<',';
            cout<<'\n';
        }
    }
}
