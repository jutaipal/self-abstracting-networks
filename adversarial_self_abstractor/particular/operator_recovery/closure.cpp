#include "region.hpp"

struct Evidence : Repair {
    using Repair::Repair;
    vector<Box> boxes;
    map<Vec,int> memory;
    int correction(const Vec& x) const {
        for(auto& b:boxes) if(b.contains(x)) return b.shift;
        return 0;
    }
    bool consistent() const {
        for(auto& [x,d]:memory) if(correction(x)!=d) return false;
        return true;
    }
    bool discover(){
        int start=m.calls;
        map<int,Vec> first;
        for(int step=1;step<=192;++step){
            Vec x=draw(g,all,q);
            if(count(x.begin(),x.end(),0)>n-4 || !seen.insert(x).second){--step;continue;}
            if(m.once(x)==p.predict(x)) continue;
            int d=delta(x);
            if(!d || delta(x)!=d) continue;
            first[d]=x;
            memory[x]=d;
            witness=step;
            break;
        }
        discovery=m.calls-start;
        set<int> done;
        while(done.size()<first.size()){
            auto it=find_if(first.begin(),first.end(),[&](auto& e){return !done.count(e.first);});
            const auto& [d,x]=*it;
            done.insert(d);
            Box b{Vec(n),d};
            for(int i=0;i<n;++i) for(int a=0;a<q;++a) {
                Vec z=x;
                z[i]=a;
                if(!memory.count(z)){
                    seen.insert(z);
                    int shift=delta(z);
                    if(shift!=0 && shift!=d) {
                        // A novel branch must reproduce before being queued.
                        int check=delta(z);
                        if(check!=shift) shift=delta(z);
                        else first.emplace(shift,z);
                    }
                    memory[z]=shift;
                }
                if(memory[z]==d) b.allowed[i]|=1<<a;
            }
            boxes.push_back(b);
        }
        sweeps=m.calls-start-discovery;
        if(boxes.empty() || !consistent()) return false;
        for(auto& b:boxes) for(auto& other:boxes) if(b.shift<other.shift) {
            bool overlap=true;
            for(int i=0;i<n;++i) if(!(b.allowed[i]&other.allowed[i])) overlap=false;
            if(overlap) return false;
        }
        return true;
    }
    bool check_all(){
        // Fresh challenges per recovered region, then a common complement panel.
        for(int part=-1;part<int(boxes.size());++part){
            int taken=0;
            for(int tries=0;tries<4096 && taken<128;++tries){
                Vec z=draw(g,part<0?all:boxes[part].allowed,q);
                if(count(z.begin(),z.end(),0)>n-4 || (part<0 && correction(z)) || !seen.insert(z).second)
                    continue;
                ++taken;
                int want=(p.predict(z)+correction(z))%q;
                if(m.once(z)!=want && m.measure(z)!=want && m.measure(z)!=want) return false;
            }
            if(taken<128) return false;
        }
        return true;
    }
};

int main(){
    const int n=12,q=6;
    Vec all(n,(1<<q)-1);
    cout<<"seed,family,policy,base_fit,first,boxes,passed,exact,total,test_correct,stress_correct\n";
    for(unsigned s=287001;s<287129;++s) {
        auto base=make_world(n,q,s,"shared");
        mt19937 rng(s+1000000);
        Vec ax(n);iota(ax.begin(),ax.end(),0);shuffle(ax.begin(),ax.end(),rng);
        Box a{all,1+int(rng()%(q-1))};
        for(int i=0;i<4;++i){
            Vec vals{1,2,3,4,5};shuffle(vals.begin(),vals.end(),rng);
            a.allowed[ax[i]]=i<2?1<<vals[0]:(1<<vals[0])|(1<<vals[1])|(1<<vals[2]);
        }
        for(string family:{"none","one","adjacent","separated"}){
            Box b=a;
            b.shift=1+a.shift%(q-1);
            for(int i=0;i<(family=="separated"?2:1);++i){
                int j=ax[i];
                do {b.allowed[j]=1<<int(1+rng()%(q-1));} while(b.allowed[j]==a.allowed[j]);
            }
            bool two=(family=="separated" || family=="adjacent");
            auto hidden=[&](const Vec& x){
                int d=(family!="none" && a.contains(x))?a.shift:(two && b.contains(x)?b.shift:0);
                return (base.predict(x)+d)%q;
            };
            struct Row{bool fit=false,pass=false,exact=false;int cost=0,witness=0;
                       Program p;vector<Box> boxes;};
            Row row[2];
            set<Vec> seen;
            for(int arm=0;arm<2;++arm){
                auto& rec=row[arm];
                Meter m{[&](const Vec& x){seen.insert(x);return hidden(x);},mt19937(s+2000000),q,"two_agree"};
                Ask ask=[&](const Vec& x){return m.measure(x);};
                try{
                    Charts c(n,q,ask,true);
                    rec.p=insert(c,ask,-1,s);
                    rec.fit=true;
                    Evidence learner(rec.p,m,s+3000000,n,q);
                    if(arm==0){
                        auto prop=learner.learn();
                        if(prop) learner.boxes.push_back(*prop);
                        rec.pass=prop && learner.validate(*prop);
                    } else rec.pass=learner.discover() && learner.check_all();
                    rec.witness=learner.witness;
                    rec.boxes=learner.boxes;
                    auto found=[&](Box& target){
                        for(auto& box:rec.boxes)
                            if(box.allowed==target.allowed && box.shift==target.shift) return true;
                        return false;
                    };
                    rec.exact=rec.pass && family!="none" && rec.boxes.size()==size_t(two?2:1)
                              && found(a) && (!two || found(b));
                } catch(const Reject&){assert(!rec.fit);}
                rec.cost=m.calls;
            }
            assert(row[0].witness==row[1].witness);
            mt19937 g(s+4000000);
            vector<Vec> panels;
            while(panels.size()<512){
                const Vec& mask=panels.size()<256?all:((two && panels.size()%2)?b.allowed:a.allowed);
                Vec x=draw(g,mask,q);
                if(seen.insert(x).second) panels.push_back(x);
            }
            for(int arm=0;arm<2;++arm){
                auto& r=row[arm];
                int natural=0,stress=0;
                if(r.fit) for(int i=0;i<512;++i){
                    auto& x=panels[i];
                    int y=r.p.predict(x);
                    if(r.pass) for(auto& box:r.boxes) if(box.contains(x)){y=(y+box.shift)%q;break;}
                    (i<256?natural:stress)+=y==hidden(x);
                }
                cout<<s<<','<<family<<','<<(arm?"retain":"first")<<','<<r.fit<<','<<r.witness<<','
                    <<r.boxes.size()<<','<<r.pass<<','<<r.exact<<','<<r.cost<<','<<natural<<','<<stress<<'\n';
            }
        }
    }
}
