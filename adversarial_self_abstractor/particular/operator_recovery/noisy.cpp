#include "world.hpp"

// Repeated calls have independent label errors. The learner never sees hidden().
struct Meter {
    Ask hidden;
    mt19937 gen;
    int q;
    string policy;
    int calls=0;
    int once(const Vec& x) {
        ++calls;
        int y=hidden(x);
        return gen()%1000<10 ? (y+1+int(gen()%(q-1)))%q : y;
    }
    int measure(const Vec& x) {
        if(policy=="one") return once(x);
        Vec count(q);
        if(policy=="three"){
            for (int k=0;k<3;++k) ++count[once(x)];
            return int(max_element(count.begin(),count.end())-count.begin());
        }
        for(;;){
            int y=once(x);
            if(++count[y]==2) return y;
        }
    }
    bool pass(const Program& p,const vector<Vec>& panel) {
        for(const Vec& x:panel) {
            int pred=p.predict(x);
            if (once(x)!=pred) {
                int fail=0;
                for(int r=0;r<3;++r) fail+=once(x)!=pred;
                if(fail>=2) return false;
            }
        }
        return true;
    }
};

int main(){
    cout<<"seed,family,strategy,policy,fast_cost,general_cost,validation_cost,total,accepted_by,clusters,test_correct,stress_correct\n";
    const int n=12,q=6;
    for(unsigned s=285001;s<285065;++s) {
        for(string family:{"mixed","shared","override","rare"}) {
            Program p=make_world(n,q,s,family);
            auto hidden=[&](const Vec& x) {
                bool common=x[0] && x[1] && x[2] && x[3];
                bool rare=common && x[0]==1 && x[1]==1 && x[2]<=3 && x[3]<=3;
                return (p.predict(x)+int((family=="rare" && rare) || (family=="override" && common)))%q;
            };
            mt19937 designs(s+1000000);
            set<Vec> seen;
            auto panel=[&](int size,bool stress){
                vector<Vec> a;
                while(int(a.size())<size) {
                    Vec x(n);
                    for(auto& v:x) v=int(designs()%q);
                    if(stress){
                        x[0]=x[1]=1;
                        x[2]=1+int(designs()%3);
                        x[3]=1+int(designs()%3);
                    }
                    if(count(x.begin(),x.end(),0)<=n-4 && seen.insert(x).second) a.push_back(x);
                }
                return a;
            };
            auto first=panel(64,false),second=panel(64,false);
            auto test=panel(256,false),stress=panel(256,true);
            for (bool staged:{false,true}) for (string policy:{"one","three","two_agree"}) {
                int via=0,fast=0,full=0,valid=0,hit=0,correct=0,hard=0;
                for (int stage=staged?1:2;stage<=2;++stage) {
                    Meter meter{hidden,mt19937(s+stage*2000000),q,policy};
                    Ask ask=[&](const Vec& x){return meter.measure(x);};
                    int& fit=stage==1?fast:full;
                    try{
                        Charts c(n,q,ask,stage==1);
                        Program fit_model=stage==1?insert(c,ask,-1,s):Search{c,ask,{}}.recover();
                        fit=meter.calls;
                        bool ok=meter.pass(fit_model,stage==1?first:second);
                        valid+=meter.calls-fit;
                        if(!ok) continue;
                        via=stage;
                        hit=fit_model.clusters()==p.clusters();
                        for(auto& x:test) correct+=fit_model.predict(x)==hidden(x);
                        for(auto& x:stress) hard+=fit_model.predict(x)==hidden(x);
                        break;
                    } catch(const Reject&) {fit=meter.calls;}
                }
                cout<<s<<','<<family<<','<<(staged?"staged":"general")<<','<<policy<<','
                    <<fast<<','<<full<<','<<valid<<','<<fast+full+valid<<','<<via<<','
                    <<hit<<','<<correct<<','<<hard<<'\n';
            }
        }
    }
}
