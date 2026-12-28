#include "recover.hpp"
#include <iostream>
#include <string>
using namespace recovery;
using namespace std;

Program make_world(int n,int q,unsigned seed,string family) {
    mt19937 rng(seed);
    Program p{Table(n,Vec(q)),{}};
    for(auto& row:p.singles) {
        iota(row.begin(),row.end(),0);
        shuffle(row.begin()+1,row.end(),rng);
    }
    Vec current(n);
    iota(current.begin(),current.end(),0);
    int site=1+int(rng()%(q-1));
    int offset=1+int(rng()%(q-1));
    auto draw=[&](){
        size_t idx=rng()%current.size();
        int x=current[idx];
        current.erase(current.begin()+idx);
        return x;
    };
    while(current.size()>1) {
        int l=draw(), r=draw();
        Table t(q,Vec(q));
        for(int a=0;a<q;++a) for(int b=0;b<q;++b) {
            int out=(a+b)%q;
            if(a && b && family=="mixed") out=int(rng()%q);
            if(family!="mixed" && family!="sum" && a==site && b==site)
                out=(out+offset)%q;
            t[a][b]=out;
        }
        p.steps.push_back({l,r,t});
        current.push_back(l);
    }
    return p;
}

void checks(){
    // All binary trees over four labelled leaves (some represented repeatedly)
    // and both unital binary truth tables. Check exact reconstructed function.
    int trials=0;
    for(int code=0;code<6*3*8;++code) {
        int z=code;
        Program p{Table(4,Vec{0,1}),{}};
        Vec live{0,1,2,3};
        while(live.size()>1) {
            int ways=int(live.size()*(live.size()-1)/2), which=z%ways;
            z/=ways;
            int l=-1,r=-1;
            for(int i:live) for(int j:live)
                if(i<j && which--==0){l=i;r=j;}
            p.steps.push_back({l,r,Table{{0,1},{1,z%2}}});
            z/=2;
            live.erase(find(live.begin(),live.end(),r));
        }
        Ask ask=[&](const Vec& x){return p.predict(x);};
        Charts c(4,2,ask);
        auto fit=Search{c,ask,{}}.recover();
        for(int i=0;i<16;++i) {
            Vec x{i&1,(i>>1)&1,(i>>2)&1,i>>3};
            assert(p.predict(x)==fit.predict(x));
        }
        ++trials;
    }
    assert(trials==144);
    for(unsigned s=1;s<=200;++s) {
        Program p=make_world(5,3,s,"mixed");
        int asked=0;
        Ask ask=[&](const Vec& x){++asked;return (1+p.predict(x))%3;};
        Charts c(5,3,ask);
        auto fit=Search{c,ask,{}}.recover();
        assert(asked<=1+10+40+20);
        for(int j=0;j<243;++j){
            Vec x(5);
            int tmp=j;
            for(auto& v:x){v=tmp%3;tmp/=3;}
            assert(fit.predict(x)==ask(x));
        }
    }
    // More than one possible grouping of components in some triples.
    // Exercise ties in a shared associative operation.
    auto p=make_world(6,4,123,"sum");
    Ask ask=[&](const Vec& x){return p.predict(x);};
    Charts c(6,4,ask);
    auto fit=Search{c,ask,{}}.recover();
    assert(fit.clusters()!=p.clusters());
    for(int i=0;i<4096;++i) {
        Vec x(6);
        for(int j=0;j<6;++j) x[j]=(i>>(2*j))&3;
        assert(fit.predict(x)==ask(x));
    }
    cerr<<"Small exhaustive input checks passed.\n";
}

int main(){
    checks();
    const int n=12,q=6;
    cout<<"seed,family,solver,observations,triples,constructed,confirmation_correct,test_correct,same_clusters,veto_pass\n";
    for(unsigned seed=284001;seed<284065;++seed){
        for(string family:{"mixed","shared","sum","override","shuffle","noise1","noise5"}){
            Program p=make_world(n,q,seed,family);
            // Oracle hidden from solver. Override and shared agree on EVERY sparse query.
            auto hidden=[&](const Vec& x) {
                int y=p.predict(x);
                if(family=="override" && x[0] && x[1] && x[2] && x[3]) y=(y+1)%q;
                return y;
            };
            mt19937 panel_rng(seed+1000000);
            set<Vec> seen;
            vector<Vec> panels;
            Vec labels;
            while(panels.size()<512){
                Vec x(n);
                for(auto& v:x) v=int(panel_rng()%q);
                if(count(x.begin(),x.end(),0)>n-4 || !seen.insert(x).second) continue;
                labels.push_back(hidden(x));
                panels.push_back(x);
            }
            // Null permutes responses among nonbaseline settings of the same
            // support. Inputs with one or zero changes stay exactly calibrated.
            mt19937 perm_rng(seed+2000000);
            map<Vec,int> permuted;
            if(family=="shuffle"){
                for(int i=0;i<n;++i) for(int j=i+1;j<n;++j) {
                    vector<Vec> pts;
                    Vec y;
                    for(int a=1;a<q;++a) for(int b=1;b<q;++b) {
                        Vec x(n);x[i]=a;x[j]=b;
                        pts.push_back(x);
                        y.push_back(hidden(x));
                    }
                    shuffle(y.begin(),y.end(),perm_rng);
                    for(size_t a=0;a<pts.size();++a) permuted[pts[a]]=y[a];
                }
                shuffle(labels.begin(),labels.begin()+256,perm_rng);
                shuffle(labels.begin()+256,labels.end(),perm_rng);
            }
            for(string method:{"local","all","doubles","balanced","random64"}){
                if(method!="local" && family!="shared" && family!="mixed" && family!="sum") continue;
                if((method=="balanced" || method=="random64") && family!="shared") continue;
                mt19937 noise_rng(seed+3000000);
                int probes=0,triples=0;
                Ask ask=[&](const Vec& x){
                    int h=n-count(x.begin(),x.end(),0);
                    assert(h<=3);
                    triples+=int(h==3);
                    int y=hidden(x);
                    if(family=="shuffle" && h==2) y=permuted.at(x);
                    if(family=="shuffle" && h==3) throw logic_error("extend null to triples");
                    Vec cnt(q);
                    for(int a=0;a<(family=="noise5"?5:1);++a) {
                        ++probes;
                        int v=y;
                        if((family=="noise1" || family=="noise5") && noise_rng()%1000<10)
                            v=(y+1+int(noise_rng()%(q-1)))%q;
                        ++cnt[v];
                    }
                    return int(max_element(cnt.begin(),cnt.end())-cnt.begin());
                };
                int ok=0,con=0,te=0,same=0;
                try {
                    Charts c(n,q,ask);
                    Program pred;
                    if(method=="balanced" || method=="random64")
                        pred=insert(c,ask,method=="balanced"?-1:64,seed+4000000);
                    else
                        pred=Search{c,ask,{}}.recover(method=="doubles",method=="all");
                    ok=1;
                    same=pred.clusters()==p.clusters();
                    for(int i=0;i<512;++i)
                        (i<256?con:te)+=pred.predict(panels[i])==labels[i];
                } catch(const Reject&) {
                    // No program. Log construction failure and zero unconditional score.
                }
                cout<<seed<<','<<family<<','<<method<<','<<probes<<','<<triples<<','
                    <<ok<<','<<con<<','<<te<<','<<same<<','<<(con==256)<<'\n';
            }
        }
    }
}
