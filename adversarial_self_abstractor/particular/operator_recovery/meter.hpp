#pragma once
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

