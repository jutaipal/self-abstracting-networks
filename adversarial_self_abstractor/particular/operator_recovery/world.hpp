#pragma once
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

