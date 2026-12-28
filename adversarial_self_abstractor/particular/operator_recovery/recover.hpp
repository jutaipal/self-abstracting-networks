// Finite black-box reconstruction, C++17. The only source of labels is ask().
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace recovery {
using Vec = std::vector<int>;
using Table = std::vector<Vec>;
using Ask = std::function<int(const Vec&)>;
struct Reject : std::runtime_error { using std::runtime_error::runtime_error; };
struct Merge { int i, j; Table op; };

struct Program {
    Table singles;
    std::vector<Merge> steps;
    int predict(Vec x) const {
        for (size_t i=0; i<x.size(); ++i) x[i]=singles[i][x[i]];
        for (const auto& s: steps) x[s.i]=s.op[x[s.i]][x[s.j]];
        return x[steps.back().i];
    }
    std::set<int> clusters() const {
        Vec m(singles.size());
        for (size_t i=0; i<m.size(); ++i) m[i]=1<<i;
        std::set<int> out;
        for (auto& s: steps) out.insert(m[s.i] |= m[s.j]);
        return out;
    }
};

// All tables use the measured final output alphabet as state labels.
// The baseline need not have output zero.
struct Charts {
    int n,q,e;
    Table singles, inverse;
    std::vector<std::vector<Table>> op;
    Charts(int n,int q,const Ask& ask,bool guess_shared=false):n(n),q(q),e(ask(Vec(n))),
        singles(n,Vec(q,e)),inverse(n,Vec(q,-1)),op(n,std::vector<Table>(n)) {
        if (n<2 || n>28 || q<2) throw Reject("pilot dimensions");
        Vec x(n);
        for (int i=0;i<n;++i) {
            inverse[i][e]=0;
            for (int a=1;a<q;++a) {
                x[i]=a;
                int s=ask(x);
                if (inverse[i][s]!=-1) throw Reject("nonbijective sweep");
                singles[i][a]=s;
                inverse[i][s]=a;
            }
            x[i]=0;
        }
        for (int i=0;i<n;++i) for (int j=i+1;j<n;++j) {
            if (guess_shared && (i!=0 || j!=1)) {
                op[i][j]=op[0][1]; op[j][i]=op[1][0]; continue;
            }
            op[i][j]=op[j][i]=Table(q,Vec(q));
            for (int a=0;a<q;++a) for (int b=0;b<q;++b) {
                x[i]=inverse[i][a]; x[j]=inverse[j][b];
                op[i][j][a][b]=op[j][i][b][a]=a==e? b : b==e? a : ask(x);
            }
            x[i]=x[j]=0;
        }
    }
};

using Triple = std::array<int,3>;
// Bit k denotes that the other two inputs can be combined first.
struct Search {
    const Charts& c;
    const Ask& ask;
    std::map<Triple,int> memo;
    int triple_mask(Triple t) {
        if (memo.count(t)) return memo.at(t);
        int mask=0;
        for (int k=0;k<3;++k)
            if (c.op[t[(k+1)%3]][t[k]]==c.op[t[(k+2)%3]][t[k]]) mask|=1<<k;
        if (!mask) throw Reject("incompatible pair tables");
        for (int a=0;a<c.q;++a) for (int b=0;b<c.q;++b) for (int d=0;d<c.q;++d) {
            if ((mask & (mask-1))==0) return memo[t]=mask;
            Triple v{a,b,d},pred{};
            if (a==c.e || b==c.e || d==c.e) continue;
            std::set<int> values;
            for (int k=0;k<3;++k) if (mask&(1<<k)) {
                int i=(k+1)%3,j=(k+2)%3;
                int ab=c.op[t[i]][t[j]][v[i]][v[j]];
                pred[k]=c.op[t[i]][t[k]][ab][v[k]];
                values.insert(pred[k]);
            }
            if (values.size()<2) continue;
            Vec x(c.n);
            for (int i=0;i<3;++i) x[t[i]]=c.inverse[t[i]][v[i]];
            int r=ask(x);
            for (int k=0;k<3;++k) if (pred[k]!=r) mask &= ~(1<<k);
            if (!mask) throw Reject("incompatible triple");
        }
        return memo[t]=mask;
    }
    Program recover(bool doubles_only=false, bool full=false) {
        if (full) for (int i=0;i<c.n;++i) for(int j=i+1;j<c.n;++j)
            for(int k=j+1;k<c.n;++k) triple_mask({i,j,k});
        Program p{c.singles,{}};
        Vec live(c.n);
        std::iota(live.begin(),live.end(),0);
        while (live.size()>1) {
            int a=-1,b=-1;
            for (int i: live) {
                for (int j: live) if (j>i) {
                    bool ok=true;
                    for (int k: live) if (k!=i && k!=j && c.op[i][k]!=c.op[j][k]) {
                        ok=false; break;
                    }
                    if (!ok) continue;
                    if (!doubles_only) for (int k: live) if (k!=i && k!=j) {
                        Triple t{i,j,k};
                        std::sort(t.begin(),t.end());
                        int bit=1<<int(std::find(t.begin(),t.end(),k)-t.begin());
                        if (!(triple_mask(t)&bit)) {ok=false;break;}
                    }
                    if (ok) {a=i;b=j;break;}
                }
                if (a>=0) break;
            }
            if (a<0) throw Reject("no legal contraction");
            p.steps.push_back({a,b,c.op[a][b]});
            live.erase(std::find(live.begin(),live.end(),b));
        }
        return p;
    }
};

// Stronger special-case comparator: all measured tables identical, symmetric.
// Insert each new leaf at an unknown edge (including the stem above the root).
// For each pivot split, attachment in left, right, or outside gives three
// different rooted triplets. Choose a balanced split of remaining edges.
inline Program insert(const Charts& c,const Ask& ask,int random_budget,unsigned seed) {
    auto& op=c.op[0][1];
    for (int i=0;i<c.n;++i) for(int j=0;j<c.n;++j)
        if (i!=j && op!=c.op[i][j]) throw Reject("not homogeneous symmetric");
    struct Probe {Triple v,pred;};
    std::vector<Probe> probes;
    for(int a=0;a<c.q;++a) for(int b=0;b<c.q;++b) for(int d=0;d<c.q;++d)
        if(a!=c.e && b!=c.e && d!=c.e)
            probes.push_back({{a,b,d},{op[op[a][d]][b],op[op[b][d]][a],op[op[a][b]][d]}});
    std::mt19937 rng(seed);
    struct Node {int left,right,mask;};
    std::vector<Node> tree{{-1,-1,1}};
    int root=0;
    for (int k=1;k<c.n;++k) {
        Vec possible(tree.size());
        std::iota(possible.begin(),possible.end(),0);
        while (possible.size()>1) {
            int best=c.n*3,pivot=-1;
            Vec bins;
            for (int h=0;h<int(tree.size());++h) if(tree[h].left>=0) {
                int l=tree[tree[h].left].mask,r=tree[tree[h].right].mask;
                Vec tmp;
                Triple counts{};
                for(int pos:possible) {
                    int m=tree[pos].mask;
                    int bin=(m&l)==m?0:(m&r)==m?1:2;
                    tmp.push_back(bin);
                    ++counts[bin];
                }
                int score=*std::max_element(counts.begin(),counts.end());
                if(score<best) {pivot=h;best=score;bins=tmp;}
            }
            assert(pivot>=0 && best<=int((possible.size()+1)/2));
            int choice=-1, worst=int(possible.size());
            if(random_budget==0) break; // uniform completion after budget exhaustion
            if(random_budget>0) {choice=int(rng()%probes.size()); --random_budget;}
            else {
                for(int j=0;j<int(probes.size());++j) {
                    Vec count(c.q);
                    for(int b:bins) ++count[probes[j].pred[b]];
                    int w=*std::max_element(count.begin(),count.end());
                    if (w<worst) {choice=j;worst=w;}
                }
                if(choice<0) throw Reject("no separating probe");
                assert(3*worst<=2*int(possible.size()));
            }
            auto& h=tree[pivot];
            Triple t{__builtin_ctz(unsigned(tree[h.left].mask)),
                     __builtin_ctz(unsigned(tree[h.right].mask)),k};
            Vec x(c.n);
            for(int i=0;i<3;++i) x[t[i]]=c.inverse[t[i]][probes[choice].v[i]];
            int y=ask(x);
            Vec next;
            for(size_t i=0;i<possible.size();++i)
                if(probes[choice].pred[bins[i]]==y) next.push_back(possible[i]);
            if(next.empty()) throw Reject("inconsistent response");
            possible.swap(next);
        }
        int pos=possible[rng()%possible.size()], parent=int(tree.size())+1;
        int m=tree[pos].mask;
        for (auto& h:tree) if ((m&h.mask)==m && h.mask!=m) {
            if(h.left==pos) h.left=parent;
            if(h.right==pos) h.right=parent;
            h.mask|=1<<k;
        }
        tree.push_back({-1,-1,1<<k});
        tree.push_back({pos,parent-1,m|(1<<k)});
        if(pos==root) root=parent;
    }
    Program p{c.singles,{}};
    std::function<int(int)> compile=[&](int idx){
        auto& h=tree[idx];
        if(h.left<0) return __builtin_ctz(unsigned(h.mask));
        int i=compile(h.left),j=compile(h.right);
        p.steps.push_back({i,j,op});
        return i;
    };
    compile(root);
    return p;
}
}
