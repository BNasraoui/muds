#include "moe_neuron.h"
#include <cassert>
#include <vector>

int main() {
    NeuronMask mask{};
    float x[768]{};
    assert(!mask.seen);
    x[0]=-4; x[1]=1; x[766]=2; x[767]=3;
    mask.observe(x);
    assert(mask.seen && mask.keep(0)==0 && mask.keep(766)==767);
    x[0]=0; x[1]=-3;
    mask.observe(x);
    assert(mask.keep(0)==0);
    mask.observe(x);
    assert(mask.keep(0)==1);

    // Prefix already includes the last fully decoded input; the pending
    // token has been emitted but is not yet in KV. 9 is EOS.
    using Tokens=std::vector<int>;
    auto run=[](Tokens drafts,Tokens target,int space,Tokens expected,int accepted) {
        Tokens kv{6,7},out;
        auto draft=[&](int id) {
            kv.push_back(id);
            return drafts.at(kv.size()-3);
        };
        auto rewind=[&](int pos) {
            assert(pos<=int(kv.size()));
            kv.resize(pos);
        };
        auto verify=[&](int *ids,int n) {
            assert(kv==Tokens({6,7}) && n==int(target.size()));
            kv.insert(kv.end(),ids,ids+n);
            return target;
        };
        int proposed=speculate(8,2,space,2,draft,rewind,verify,
            [](int id){return id==9;},[&](int id){out.push_back(id);});
        assert(out==expected && proposed==int(target.size())-1);
        assert(int(kv.size())==3+accepted && kv[2]==8);
        for (int i=0;i<accepted;i++) assert(kv[3+i]==expected[i]);
    };
    run({1,2},{1,2,3},3,{1,2,3},2);
    run({1,2},{5,2,3},3,{5},0);
    run({1,2},{1,5,3},3,{1,5},1);
    run({9},{9,4},3,{9},0);
    run({1,2},{1,9,4},3,{1,9},1);
    run({1},{1,2},2,{1,2},1);

    // Serial verification must never feed a rejected candidate into KV.
    int block[]={8,1,2};
    Tokens seen;
    int checked=0;
    auto target=verify_serial(block,3,[&](int id) {
        seen.push_back(id);
        return id==8?1:5;
    },[](int id){return id==9;},checked);
    assert(checked==2 && seen==Tokens({8,1}) && target[0]==1 && target[1]==5);
}
