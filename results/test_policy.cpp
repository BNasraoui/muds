#include <cassert>
#include "policy.hpp"

int main() {
    VerifyBudget budget;
    assert(budget.positions()==16);
    for (int i=0;i<6;i++) budget.observe(i%2+1);
    assert(budget.positions()==8);
    for (int i=0;i<6;i++) budget.observe(0);
    assert(budget.positions()==1);
    budget.skipped();
    assert(budget.positions()==8);
    budget.observe(6);
    assert(budget.positions()==16);
    for (int i=0;i<30;i++) {
        budget.observe(6);
        assert(budget.positions()==16);
    }
    assert(VerifyBudget{}.positions()==16);
    // Do not switch based on the prompt or on one early miss.
    FanHistory history;
    for (int i=0;i<4;i++) {
        assert(!history.uncertain());
        history.observe(1);
    }
    assert(history.uncertain());
    history.observe(15);
    assert(!history.uncertain());
    for (int i=0;i<8;i++) history.observe(0);
    assert(history.uncertain());
    assert(!FanHistory{}.uncertain());
    float certain[15],uncertain[15];
    for (int i=0;i<15;i++) {
        certain[i]=15;
        uncertain[i]=0;
    }
    auto long_run=choose_span(certain,15,16,512,1.f);
    assert(long_run.main==16 && long_run.side==0);
    // With a flat marginal price, even weak later positions can be
    // worth verifying. The original schedule still prices longer tiles.
    float moderate[15];
    std::fill_n(moderate,15,1.6f);
    auto original=choose_span(moderate,15,0,16,1.f);
    auto panel=choose_span(moderate,15,0,16,1.f,true);
    assert(original.main<panel.main && panel.main==16);
    certain[0]=0;
    auto split=choose_span(certain,6,12,512,1.f);
    assert(split.split==1 && split.side>0);
    certain[3]=0;
    auto multi=choose_paths(certain,7,16,512,1.f,3);
    assert(multi.count>=2 && multi.length[1] && multi.length[4]);
    // When four choices tie at the first token but the next guesses are
    // unambiguous, every alternate should fork at the same logical depth.
    float flat[15]={},extra[2][4]={{0,30,30,30},{0,40,40,40}};
    std::fill_n(flat+1,14,12.f);
    auto fan=choose_fan(flat,extra,7,16,.8f,3);
    assert(fan.count==3);
    for (int i=0;i<3;i++) assert(fan.split[i]==1 && fan.rank[i]==i+2);
    for (int n=0;n<=15;n++) for (int room=n+1;room<=16;room++) {
        auto plan=choose_fan(uncertain,extra,n,room,.8f,3);
        int total=plan.main;
        assert(plan.main>=1 && plan.main<=n+1 && plan.count<=3);
        for (int i=0;i<plan.count;i++) {
            assert(plan.rank[i]>=2 && plan.rank[i]<=4 && plan.split[i]>=1);
            assert(plan.rank[i]==2 || plan.split[i]<=4);
            assert(plan.length[i]>0 && plan.split[i]+plan.length[i]<=plan.main);
            for (int j=0;j<i;j++)
                assert(plan.split[i]!=plan.split[j] || plan.rank[i]!=plan.rank[j]);
            total+=plan.length[i];
        }
        assert(total<=room);
    }
    for (int n=0;n<=15;n++) for (int room=n+1;room<=16;room++) {
        auto paths=choose_paths(uncertain,n,16,room,1.f,3);
        assert(paths.main>=1 && paths.main<=n+1);
        int total=paths.main,branches=0;
        for (int i=1;i<16;i++) if (paths.length[i]) {
            assert(i+paths.length[i]<=paths.main);
            total+=paths.length[i];
            ++branches;
        }
        assert(total<=room && branches==paths.count && branches<=3);
    }
    for (bool aligned:{false,true}) for (int n=0;n<=15;n++) for (int space=n+1;space<=32;space++) {
        auto plan=choose_span(uncertain,n,8,space,1.f,aligned);
        assert(plan.main>=1 && plan.main<=n+1);
        assert(plan.main+plan.side<=space);
        if (plan.side) {
            assert(plan.main+plan.side<=8 && plan.split>=1);
            assert(plan.split+plan.side<=plan.main);
        }
    }
}
