#pragma once
#include <algorithm>
#include <cmath>

// Per request. Count matches, excluding both the guaranteed target token
// and the prompt-derived opening. Re-probe after a single target-only step.
struct VerifyBudget {
    int recent[6]{},next=0,seen=0,total=0;
    bool narrow=false,probe=false;

    int positions() const {
        if (seen==6 && !total && !probe) return 1;
        return narrow?8:16;
    }
    void skipped() {probe=true;}
    void observe(int matches) {
        total+=matches-recent[next];
        recent[next]=matches;
        next=(next+1)%6;
        seen=std::min(6,seen+1);
        probe=false;
        if (matches>=5 || total>=15) narrow=false;
        else if (seen==6 && total<=10) narrow=true;
    }
};

struct SpanChoice {
    int main,split,side;
};

struct Paths {
    int main=1,count=0,length[16]={};
};

inline constexpr float tile_cost[]={0,0,.4f,.9f,1.5f,2.3f,2.9f,3.4f,4.5f,5.2f,5.4f,6.3f,6.5f,9.5f,9.7f,7.5f,7.7f};

struct Fan {
    int main=1,count=0,split[3]{},rank[3]{},length[3]{};
};

// Only verified matches from this request inform the next proposal.
// Exclude the opening and the one guaranteed token in every pass.
struct FanHistory {
    int rounds=0,matches=0;
    void observe(int accepted) {++rounds; matches+=accepted;}
    bool uncertain() const {return rounds>=4 && matches<3*rounds;}
};

// Allow several siblings at the same uncertain token. Only the first
// four draft positions have third/fourth choices. The score estimates
// useful tokens per tile; the 8B pass still verifies every proposed ID.
inline Fan choose_fan(const float *gaps,const float extra[2][4],int n,int room,
                      float temperature,int limit) {
    float odds[16][3]={},prefix[16]={1},expected=1,score=1;
    Fan best;
    for (int m=2;m<=std::min(room,n+1);m++) {
        int at=m-1;
        float mass=1;
        for (int r=0;r<(at<=4?3:1);r++) {
            float gap=r?extra[r-1][at-1]:gaps[at-1];
            odds[at][r]=std::exp(-gap/temperature);
            mass+=odds[at][r];
        }
        prefix[at]=prefix[at-1]/mass;
        expected+=prefix[at];
        Fan plan{m};
        float gain=expected;
        for (int width=m;;width++) {
            float value=gain-.15f*tile_cost[width]-.045f*plan.count;
            if (value>score) {
                score=value;
                best=plan;
            }
            if (width==room) break;
            float largest=0;
            int which=-1,split=0,rank=0;
            for (int s=1;s<m;s++) for (int r=0;r<(s<=4?3:1);r++) {
                int i=0;
                while (i<plan.count && (plan.split[i]!=s || plan.rank[i]!=r+2)) ++i;
                if (i==limit) continue;
                int k=plan.length[i];
                if (s+k>=m) continue;
                float delta=prefix[s+k]*odds[s][r]*std::pow(.78f,float(k));
                if (delta>largest) {
                    largest=delta;
                    which=i;
                    split=s;
                    rank=r+2;
                }
            }
            if (which<0) break;
            if (which==plan.count) {
                plan.split[which]=split;
                plan.rank[which]=rank;
                ++plan.count;
            }
            ++plan.length[which];
            gain+=largest;
        }
    }
    return best;
}

// Sibling paths start at distinct runner-up choices along the main line.
// Each extension has non-increasing marginal probability; charge all paths
// against the same verifier tile and the same available context.
inline Paths choose_paths(const float *gaps,int n,int tree,int space,float temperature,int limit) {
    float odds[16]={},prefix[16]={1},expected=1,score=1;
    Paths best;
    for (int m=2;m<=n+1;m++) {
        odds[m-1]=std::exp(-gaps[m-2]/temperature);
        prefix[m-1]=prefix[m-2]/(1+1.25f*odds[m-1]);
        expected+=prefix[m-1];
        Paths plan{m};
        float gain=expected;
        for (int width=m;;width++) {
            float value=gain-.15f*tile_cost[width]-.045f*plan.count;
            if (value>score) {
                score=value;
                best=plan;
            }
            if (width>=std::min({space,tree,16})) break;
            float max_gain=0;
            int at=0;
            for (int s=1;s<m;s++) {
                int k=plan.length[s];
                if ((!k && plan.count>=limit) || s+k>=m) continue;
                float extra=prefix[s+k]*odds[s]*std::pow(.78f,float(k));
                if (extra>max_gain) {
                    max_gain=extra;
                    at=s;
                }
            }
            if (!at) break;
            if (!plan.length[at]++) ++plan.count;
            gain+=max_gain;
        }
    }
    return best;
}

// Price more positions at the marginal cost of the corresponding Pascal
// tile, in ms. The probability model is only a scheduling heuristic.
inline SpanChoice choose_span(const float *gaps,int n,int tree,int space,float temperature,
                              bool reprice=false) {
    constexpr float original[]={0,26.5f,27.1f,28,29,29.5f,30,30.7f,31,34,34,36,36,41,41,44,44};
    // The shared 16-wide panel replaces the slower 14-wide tail at
    // positions 15 and 16. Its cost need not increase monotonically.
    constexpr float panel[]={0,26,26.4f,26.8f,27,27.5f,28,28.5f,29.5f,
                             30,30,31,31,33.5f,33.5f,31.9f,31.9f};
    const auto *ms=reprice?panel:original;
    float prefix[16]={1},odds[16]={};
    SpanChoice best{1,0,0};
    float score=1;
    for (int i=1;i<=n;i++) {
        odds[i]=std::exp(-gaps[i-1]/temperature);
        prefix[i]=prefix[i-1]/(1+1.25f*odds[i]);
    }
    float expected=1;
    for (int m=2;m<=n+1;m++) {
        expected+=prefix[m-1];
        auto evaluate=[&](int split,int side,float gain) {
            float cost=ms[m+side]-ms[1]+(side?0.4f:0);
            float value=expected+gain-0.15f*cost;
            if (value>score) {
                score=value;
                best={m,split,side};
            }
        };
        evaluate(0,0,0);
        for (int split=1;split<m;split++) {
            float alt=0,discount=1;
            int limit=std::min({m-split,space-m,tree-m,16-m});
            for (int k=1;k<=limit;k++) {
                alt+=prefix[split+k-1]*odds[split]*discount;
                discount*=0.78f;
                evaluate(split,k,alt);
            }
        }
    }
    return best;
}
