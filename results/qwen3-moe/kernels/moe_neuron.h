#pragma once
#include <algorithm>
#include <array>

// Prompt-local activation energy, with a fixed one-of-two budget in
// each adjacent channel pair. Unseen experts always run at full width.
struct NeuronMask {
    float balance[384]{};
    bool seen=false;

    void observe(const float *input) {
        seen=true;
        for (int r=0;r<768;r+=2)
            balance[r/2]+=input[r]*input[r]-input[r+1]*input[r+1];
    }
    int keep(int even) const { return even+(balance[even/2]<0); }
};

// Use the ordinary greedy graph shape and stop at the first correction.
template<class Predict,class Eog>
std::array<int,3> verify_serial(int *block,int size,Predict predict,Eog eog,int &checked) {
    std::array<int,3> target{};
    for (int i=0;i<size;i++) {
        target[i]=predict(block[i]);
        ++checked;
        if (i+1==size || target[i]!=block[i+1] || eog(target[i])) break;
    }
    return target;
}

// Only target outputs reach emit(). KV must end just before the last
// emitted token, including when a guess was rejected or EOS was produced.
template<class Draft,class Rewind,class Verify,class Eog,class Emit>
int speculate(int pending,int pos,int space,int depth,Draft draft,Rewind rewind,
              Verify verify,Eog eog,Emit emit) {
    std::array<int,3> block{pending};
    int guesses=0;
    while (guesses<std::min({depth,space-1,2})) {
        int id=draft(block[guesses]);
        block[++guesses]=id;
        if (eog(id)) break;
    }
    rewind(pos);
    auto target=verify(block.data(),guesses+1);
    for (int i=0;i<=guesses;i++) {
        int id=target[i];
        emit(id);
        if (i==guesses || id!=block[i+1] || eog(id)) {
            if (i<guesses) rewind(pos+i+1);
            break;
        }
    }
    return guesses;
}
