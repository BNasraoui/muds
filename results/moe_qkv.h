#pragma once

// A temporary pool address can recur in every layer. Keep the lifetime
// of one packed input strictly inside a single Q, V, K projection group.
struct QkvOrder {
    enum Action { invalid,first,reuse };
    const void *source=nullptr,*buffer=nullptr,*stream=nullptr;
    int next=0;
    bool pending=false;

    bool complete() const { return !next && !pending; }
    Action quant(const void *x,const void *dst,const void *s) {
        if (pending || !x || !dst || (next && (x!=source || s!=stream))) return invalid;
        source=x;
        buffer=dst;
        stream=s;
        pending=true;
        return next?reuse:first;
    }
    bool project(int rows,const void *input,const void *s) {
        if (!pending || rows!=(next?512:4096) || input!=buffer || s!=stream) return false;
        pending=false;
        next=(next+1)%3;
        return true;
    }
};
