#include <cassert>
#include <vector>
#include "repeat.hpp"

int main() {
    std::vector<int> answer{123,456};
    for (int i=0;i<63;i++) answer.push_back(77);
    assert(!repeating_suffix(answer));
    answer.push_back(77);
    assert(repeating_suffix(answer));
    answer.clear();
    // A chorus repeated three times isn't a stuck loop.
    for (int i=0;i<3*38;i++) answer.push_back(i%38);
    assert(!repeating_suffix(answer));
    for (int i=0;i<3*38;i++) answer.push_back(i%38);
    assert(repeating_suffix(answer));
    answer.back()=1000;
    assert(!repeating_suffix(answer));
    answer.clear();
    for (int i=0;i<72;i++) answer.push_back(i%9);
    assert(repeating_suffix(answer));
}
