#include "mtp.hpp"
#include <cassert>

int main() {
    using namespace sin_mtp;
    Tree t{4, {{{0, 3}, {0, 5}, {1, 6}, {2, 7}}}, {5, 6, 7, 8, 9}};
    auto d = verify(t, 10, -1);
    assert(d.valid && d.checkpoint == 4 && d.emitted == 3);
    assert(d.tokens[0] == 5 && d.tokens[1] == 7 && d.tokens[2] == 9);
    d = verify(t, 10, 7);
    assert(d.valid && d.checkpoint == 4 && d.emitted == 2);
    t.target[2] = 6; // matches the other branch only
    d = verify(t, 10, -1);
    assert(d.valid && d.checkpoint == 2 && d.emitted == 2 && d.tokens[1] == 6);
    t.target[0] = 1;
    d = verify(t, 10, -1);
    assert(d.valid && d.checkpoint == 0 && d.emitted == 1 && d.tokens[0] == 1);
    t.edges[1] = {0, 3};
    assert(!verify(t, 10, -1).valid);
    t.edges[1] = {2, 3};
    assert(!verify(t, 10, -1).valid);
    t = {};
    t.count = capacity;
    for (int i = 0; i < int(capacity); ++i) t.edges[i] = {i, 0};
    d = verify(t, 10, -1);
    assert(d.valid && d.emitted == capacity + 1 && d.checkpoint == int(capacity));
    assert(!verify(t, 0, -1).valid);
    t.target[capacity] = 10;
    assert(!verify(t, 10, -1).valid);
    ++t.count;
    assert(!verify(t, 10, -1).valid);
}
