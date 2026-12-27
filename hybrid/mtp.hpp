#pragma once

#include <array>
#include <cstddef>

namespace sin_mtp {
// Root 0 is already committed. Each edge consumes one candidate. Target
// argmaxes must be scored using only the ancestry of the corresponding node.
constexpr std::size_t capacity = 32;
struct Edge {
    int parent, token;
};
struct Tree {
    std::size_t count;
    std::array<Edge, capacity> edges; // edges[i] leads to node i+1
    std::array<int, capacity + 1> target;
};
struct Decision {
    bool valid = false;
    int checkpoint = 0; // restore this entire state, not just a KV length
    std::size_t emitted = 0;
    std::array<int, capacity + 1> tokens{};
};

// Greedy only. A correction or bonus is emitted but not yet consumed. If EOS
// matches an edge, select that checkpoint and stop without emitting a bonus.
inline Decision verify(const Tree &tree, int vocab, int eos) {
    if (tree.count > capacity || vocab <= 0 || eos < -1 || eos >= vocab)
        return {};
    for (std::size_t i = 0; i <= tree.count; ++i) {
        if (tree.target[i] < 0 || tree.target[i] >= vocab) return {};
        if (!i) continue;
        const auto edge = tree.edges[i - 1];
        if (edge.parent < 0 || edge.parent >= static_cast<int>(i) ||
            edge.token < 0 || edge.token >= vocab) return {};
        for (std::size_t j = 0; j < i - 1; ++j)
            if (tree.edges[j].parent == edge.parent && tree.edges[j].token == edge.token)
                return {};
    }
    Decision out{};
    out.valid = true;
    while (true) {
        const int next = tree.target[out.checkpoint];
        out.tokens[out.emitted++] = next;
        int child = 0;
        for (std::size_t i = 0; i < tree.count; ++i) {
            if (tree.edges[i].parent == out.checkpoint && tree.edges[i].token == next) {
                child = static_cast<int>(i + 1);
                break;
            }
        }
        if (!child) break;
        out.checkpoint = child;
        if (next == eos) break;
    }
    return out;
}
} // namespace sin_mtp
