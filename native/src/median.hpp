// A median-selection network for the median over a row of m values (the steps' median over subcarriers): Batcher's
// odd-even merge sort on the next power of two (the padding wires hold +inf and never move), pruned to the comparators
// the middle rank(s) depend on. Applied to a block of rows at once, one per lane, so it vectorises and never branches.
#pragma once

#include <algorithm>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace csi {

struct MedianNet {
    int m = 0, lo = 0, hi = 0;               // the median is (v[lo] + v[hi]) / 2 (lo == hi for odd m)
    std::vector<std::pair<int, int>> ce;     // comparators (a < b): v[a] = min, v[b] = max
};

inline const MedianNet& median_net(int m) {
    thread_local std::map<int, std::unique_ptr<MedianNet>> cache;
    auto it = cache.find(m);
    if (it != cache.end()) return *it->second;
    int p = 1;
    while (p < m) p <<= 1;
    std::vector<std::pair<int, int>> all;
    for (int q = 1; q < p; q <<= 1)
        for (int k = q; k >= 1; k >>= 1)
            for (int j = k % q; j + k < p; j += 2 * k)
                for (int i = 0; i < std::min(k, p - j - k); i++)
                    if ((i + j) / (2 * q) == (i + j + k) / (2 * q) && i + j + k < m) all.emplace_back(i + j, i + j + k);
    auto net = std::make_unique<MedianNet>();
    net->m = m;
    net->lo = (m - 1) / 2;
    net->hi = m / 2;
    std::vector<char> need(size_t(std::max(m, 1)), 0);
    if (m > 0) need[size_t(net->lo)] = need[size_t(net->hi)] = 1;
    for (size_t c = all.size(); c-- > 0;) {
        auto [a, b] = all[c];
        if (need[size_t(a)] || need[size_t(b)]) {
            net->ce.push_back(all[c]);
            need[size_t(a)] = need[size_t(b)] = 1;
        }
    }
    std::reverse(net->ce.begin(), net->ce.end());
    return *cache.emplace(m, std::move(net)).first->second;
}

}  // namespace csi
