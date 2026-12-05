// Scope timers for profiling builds (make profile, -DCSI_PROFILE): PROF("name") accumulates the scope's wall time per
// thread, printed to stderr at exit. Compiled out otherwise.
#pragma once

#ifdef CSI_PROFILE
#include <chrono>
#include <cstdio>
#include <map>
#include <string>

namespace csi::prof {

struct Table {
    std::map<std::string, std::pair<double, long>> t;
    ~Table() {
        for (auto& [k, v] : t) std::fprintf(stderr, "prof %-28s %9.3f ms %7ld calls\n", k.c_str(), v.first * 1e3, v.second);
    }
};
inline Table& table() {
    static Table tab;
    return tab;
}
struct Scope {
    const char* name;
    std::chrono::steady_clock::time_point a = std::chrono::steady_clock::now();
    explicit Scope(const char* n) : name(n) {}
    ~Scope() {
        auto& e = table().t[name];
        e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        e.second++;
    }
};

}  // namespace csi::prof

#define PROF_CAT2(a, b) a##b
#define PROF_CAT(a, b) PROF_CAT2(a, b)
#define PROF(name) ::csi::prof::Scope PROF_CAT(prof_scope_, __LINE__)(name)
#else
#define PROF(name) ((void)0)
#endif
