// csi_judge: the final model on the windows of a MediaTek capture, one JSON line per window (the Physics tab's
// evaluate / scripts/verify_deck_model.py, without the web app).
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "capture.hpp"
#include "model.hpp"
#include "pool.hpp"
#include "series.hpp"

namespace {

constexpr double WINDOW_S = 61.0;   // af8.WINDOW_SECONDS

void usage() {
    int nf = 0;
    const char* const* names = csi::fold_names(&nf);
    std::string folds;
    for (int i = 0; i < nf; i++) folds += std::string(i ? ", " : "") + names[i];
    std::fprintf(stderr,
                 "usage: csi_judge [options] CAPTURE.bin\n"
                 "  --fold NAME     the net and reference minutes (%s; default scnC)\n"
                 "  --stem STEM     the capture's stem for the reference-minute rule (default: file name)\n"
                 "  --ref A,B,...   calibrate with these install empty minutes (captures; window [0, 61) s of each)\n"
                 "                  instead of the fold's reference minutes (stream_phys.Reference)\n"
                 "  --t0 A,B,...    window starts in s from the first frame (default: 0 under 90 s, else every 60 s)\n"
                 "  --t0-file FILE  window starts, one per line\n"
                 "  --threads N     threads (default 1): over the windows when there are several, else inside the one\n"
                 "  --raw           print the raw and calibrated (13, 61) inputs\n"
                 "  --timing        print seconds per stage\n"
                 "  --repeat N      judge every window N times, report the fastest stage times (benchmarking)\n"
                 "  --index         print the capture's frame index instead (one JSON line per frame; tests)\n",
                 folds.c_str());
}

void num(std::string& o, double v) {
    if (!std::isfinite(v)) {
        o += "null";
        return;
    }
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", v);
    o += b;
}

void matrix(std::string& o, const std::array<std::array<double, csi::N_SEC>, csi::N_CH>& M) {
    o += "[";
    for (int c = 0; c < csi::N_CH; c++) {
        o += c ? ",[" : "[";
        for (int t = 0; t < csi::N_SEC; t++) {
            if (t) o += ",";
            num(o, M[c][t]);
        }
        o += "]";
    }
    o += "]";
}

struct Job {
    double t0;
    std::string line;
};

}  // namespace

int main(int argc, char** argv) {
    std::string fold_name = "scnC", stem, t0s, t0file, path, refs;
    bool raw = false, timing = false, index_only = false;
    int threads = 1, repeat = 1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--fold") fold_name = next();
        else if (a == "--stem") stem = next();
        else if (a == "--ref") refs = next();
        else if (a == "--t0") t0s = next();
        else if (a == "--t0-file") t0file = next();
        else if (a == "--threads") threads = std::max(1, std::atoi(next().c_str()));
        else if (a == "--repeat") repeat = std::max(1, std::atoi(next().c_str()));
        else if (a == "--raw") raw = true;
        else if (a == "--index") index_only = true;
        else if (a == "--timing") timing = true;
        else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            usage();
            return 2;
        } else path = a;
    }
    if (path.empty()) {
        usage();
        return 2;
    }
    const csi::FoldParams* fold = csi::find_fold(fold_name);
    if (!fold) {
        std::fprintf(stderr, "unknown fold %s\n", fold_name.c_str());
        return 2;
    }
    if (stem.empty()) {
        size_t s = path.find_last_of('/');
        stem = path.substr(s == std::string::npos ? 0 : s + 1);
        if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".bin") == 0) stem.resize(stem.size() - 4);
    }
    const auto t_index = std::chrono::steady_clock::now();
    std::unique_ptr<csi::Capture> cap;
    try {
        cap = std::make_unique<csi::Capture>(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    if (index_only) {   // mtk.MTKIndex's arrays: stamp, bins, rx slots, real / imaginary offsets per slot, MAC
        const std::vector<uint8_t> uni = cap->count() ? cap->uniform_mask() : std::vector<uint8_t>{};
        std::printf("{\"frames\":%zu,\"width\":%d,\"vectorised\":%s}\n", cap->count(), cap->width,
                    cap->vectorised_layout ? "true" : "false");
        for (size_t i = 0; i < cap->count(); i++)
            std::printf("[%lld,%d,%d,%lld,%lld,%lld,%lld,\"%012llx\",%d]\n", (long long)cap->stamp[i], cap->bins[i],
                        cap->nrx[i], (long long)cap->roff[0][i], (long long)cap->ioff[0][i], (long long)cap->roff[1][i],
                        (long long)cap->ioff[1][i], (unsigned long long)cap->mac[i], uni[i]);
        return 0;
    }
    if (cap->count() < 2) {
        std::fprintf(stderr, "fewer than 2 frames in the capture\n");
        return 1;
    }
    const std::vector<uint8_t> uniform = cap->uniform_mask();
    const double index_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_index).count();

    std::vector<Job> jobs;
    auto add = [&](const std::string& tok) {
        if (!tok.empty()) jobs.push_back({std::strtod(tok.c_str(), nullptr), {}});
    };
    if (!t0file.empty()) {
        std::ifstream in(t0file);
        for (std::string l; std::getline(in, l);) add(l);
    } else if (!t0s.empty()) {
        size_t p = 0;
        while (p <= t0s.size()) {
            size_t q = t0s.find(',', p);
            if (q == std::string::npos) q = t0s.size();
            add(t0s.substr(p, q - p));
            p = q + 1;
        }
    } else {   // tfm_phys.windows_for
        const double dur = cap->times.back() - cap->times.front();
        if (dur < 90.0) jobs.push_back({0.0, {}});
        else
            for (long w = 0; w < long(dur / 60.0); w++) jobs.push_back({60.0 * double(w), {}});
    }

    // the room's own reference from its install empty minutes
    std::unique_ptr<csi::RefStats> ref;
    if (!refs.empty()) {
        std::vector<csi::Series> minutes;
        size_t p = 0;
        while (p <= refs.size()) {
            size_t q = refs.find(',', p);
            if (q == std::string::npos) q = refs.size();
            const std::string f = refs.substr(p, q - p);
            p = q + 1;
            if (f.empty()) continue;
            try {
                const csi::Capture rc(f);
                minutes.push_back(csi::series(csi::load_window(rc, rc.uniform_mask(), 0.0, WINDOW_S)));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "reference %s: %s\n", f.c_str(), e.what());
                return 1;
            }
        }
        ref = std::make_unique<csi::RefStats>(csi::reference_from(minutes));
    }
    // one window: its stages and gate on the threads; several: one window per thread
    std::unique_ptr<csi::Pool> pool;
    if (threads > 1 && jobs.size() == 1) pool = std::make_unique<csi::Pool>(threads);
    auto run = [&](Job& job) {
        std::string& o = job.line;
        o = "{\"stem\":\"" + stem + "\",\"fold\":\"" + fold_name + "\",\"t0\":";
        num(o, job.t0);
        try {
            csi::Timings tm, best;
            csi::Series s;
            csi::Verdict v;
            double judge_s = 0, best_judge = 0, best_wall = 0;
            for (int r = 0; r < repeat; r++) {
                tm = csi::Timings{};
                const auto a = std::chrono::steady_clock::now();
                const csi::WindowGrid G = csi::load_window(*cap, uniform, job.t0, job.t0 + WINDOW_S, pool.get());
                tm.window = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() - G.gate_s;
                tm.gate = G.gate_s;
                s = csi::series(G, &tm, pool.get());
                const auto b = std::chrono::steady_clock::now();
                v = csi::judge(s, *fold, stem, ref.get());
                judge_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
                const double wall_r = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
                best_wall = r == 0 ? wall_r : std::min(best_wall, wall_r);
                if (r == 0) {
                    best = tm;
                    best_judge = judge_s;
                    continue;
                }
                for (auto [x, y] : {std::pair{&best.window, tm.window}, {&best.gate, tm.gate}, {&best.decode, tm.decode},
                                    {&best.series_wall, tm.series_wall},
                                    {&best.steps, tm.steps}, {&best.plf, tm.plf}, {&best.swing, tm.swing},
                                    {&best.farsense, tm.farsense}, {&best.reflection, tm.reflection},
                                    {&best.bs, tm.bs}})
                    *x = std::min(*x, y);
                best_judge = std::min(best_judge, judge_s);
            }
            tm = best;
            judge_s = best_judge;
            o += ",\"frames\":" + std::to_string(s.frames) + ",\"rate_hz\":";
            num(o, s.rate_hz);
            o += std::string(",\"rate_ok\":") + (csi::rate_ok(s.rate_hz) ? "true" : "false") + ",\"T_s\":";
            num(o, s.T_s);
            o += ",\"swing_a\":";
            num(o, s.swing_a);
            o += ",\"swing_ab\":";
            num(o, s.swing_ab);
            o += ",\"w\":";
            num(o, s.w);
            o += ",\"p\":";
            num(o, v.p);
            o += ",\"label\":" + std::to_string(v.label);
            if (raw) {
                o += ",\"raw\":";
                matrix(o, s.X);
                o += ",\"calibrated\":";
                matrix(o, v.Z);
            }
            if (timing) {
                o += ",\"timings\":{";
                const std::pair<const char*, double> st[] = {
                    {"window", tm.window},  {"gate", tm.gate},  {"decode", tm.decode},   {"steps", tm.steps},
                    {"plf", tm.plf},        {"swing", tm.swing},     {"farsense", tm.farsense},
                    {"reflection", tm.reflection}, {"bs", tm.bs},    {"judge", judge_s}};
                for (size_t i = 0; i < std::size(st); i++) {
                    o += std::string(i ? "," : "") + "\"" + st[i].first + "\":";
                    num(o, st[i].second);
                }
                o += "},\"wall_s\":";   // the window's wall time (the stages are CPU seconds)
                num(o, best_wall);
            }
        } catch (const std::exception& e) {
            o += ",\"error\":\"";
            o += e.what();
            o += "\"";
        }
        o += "}";
    };
    const size_t nj = jobs.size();
    if (threads <= 1 || nj <= 1) {
        for (auto& j : jobs) run(j);
    } else {
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < std::min<int>(threads, int(nj)); t++)
            pool.emplace_back([&]() {
                for (size_t i; (i = next.fetch_add(1)) < nj;) run(jobs[i]);
            });
        for (auto& th : pool) th.join();
    }
    for (auto& j : jobs) std::printf("%s\n", j.line.c_str());
    if (timing) std::fprintf(stderr, "index %.6f s, %zu frames\n", index_s, cap->count());
    return 0;
}
