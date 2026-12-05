#include "model.hpp"

#include <cmath>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "model_data.inc"
#include "numeric.hpp"

namespace csi {

namespace {

namespace MD = model_data;

constexpr double LOG_FLOOR = 1e-6, MAD_SD = 1.4826, SPREAD_MIN = 1e-9, SHRINK = 0.5;

constexpr bool same(const char* a, const char* b) {
    while (*a && *a == *b) {
        a++;
        b++;
    }
    return *a == *b;
}

constexpr bool channels_match() {
    for (int c = 0; c < N_CH; c++)
        if (!same(MD::CHANNELS[c], CHANNEL_NAMES[c])) return false;
    return true;
}
static_assert(sizeof(MD::CHANNELS) / sizeof(MD::CHANNELS[0]) == N_CH, "model channel count");
static_assert(channels_match(), "the exported model's channel order differs from series.hpp");

using Stats = RefStats;

// tfm_phys._stats on logged minutes (minute r, channel c at rows[r * N_CH + c]): median and MAD x MAD_SD per channel
// over every second (SD, then 1, where the MAD is 0).
Stats stats_of(const std::vector<const double*>& rows) {
    Stats s{};
    std::vector<double> v, d;
    const size_t R = rows.size() / N_CH;
    for (int c = 0; c < N_CH; c++) {
        v.clear();
        for (size_t r = 0; r < R; r++) {
            const double* row = rows[r * N_CH + size_t(c)];
            v.insert(v.end(), row, row + N_SEC);
        }
        d = v;
        const double med = nanmedian_inplace(d.data(), d.size());
        d.clear();
        for (double x : v) d.push_back(std::fabs(x - med));
        const double mad = nanmedian_inplace(d.data(), d.size()) * MAD_SD;
        // np.nanstd
        double sum = 0, cnt = 0;
        for (double x : v)
            if (!std::isnan(x)) {
                sum += x;
                cnt += 1;
            }
        const double avg = sum / cnt;
        double sq = 0;
        for (double x : v)
            if (!std::isnan(x)) sq += (x - avg) * (x - avg);
        const double sd = std::sqrt(sq / cnt);
        s.med[c] = med;
        s.mad[c] = mad > SPREAD_MIN ? mad : (sd > SPREAD_MIN ? sd : 1.0);
    }
    return s;
}

// the fold's reference minutes, without minute `skip` (-1: all five)
Stats ref_stats(const FoldParams& f, int skip) {
    std::vector<const double*> rows;
    for (int r = 0; r < N_REF; r++)
        if (r != skip)
            for (int c = 0; c < N_CH; c++) rows.push_back(f.ref + (size_t(r) * N_CH + size_t(c)) * N_SEC);
    return stats_of(rows);
}

// tfm_phys.log_channels: the log channels clipped at LOG_FLOOR and logged (NaN stays NaN)
void log_channels(std::array<std::array<double, N_SEC>, N_CH>& Z) {
    for (int c : MD::LOG_CH)
        for (auto& x : Z[c]) x = std::log(std::max(x, LOG_FLOOR));
}

const Stats& stats_for(const FoldParams& f, int skip) {
    static std::mutex mu;
    static std::map<std::pair<const FoldParams*, int>, Stats> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto key = std::make_pair(&f, skip);
    auto it = cache.find(key);
    if (it == cache.end()) it = cache.emplace(key, ref_stats(f, skip)).first;
    return it->second;
}

// (x - mean) / sqrt(var + 1e-5) * g + b over the 16 features of each row (numpy's pairwise mean and var).
void layer_norm(double* z, size_t rows, const double* g, const double* b) {
    double t[D_MODEL];
    for (size_t r = 0; r < rows; r++) {
        double* x = z + r * D_MODEL;
        const double mean = pairwise_sum(x, D_MODEL) / D_MODEL;
        for (int d = 0; d < D_MODEL; d++) t[d] = (x[d] - mean) * (x[d] - mean);
        const double var = pairwise_sum(t, D_MODEL) / D_MODEL;
        const double den = std::sqrt(var + 1e-5);
        for (int d = 0; d < D_MODEL; d++) x[d] = (x[d] - mean) / den * g[d] + b[d];
    }
}

// tfm_model.forward: one token a second, Linear 2C -> 16, learned position, CLS, one post-norm encoder layer (2 heads,
// FFN 32), Linear 16 -> 1. in: (2C, T) row-major.
double forward(const FoldParams& P, const double* in) {
    constexpr int T = N_SEC, R = N_SEC + 1, H = 2, DH = D_MODEL / H, FF = 32;
    std::vector<double> z(R * D_MODEL), qkv(R * 3 * D_MODEL), att(R * D_MODEL), a(R), y(R * D_MODEL), f(FF);
    for (int d = 0; d < D_MODEL; d++) z[d] = P.cls[d];
    for (int t = 0; t < T; t++)
        for (int d = 0; d < D_MODEL; d++) {
            double s = 0;
            for (int c = 0; c < N_IN; c++) s += in[c * T + t] * P.inp_w[d * N_IN + c];
            z[(t + 1) * D_MODEL + d] = (s + P.inp_b[d]) + P.pos[t * D_MODEL + d];
        }
    for (int r = 0; r < R; r++)
        for (int o = 0; o < 3 * D_MODEL; o++) {
            double s = 0;
            for (int d = 0; d < D_MODEL; d++) s += z[r * D_MODEL + d] * P.in_w[o * D_MODEL + d];
            qkv[r * 3 * D_MODEL + o] = s + P.in_b[o];
        }
    const double scale = std::sqrt(double(DH));
    for (int h = 0; h < H; h++)
        for (int r = 0; r < R; r++) {
            const double* q = &qkv[r * 3 * D_MODEL + h * DH];
            double mx = -INFINITY;
            for (int c = 0; c < R; c++) {
                const double* k = &qkv[c * 3 * D_MODEL + D_MODEL + h * DH];
                double s = 0;
                for (int d = 0; d < DH; d++) s += q[d] * k[d];
                a[c] = s / scale;
                mx = std::max(mx, a[c]);
            }
            for (int c = 0; c < R; c++) a[c] = std::exp(a[c] - mx);
            const double sum = pairwise_sum(a.data(), R);
            for (int c = 0; c < R; c++) a[c] /= sum;
            for (int d = 0; d < DH; d++) {
                double s = 0;
                for (int c = 0; c < R; c++) s += a[c] * qkv[c * 3 * D_MODEL + 2 * D_MODEL + h * DH + d];
                att[r * D_MODEL + h * DH + d] = s;
            }
        }
    for (int r = 0; r < R; r++)
        for (int o = 0; o < D_MODEL; o++) {
            double s = 0;
            for (int d = 0; d < D_MODEL; d++) s += att[r * D_MODEL + d] * P.out_w[o * D_MODEL + d];
            y[r * D_MODEL + o] = (z[r * D_MODEL + o] + s) + P.out_b[o];
        }
    layer_norm(y.data(), R, P.n1_g, P.n1_b);
    for (int r = 0; r < R; r++) {
        for (int k = 0; k < FF; k++) {
            double s = 0;
            for (int d = 0; d < D_MODEL; d++) s += y[r * D_MODEL + d] * P.l1_w[k * D_MODEL + d];
            f[k] = std::max(s + P.l1_b[k], 0.0);
        }
        for (int o = 0; o < D_MODEL; o++) {
            double s = 0;
            for (int k = 0; k < FF; k++) s += f[k] * P.l2_w[o * FF + k];
            z[r * D_MODEL + o] = (y[r * D_MODEL + o] + s) + P.l2_b[o];
        }
    }
    layer_norm(z.data(), R, P.n2_g, P.n2_b);
    double s = 0;
    for (int d = 0; d < D_MODEL; d++) s += z[d] * P.h_w[d];
    return s + P.h_b[0];
}

}  // namespace

const FoldParams* find_fold(const std::string& name) {
    for (const auto& f : MD::FOLDS)
        if (name == f.name) return &f;
    return nullptr;
}

const char* const* fold_names(int* count) {
    static std::vector<const char*> names;
    if (names.empty())
        for (const auto& f : MD::FOLDS) names.push_back(f.name);
    *count = int(names.size());
    return names.data();
}

bool rate_ok(double rate_hz) { return std::isfinite(rate_hz) && rate_hz >= MD::MIN_RATE_HZ; }

RefStats reference_from(const std::vector<Series>& minutes) {
    std::vector<std::array<std::array<double, N_SEC>, N_CH>> logged(minutes.size());
    std::vector<const double*> rows;
    for (size_t r = 0; r < minutes.size(); r++) {
        logged[r] = minutes[r].X;
        log_channels(logged[r]);
        for (int c = 0; c < N_CH; c++) rows.push_back(logged[r][c].data());
    }
    return stats_of(rows);
}

Verdict judge(const Series& s, const FoldParams& fold, const std::string& stem, const RefStats* ref) {
    int skip = -1;
    for (int r = 0; r < N_REF; r++)
        if (stem == fold.ref_keys[r]) skip = r;
    const Stats& st = ref ? *ref : stats_for(fold, skip);
    Verdict v;
    auto& Z = v.Z;
    for (int c = 0; c < N_CH; c++) Z[c] = s.X[c];
    log_channels(Z);
    for (int c : MD::CAL_CH) {
        const double sd = std::exp((1 - SHRINK) * std::log(st.mad[c]) + SHRINK * std::log(fold.pool[c]));
        for (auto& x : Z[c]) x = (x - st.med[c]) / sd;
    }
    // the fold's training standardisation, missing -> 0, availability appended; float32 as the training input
    std::vector<double> in(N_IN * N_SEC);
    for (int c = 0; c < N_CH; c++)
        for (int t = 0; t < N_SEC; t++) {
            const double u = (Z[c][t] - fold.mu[c]) / fold.sd[c];
            in[c * N_SEC + t] = double(float(std::isfinite(u) ? u : 0.0));
            in[(N_CH + c) * N_SEC + t] = std::isfinite(s.X[c][t]) ? 1.0 : 0.0;
        }
    const double logit = forward(fold, in.data());
    v.p = 1 / (1 + std::exp(-logit));
    v.label = v.p > MD::THRESHOLD;
    return v;
}

}  // namespace csi
