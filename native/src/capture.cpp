#include "capture.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include "gate.hpp"
#include "pool.hpp"
#include "prof.hpp"

namespace csi {

namespace {

constexpr uint8_t MAGIC = 0xAC;
constexpr size_t PREFIX = 3;   // magic + u16 body length
enum Tag : uint8_t { TS = 2, RSSI = 3, BW = 5, MAC = 7, REAL = 8, IMAG = 9, TPI = 15, RPI = 16, SEQ = 18 };
constexpr uint8_t REQUIRED[] = {TS, RSSI, BW, MAC, REAL, IMAG, TPI, RPI, SEQ};
constexpr int PLANE = 0;         // mtk.RPI_PLANE
constexpr int MAX_NULL_RUN = 3;  // mtk.MAX_NULL_RUN
constexpr double LIVE_FRACTION = 0.9;
constexpr int STRIDE = 8;

struct Span { uint32_t off = 0, len = 0; bool present = false; };   // record-relative

// The fields of one record the index reads (the last occurrence of a tag wins, as mtk._class_layout / _walk_records).
struct Rec {
    size_t off = 0;
    uint64_t seq = 0, ts = 0, bw = 0, tpi = 0, rpi = 0;
    Span re, im, mac;
    bool required = true;   // every tag the vectorised scan reads is there
};

uint64_t le(const uint8_t* p, uint32_t len) {
    uint64_t v = 0;
    for (uint32_t j = 0; j < len && j < 8; j++) v |= uint64_t(p[j]) << (8 * j);
    return v;
}

// Parses one record; ``layout`` gets its (tag, offset, length) list for the size-class check.
void parse(const uint8_t* d, size_t off, size_t size, Rec& r, std::vector<uint32_t>& layout) {
    r = Rec{};
    r.off = off;
    layout.clear();
    Span seen[19];
    size_t i = off + PREFIX, end = off + size;
    while (i + 3 <= end) {
        const uint8_t t = d[i];
        const uint32_t len = uint32_t(d[i + 1]) | (uint32_t(d[i + 2]) << 8);
        if (i + 3 + len > end) break;
        if (t < 19) seen[t] = {uint32_t(i + 3 - off), len, true};
        layout.push_back(t);
        layout.push_back(uint32_t(i + 3 - off));
        layout.push_back(len);
        i += 3 + len;
    }
    auto get = [&](uint8_t t) { return seen[t].present ? le(d + off + seen[t].off, seen[t].len) : 0; };
    r.seq = get(SEQ);
    r.ts = get(TS);
    r.bw = get(BW);
    r.tpi = get(TPI);
    r.rpi = get(RPI);
    r.re = seen[REAL];
    r.im = seen[IMAG];
    r.mac = seen[MAC];
    for (uint8_t t : REQUIRED) r.required &= seen[t].present;
}

int bins_of(uint64_t code) { return code == 0 ? 64 : code == 1 ? 128 : code == 2 ? 256 : 0; }

}  // namespace

Capture::Capture(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("cannot stat " + path);
    size = size_t(st.st_size);
    if (size >= PREFIX) {
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("cannot mmap " + path);
        data = static_cast<const uint8_t*>(p);
    }
    const uint8_t* d = data;
    const size_t page = size_t(::sysconf(_SC_PAGESIZE));
    constexpr size_t RELEASE_BYTES = size_t(64) << 20;

    // Records, as mtk._scan_record_offsets: stop at a byte that is not MAGIC, an empty body (only the vectorised scan)
    // or a record that does not fit. The vectorised scan (_build_fast) needs every size class to carry the tags it reads
    // at the same offsets in every record; otherwise mtk.py walks the file record by record (_build), which assembles a
    // group slightly differently, and so does this.
    for (int pass = 0; pass < 2; pass++) {
        vectorised_layout = pass == 0;
        stamp.clear(); bins.clear(); nrx.clear(); mac.clear();
        for (int s = 0; s < 2; s++) { roff[s].clear(); ioff[s].clear(); }
        std::unordered_map<size_t, std::vector<uint32_t>> layouts;
        std::vector<uint32_t> lay;
        std::vector<Rec> group;
        std::vector<size_t> order;
        uint64_t gid = 0;
        bool open_run = false, failed = false;
        size_t nrec = 0;

        auto emit = [&]() {
            const size_t k = group.size();
            int plane_count = 0;
            for (auto& r : group) plane_count += r.rpi == PLANE;
            const Rec* slot_rec[2] = {nullptr, nullptr};
            const Rec* head = nullptr;
            order.resize(k);
            for (size_t i = 0; i < k; i++) order[i] = i;
            if (vectorised_layout) {
                // _build_fast: plane first, then tpi ascending (stable); a slot takes the record of its rank if that
                // is in the plane (or the group has none in it) and its real payload fits the head's width.
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    const bool pa = group[a].rpi == PLANE, pb = group[b].rpi == PLANE;
                    if (pa != pb) return pa;
                    return group[a].tpi < group[b].tpi;
                });
                head = &group[order[0]];
                for (size_t s = 0; s < 2 && s < k; s++)
                    if (group[order[s]].rpi == PLANE || plane_count == 0) slot_rec[s] = &group[order[s]];
            } else {
                // _build: the plane's records by tpi (stable), else the group's first record alone
                size_t np_ = 0;
                for (size_t i = 0; i < k; i++)
                    if (group[i].rpi == PLANE) order[np_++] = i;
                std::stable_sort(order.begin(), order.begin() + np_,
                                 [&](size_t a, size_t b) { return group[a].tpi < group[b].tpi; });
                if (np_ == 0) order[np_++] = 0;
                head = &group[order[0]];
                for (size_t s = 0; s < 2 && s < np_; s++) slot_rec[s] = &group[order[s]];
            }
            const int nb = bins_of(head->bw);
            int filled = 0;
            int64_t ro[2] = {-1, -1}, io[2] = {-1, -1};
            for (int s = 0; s < 2; s++) {
                const Rec* r = slot_rec[s];
                if (!r) continue;
                const bool ok = vectorised_layout
                                    ? r->re.len == uint32_t(nb) * 2
                                    : r->re.present && r->im.present && r->re.len == uint32_t(nb) * 2 &&
                                          r->im.len == uint32_t(nb) * 2;
                if (!ok) continue;
                ro[s] = int64_t(r->off + r->re.off);
                io[s] = int64_t(r->off + r->im.off);
                filled++;
            }
            stamp.push_back(int64_t(head->ts));
            bins.push_back(int16_t(nb));
            nrx.push_back(int8_t(filled));
            for (int s = 0; s < 2; s++) {
                roff[s].push_back(ro[s]);
                ioff[s].push_back(io[s]);
            }
            uint64_t m = 0;
            if (head->mac.present)
                for (int j = 0; j < 6; j++) m = (m << 8) | d[head->off + head->mac.off + j];
            mac.push_back(m);
        };

        size_t pos = 0, released = 0;
        Rec r;
        while (pos + PREFIX <= size) {
            // let go of what the scan has read, every RELEASE_BYTES: a long capture's pages stay in the page cache
            // without counting against this process (the window decode maps back only its own frames)
            if (pos - released >= RELEASE_BYTES) {
                const size_t upto = pos & ~(page - 1);
                ::madvise(const_cast<uint8_t*>(d) + released, upto - released, MADV_DONTNEED);
                released = upto;
            }
            if (d[pos] != MAGIC) break;
            const size_t stride = PREFIX + (size_t(d[pos + 1]) | (size_t(d[pos + 2]) << 8));
            if ((vectorised_layout && stride <= PREFIX) || pos + stride > size) break;
            parse(d, pos, stride, r, lay);
            nrec++;
            if (vectorised_layout) {
                auto it = layouts.find(stride);
                if (it == layouts.end()) {
                    if (!r.required) failed = true;
                    layouts.emplace(stride, lay);
                } else if (it->second != lay) {
                    failed = true;
                }
                if (failed) break;
            }
            pos += stride;
            const uint64_t g = r.seq >> 16, low = r.seq & 0xFFFF;
            if (open_run && g != gid) group.clear();
            gid = g;
            open_run = true;
            group.push_back(r);
            if (low & 0x8000) {
                emit();
                group.clear();
                open_run = false;
            }
        }
        if (vectorised_layout && (failed || nrec == 0 || stamp.empty())) continue;   // mtk.py falls back to _build
        break;
    }
    if (data) ::madvise(const_cast<uint8_t*>(data), size, MADV_DONTNEED);
    const size_t n = stamp.size();
    times.resize(n);
    for (size_t i = 0; i < n; i++) times[i] = double(stamp[i] - stamp[0]) / 1e3;
    for (size_t i = 0; i < n; i++) width = std::max(width, int(bins[i]));
}

Capture::~Capture() {
    if (data) ::munmap(const_cast<uint8_t*>(data), size);
    if (fd_ >= 0) ::close(fd_);
}

std::vector<uint8_t> Capture::uniform_mask() const {
    const size_t n = count();
    std::vector<uint8_t> mask(n, 1);
    if (n == 0) return mask;
    // dominant_peer: the commonest MAC, the first seen among ties
    std::unordered_map<uint64_t, std::pair<size_t, size_t>> cnt;   // mac -> (count, first index)
    for (size_t i = 0; i < n; i++) {
        auto [it, fresh] = cnt.try_emplace(mac[i], 0, i);
        it->second.first++;
    }
    uint64_t dom = mac[0];
    size_t best = 0, first = 0;
    for (auto& [m, cf] : cnt)
        if (cf.first > best || (cf.first == best && cf.second < first)) {
            dom = m;
            best = cf.first;
            first = cf.second;
        }
    std::vector<uint8_t> base(n);
    bool any_strict = false;
    for (size_t i = 0; i < n; i++) {
        base[i] = mac[i] == dom;
        any_strict |= base[i] && nrx[i] == 2;   // STRICT_MIMO (2, 1); num_tx is always 1
    }
    int mode_rx = 2;
    if (!any_strict) {
        // the commonest (rx, tx) among the sender's frames, the smallest rx among ties (np.unique order)
        size_t c[3] = {0, 0, 0};
        for (size_t i = 0; i < n; i++)
            if (base[i]) c[nrx[i]]++;
        mode_rx = 0;
        for (int k = 1; k < 3; k++)
            if (c[k] > c[mode_rx]) mode_rx = k;
    }
    for (size_t i = 0; i < n; i++) mask[i] = base[i] && nrx[i] == mode_rx && bins[i] == width;
    return mask;
}

namespace {

inline uint16_t u16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
inline double s14(uint16_t raw) { return double(int16_t(uint16_t(raw << 2)) >> 2); }   // 14-bit two's complement

// One plane's W values into doubles in fftshift order (bin j from raw value (j + W - W/2) mod W).
inline void decode_plane(const uint8_t* p, int W, double* out) {
    const int h = W / 2, s = W - h;
    for (int j = 0; j < h; j++) out[j] = s14(u16(p + 2 * (j + s)));
    for (int j = h; j < W; j++) out[j] = s14(u16(p + 2 * (j - h)));
}

}  // namespace

WindowGrid load_window(const Capture& cap, const std::vector<uint8_t>& uniform, double t0, double t1, Pool* pool) {
    PROF("window");
    std::vector<size_t> ids;
    {
        // the window's frames: times are ascending, so a binary search finds the span
        const size_t lo = size_t(std::lower_bound(cap.times.begin(), cap.times.end(), t0) - cap.times.begin());
        for (size_t i = lo; i < cap.count() && cap.times[i] < t1; i++)
            if (uniform[i]) ids.push_back(i);
    }
    if (ids.size() < 2) throw std::runtime_error("fewer than 2 frames in the window once the set was made uniform");
    const int W = cap.width;
    const size_t F = ids.size();
    const uint8_t* d = cap.data;

    // Structural nulls per slot: bins zero in every frame that has the slot (OR of the 14-bit values, raw order).
    std::vector<uint8_t> present(F * 2);
    std::vector<uint16_t> acc(2 * W, 0);
    size_t n_present[2] = {0, 0};
    for (size_t f = 0; f < F; f++)
        for (int s = 0; s < 2; s++) {
            const int64_t ro = cap.roff[s][ids[f]], io = cap.ioff[s][ids[f]];
            const bool pr = ro >= 0 && io >= 0;
            present[f * 2 + s] = pr;
            if (!pr) continue;
            n_present[s]++;
            uint16_t* a = &acc[size_t(s) * W];
            const uint8_t *pr_ = d + ro, *pi_ = d + io;
            for (int j = 0; j < W; j++) a[j] |= uint16_t((u16(pr_ + 2 * j) | u16(pi_ + 2 * j)) & 0x3FFF);
        }
    std::vector<uint8_t> nonzero(2 * W);
    for (int s = 0; s < 2; s++)
        for (int j = 0; j < W; j++) nonzero[size_t(s) * W + j] = acc[size_t(s) * W + (j + W - W / 2) % W] != 0;
    // Runs of structural bins: up to MAX_NULL_RUN inside the band interpolated, longer runs and edges NaN.
    std::vector<uint8_t> nanbin(2 * W, 0);
    std::vector<std::pair<int, int>> runs[2];   // interpolated (start, stop)
    for (int s = 0; s < 2; s++) {
        if (!n_present[s]) continue;
        const uint8_t* nz = &nonzero[size_t(s) * W];
        for (int j = 0; j < W;) {
            if (nz[j]) {
                j++;
                continue;
            }
            int stop = j;
            while (stop < W && !nz[stop]) stop++;
            const int left = j - 1, right = stop;
            if (stop - j > MAX_NULL_RUN || left < 0 || right >= W) {
                for (int k = j; k < stop; k++) nanbin[size_t(s) * W + k] = 1;
            } else {
                runs[s].emplace_back(j, stop);
            }
            j = stop;
        }
    }
    // Live bins: both chains finite in more than LIVE_FRACTION of frames.
    size_t both = 0;
    for (size_t f = 0; f < F; f++) both += present[f * 2] && present[f * 2 + 1];
    WindowGrid G;
    G.width = W;
    G.live.assign(W, 0);
    std::vector<int> live_idx;
    for (int j = 0; j < W; j++) {
        const double c = (nanbin[j] || nanbin[W + j]) ? 0.0 : double(both);
        G.live[j] = c / double(F) > LIVE_FRACTION;
        if (G.live[j]) live_idx.push_back(j);
    }
    if (live_idx.empty()) throw std::runtime_error("no live subcarriers in the window");
    for (size_t i = 0; i < live_idx.size(); i += STRIDE) G.p8.push_back(live_idx[i]);
    const size_t m8 = G.p8.size();

    // Kept frames (both chains finite on every live bin, chain 0 non-zero there), gated in batches of Gate::B.
    Gate gate(W, G.p8);
    constexpr int B = Gate::B;
    constexpr size_t S = 2 * B;
    double* gz = gate.buf();
    std::vector<double> buf(4 * W);
    double *r0 = buf.data(), *i0 = r0 + W, *r1 = i0 + W, *i1 = r1 + W;
    std::vector<double> h0r, h0i, h1r, h1i, gr, gi;
    for (auto* v : {&h0r, &h0i, &h1r, &h1i, &gr, &gi}) v->resize(F * m8);
    std::vector<size_t> kept;
    kept.reserve(F);
    int lane = 0;
    double gate_s = 0;
    auto flush = [&]() {
        if (!lane) return;
        const size_t k0 = kept.size() - size_t(lane);
        const auto a = std::chrono::steady_clock::now();
        {
            PROF("window.gate");
            gate.run(lane, &h1r[k0 * m8], &h1i[k0 * m8], &gr[k0 * m8], &gi[k0 * m8]);
        }
        gate_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        lane = 0;
    };
    auto fill_runs = [&](int s, double* re, double* im) {
        for (auto [start, stop] : runs[s]) {
            const int left = start - 1, right = stop;
            const double span = double(stop - start + 1);
            for (int k = start; k < stop; k++) {
                const double mu = double(k - left) / span;
                re[k] = re[left] * (1 - mu) + re[right] * mu;
                im[k] = im[left] * (1 - mu) + im[right] * mu;
            }
        }
    };
    // With a pool, the kept frames' chain 1 is collected first and gated in parallel, in batches of B frames.
    const bool parallel = pool && pool->size() > 1;
    std::vector<double> c1;
    if (parallel) c1.resize(F * 2 * size_t(W));
    for (size_t f = 0; f < F; f++) {
        if (!(present[f * 2] && present[f * 2 + 1])) continue;
        const size_t id = ids[f];
        decode_plane(d + cap.roff[0][id], W, r0);
        decode_plane(d + cap.ioff[0][id], W, i0);
        fill_runs(0, r0, i0);
        bool ok = true;
        for (int j : live_idx)
            if (r0[j] == 0.0 && i0[j] == 0.0) {
                ok = false;
                break;
            }
        if (!ok) continue;
        decode_plane(d + cap.roff[1][id], W, r1);
        decode_plane(d + cap.ioff[1][id], W, i1);
        fill_runs(1, r1, i1);
        const size_t k = kept.size();
        for (size_t q = 0; q < m8; q++) {
            h0r[k * m8 + q] = r0[G.p8[q]];
            h0i[k * m8 + q] = i0[G.p8[q]];
            h1r[k * m8 + q] = r1[G.p8[q]];
            h1i[k * m8 + q] = i1[G.p8[q]];
        }
        if (parallel) {
            double* row = c1.data() + k * 2 * size_t(W);
            for (int j = 0; j < W; j++) {
                row[j] = G.live[j] ? r1[j] : 0.0;
                row[W + j] = G.live[j] ? i1[j] : 0.0;
            }
            kept.push_back(f);
            continue;
        }
        for (int j = 0; j < W; j++) {   // chain 1, non-live bins 0, into the gate's lane
            gz[size_t(j) * S + lane] = G.live[j] ? r1[j] : 0.0;
            gz[size_t(j) * S + B + lane] = G.live[j] ? i1[j] : 0.0;
        }
        kept.push_back(f);
        if (++lane == B) flush();
    }
    flush();
    if (parallel) {
        const auto a = std::chrono::steady_clock::now();
        const size_t K = kept.size(), nb = (K + B - 1) / B, nt = size_t(pool->size()) * 2;
        std::vector<std::function<void()>> tasks;
        for (size_t t = 0; t < nt; t++)
            tasks.push_back([&, t] {
                Gate g(W, G.p8);
                double* z = g.buf();
                for (size_t b = t * nb / nt; b < (t + 1) * nb / nt; b++) {
                    const size_t k0 = b * B, nl = std::min(size_t(B), K - k0);
                    for (size_t l = 0; l < nl; l++) {
                        const double* row = c1.data() + (k0 + l) * 2 * size_t(W);
                        for (int j = 0; j < W; j++) {
                            z[size_t(j) * S + l] = row[j];
                            z[size_t(j) * S + B + l] = row[W + j];
                        }
                    }
                    g.run(int(nl), &h1r[k0 * m8], &h1i[k0 * m8], &gr[k0 * m8], &gi[k0 * m8]);
                }
            });
        pool->run(tasks);
        gate_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    }
    const size_t K = kept.size();
    G.frames = K;
    G.gate_s = gate_s;
    G.h0 = CMat(K, m8);
    G.h1 = CMat(K, m8);
    G.gated = CMat(K, m8);
    for (size_t k = 0; k < K; k++)
        for (size_t q = 0; q < m8; q++) {
            G.h0.cr(q)[k] = h0r[k * m8 + q];
            G.h0.ci(q)[k] = h0i[k * m8 + q];
            G.h1.cr(q)[k] = h1r[k * m8 + q];
            G.h1.ci(q)[k] = h1i[k * m8 + q];
            G.gated.cr(q)[k] = gr[k * m8 + q];
            G.gated.ci(q)[k] = gi[k * m8 + q];
        }
    G.tt.resize(K);
    for (size_t k = 0; k < K; k++) G.tt[k] = cap.times[ids[kept[k]]];
    return G;
}

}  // namespace csi
