// The final model's 13 per-second channels of a 61-s window (backend/tfm_phys_fast.series_grid).
#pragma once

#include <array>
#include <cstddef>

#include "capture.hpp"

namespace csi {

inline constexpr int N_SEC = 61;   // tfm_series.N: one value per second of the window
inline constexpr int N_CH = 13;

// The model's channel order (backend/tfm_phys.json models.seq13pw.channels).
enum Ch { S025, S2, LGROW, G15_RES, ST, U_G15V, PK_W, BS_W, RPM, BS_F, PLF_RES, PLF_G, SWING_AB };
inline constexpr const char* CHANNEL_NAMES[N_CH] = {"s025", "s2",   "lgrow", "g15_res", "sT",      "u_g15v", "pk_w",
                                                    "bs_w", "rpm",  "bs_f",  "plf_res", "plf_g",   "swing_ab"};

// Seconds per stage, named as tfm_phys_fast's timings; `window` is the decode of the window's frames (load_window)
// without the direct-path gate it runs, which is `gate` (tfm_phys_fast counts it in its reflection stage).
// With a pool the stages are CPU seconds summed over threads; series_wall is the series' wall time.
struct Timings {
    double window = 0, gate = 0, decode = 0, steps = 0, plf = 0, swing = 0, farsense = 0, reflection = 0, bs = 0;
    double series_wall = 0;
};

struct Series {
    std::array<std::array<double, N_SEC>, N_CH> X{};   // the raw (C, 61) input
    int T = 0;               // swing period, samples
    double fs = 0, T_s = 0, swing_a = 0, swing_ab = 0, w = 0, rate_hz = 0;
    size_t frames = 0, samples = 0;
};

class Pool;

// series_grid on a decoded window; throws std::runtime_error where the Python returns None or raises. With a pool of
// more than one thread the independent stages run side by side (the same values: no stage depends on the order).
Series series(const WindowGrid& G, Timings* tm = nullptr, Pool* pool = nullptr);

}  // namespace csi
