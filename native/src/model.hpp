// The final model's calibration and Transformer forward (backend/tfm_phys.calibrate / predict, tfm_model.forward).
#pragma once

#include <string>
#include <vector>

#include "series.hpp"

namespace csi {

inline constexpr int D_MODEL = 16, N_REF = 5, N_IN = 2 * N_CH;

// One fold's net, its training-row standardisation and pool, its five reference minutes (logged, (5, C, 61)).
struct FoldParams {
    const char* name;
    const char* ref_keys[N_REF];
    const double *inp_w, *inp_b, *pos, *cls, *in_w, *in_b, *out_w, *out_b, *l1_w, *l1_b, *l2_w, *l2_b, *n1_g, *n1_b,
        *n2_g, *n2_b, *h_w, *h_b;
    const double *mu, *sd, *pool, *ref;
};

struct Verdict {
    double p = 0;
    int label = 0;
    std::array<std::array<double, N_SEC>, N_CH> Z{};   // the calibrated input
};

// A room's calibration: per channel the median and MAD x 1.4826 (SD, then 1, where that is 0) over every second of its
// reference minutes, the log channels logged.
struct RefStats {
    double med[N_CH], mad[N_CH];
};

const FoldParams* find_fold(const std::string& name);
const char* const* fold_names(int* count);
bool rate_ok(double rate_hz);

// stream_phys.Reference: the stats of a room's own install empty minutes (each a raw (13, 61) series).
RefStats reference_from(const std::vector<Series>& minutes);

// tfm_phys.judge: calibrate the raw input with the fold's reference minutes (without `stem` when it is one of them) --
// or with `ref`, a room's own (stream_phys.calibrate) -- then one forward of the fold's net.
Verdict judge(const Series& s, const FoldParams& fold, const std::string& stem, const RefStats* ref = nullptr);

}  // namespace csi
