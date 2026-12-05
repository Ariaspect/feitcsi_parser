// The direct-path gate (tfm_phys_fast.gated8 / af8_env1.direct_path_gated), applied while a window is decoded: per
// frame, chain 1 on every bin (non-live bins 0) goes to the delay domain (IFFT zero-padded GATE_PAD x); the taps within
// GATE_TAPS of the strongest are zeroed, and the read bins are chain 1 minus those taps' DFT (the FFT of the IFFT is
// the input), so the gated response never goes back through a full FFT.
#pragma once

#include <cstddef>
#include <vector>

#include "fft.hpp"

namespace csi {

class Gate {
public:
    static constexpr int B = 8;   // frames per batch
    Gate(int width, const std::vector<int>& p8);
    size_t length() const { return L_; }
    // The batch buffer: element b of frame l at buf()[b * 2B + l] (real) and [b * 2B + B + l] (imaginary); fill the
    // first `width` elements of each lane, then call run.
    double* buf() { return z_.data(); }
    // Gates the first nl lanes; h1 = chain 1 at the read bins, (nl x m8) row-major; out the same layout.
    void run(int nl, const double* h1r, const double* h1i, double* outr, double* outi);

private:
    size_t W_, L_, m8_;
    std::vector<int> p8_;
    std::vector<long> off_;
    std::vector<double> Eor_, Eoi_;   // e^{-2 pi i ((off p8) mod L) / L}, (taps x m8)
    std::vector<double> z_;
    const FFT* fft_;
    const PhaseLUT* lut_;
};

}  // namespace csi
