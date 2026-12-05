// A MediaTek CSI capture (backend/mtk.py): the record index, the uniform frame set and one window's decoded chains.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "numeric.hpp"

namespace csi {

// MTKIndex(path) with rpi plane 0: one entry per complete record group (a frame).
class Capture {
public:
    explicit Capture(const std::string& path);
    ~Capture();
    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;

    size_t count() const { return stamp.size(); }
    // framediff._uniform_selection(index, None, None)["mask"]: the dominant sender, 2x1 when present (else the
    // commonest mode), full width.
    std::vector<uint8_t> uniform_mask() const;

    const uint8_t* data = nullptr;
    size_t size = 0;
    std::vector<int64_t> stamp;       // ms (tag 2)
    std::vector<double> times;        // s from the first frame
    std::vector<int16_t> bins;        // FFT size from the bandwidth code (0 unknown)
    std::vector<int8_t> nrx;          // filled slots (tpi)
    std::vector<int64_t> roff[2], ioff[2];   // byte offsets of the real / imaginary payload per slot, -1 absent
    std::vector<uint64_t> mac;        // source MAC, 6 bytes
    int width = 0;                    // widest frame's bins
    bool vectorised_layout = true;    // the scan mtk.py's _build_fast takes (else its _build walk)

private:
    int fd_ = -1;
};

// What tfm_phys_fast.load_grid hands the series for [t0, t1) s, with the direct-path gate (gated8) already applied as
// each frame is decoded: both chains and the gated chain 1 on the 31 read bins, the kept frames' times, the live mask.
struct WindowGrid {
    size_t frames = 0;           // kept frames
    int width = 0;
    std::vector<uint8_t> live;   // width
    std::vector<int> p8;         // every 8th live bin
    CMat h0, h1, gated;          // frames x p8.size()
    std::vector<double> tt;      // frames' times (s from the capture's first frame)
    double gate_s = 0;           // seconds spent in the gate
};

class Pool;

// Throws std::runtime_error with fewer than 2 uniform frames in the window. With a pool of more than one thread the
// gate runs on its threads (gate_s is then its wall time).
WindowGrid load_window(const Capture& cap, const std::vector<uint8_t>& uniform, double t0, double t1,
                       Pool* pool = nullptr);

}  // namespace csi
