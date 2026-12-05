# csi_judge builds. `make` = the portable release build; see README.md for the others.
#   make            build/csi_judge            -O3, x86-64 baseline (any x86-64 machine)
#   make v3         build/csi_judge-v3         -O3 -march=x86-64-v3 (AVX2 + FMA: x86-64 from 2013 on)
#   make native     build/csi_judge-native     -O3 -march=native (this CPU only)
#   make aarch64    build/csi_judge-aarch64    static aarch64 (the LG board), cross-compiled with zig cc
#   make asan       build/csi_judge-asan       AddressSanitizer + UndefinedBehaviorSanitizer, -O1
#   make tsan       build/csi_judge-tsan       ThreadSanitizer (the --threads path)
#   make profile    build/csi_judge-profile    -march=native with the scope timers of src/prof.hpp (one thread)
#   make test       build/unit_tests           the numeric unit tests, run (tests/unit.cpp)
#   make clean
# Floating point: -ffp-contract=off everywhere (no fused multiply-add), so every build computes the same values;
# no -ffast-math.

CXX      ?= g++
PYTHON   ?= ../.venv/bin/python
BUILD    := build
SRC      := src/capture.cpp src/gate.cpp src/series.cpp src/model.cpp src/fft.cpp src/eigen.cpp src/pool.cpp src/main.cpp
HDR      := $(wildcard src/*.hpp)
GEN      := $(BUILD)/model_data.inc
STD      := -std=c++20
WARN     := -Wall -Wextra -Wno-sign-compare
FP       := -ffp-contract=off -fno-math-errno
COMMON   := $(STD) $(WARN) $(FP) -I$(BUILD) -Isrc
RELEASE  := -O3 -DNDEBUG
ZIG      ?= uv run --no-project --with ziglang==0.13.0 python -m ziglang

.PHONY: all v3 native aarch64 asan tsan profile test clean
all: $(BUILD)/csi_judge
v3: $(BUILD)/csi_judge-v3
native: $(BUILD)/csi_judge-native
aarch64: $(BUILD)/csi_judge-aarch64
asan: $(BUILD)/csi_judge-asan
tsan: $(BUILD)/csi_judge-tsan
profile: $(BUILD)/csi_judge-profile
test: $(BUILD)/unit_tests
	$(BUILD)/unit_tests

$(GEN): tools/export_model.py ../backend/tfm_deck.npz ../backend/tfm_deck.json ../backend/tfm_phys.json
	$(PYTHON) tools/export_model.py $@

$(BUILD)/csi_judge: $(SRC) $(HDR) $(GEN)
	$(CXX) $(COMMON) $(RELEASE) -march=x86-64 -mtune=generic $(SRC) -o $@ -pthread

$(BUILD)/csi_judge-v3: $(SRC) $(HDR) $(GEN)
	$(CXX) $(COMMON) $(RELEASE) -march=x86-64-v3 $(SRC) -o $@ -pthread

$(BUILD)/csi_judge-native: $(SRC) $(HDR) $(GEN)
	$(CXX) $(COMMON) $(RELEASE) -march=native -mtune=native -mprefer-vector-width=512 $(SRC) -o $@ -pthread

$(BUILD)/csi_judge-aarch64: $(SRC) $(HDR) $(GEN)
	$(ZIG) c++ -target aarch64-linux-musl -mcpu=cortex_a78 -static -s $(COMMON) $(RELEASE) $(SRC) -o $@

$(BUILD)/csi_judge-asan: $(SRC) $(HDR) $(GEN)
	$(CXX) $(COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(SRC) -o $@ -pthread

$(BUILD)/csi_judge-tsan: $(SRC) $(HDR) $(GEN)
	$(CXX) $(COMMON) -O1 -g -fsanitize=thread $(SRC) -o $@ -pthread

$(BUILD)/csi_judge-profile: $(SRC) $(HDR) $(GEN)
	$(CXX) $(COMMON) $(RELEASE) -march=native -mprefer-vector-width=512 -DCSI_PROFILE $(SRC) -o $@ -pthread

$(BUILD)/unit_tests: tests/unit.cpp src/fft.cpp src/eigen.cpp $(HDR)
	$(CXX) $(COMMON) -O2 -g -fsanitize=address,undefined tests/unit.cpp src/fft.cpp src/eigen.cpp -o $@

clean:
	rm -rf $(BUILD)
