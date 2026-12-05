# csi_judge: 최종 모델 판정의 C++ 구현

MediaTek CSI 캡처(`.bin`)에서 61초 창마다 최종 모델(seq13pw, 13채널, Transformer 1개)의 P와 판정을 냅니다.
Python 백엔드의 `tfm_phys_fast.series` + `tfm_phys.judge`(Physics 탭, `scripts/verify_deck_model.py`, 보드의
`stream_run`이 쓰는 경로)를 기준(oracle)으로 삼아 같은 값을 내도록 옮겼고, 계산 구조는 속도에 맞게 다시 짰습니다.
외부 라이브러리는 쓰지 않습니다(C++20 표준 라이브러리만). 가중치는 빌드 때 바이너리에 들어가므로 실행에 필요한
파일은 캡처뿐입니다.

## 범위(최소 기능)

들어 있는 것:

- 캡처 색인: `mtk.MTKIndex`(plane 0). 벡터화 스캔(`_build_fast`)과 레코드별 대체 경로(`_build`)의 그룹 조립 규칙을
  둘 다 따릅니다.
- 균일 프레임 선택(`framediff._uniform_selection`: 주 송신 MAC, 2x1 우선, 전폭), 창 [t0, t0 + 61) s 디코드,
  구조적 null 보간, live 부반송파, 직접경로 게이트(`gated8`).
- 13채널(`series_grid`): s025, s2, lgrow, g15_res, sT, u_g15v, pk_w, bs_w, rpm, bs_f, plf_res, plf_g, swing_ab.
- 보정과 판정: fold의 기준 5분(기준 분 자기 자신은 빼고 판정하는 규칙 포함) 또는 `--ref`로 준 설치 빈 방 분
  (`stream_phys.Reference`), fold 표준화, Transformer forward, P > 0.5, 30 Hz 미만 창 표시(`rate_ok`).
- 창 선택: 기본은 `tfm_phys.windows_for`(90초 미만이면 [0, 61), 아니면 60초마다), 또는 `--t0`로 지정.

없는 것(필요하면 다음 단계):

- 보드 상주 스트리밍(`stream_run`의 FrameRing, 5초마다 마지막 61초 판정, 캡처 프로세스 관리). 지금은 파일을
  창 단위로 판정합니다.
- 웹 API, 30초 모델, E2E 모델, 방 자동 판별(`tfm_model.room_for`의 CSV 표): fold는 `--fold`로 줍니다(기본 scnC,
  배포 fold).
- Python이 드문 조건에서 참조 구현으로 넘어가는 경로 세 가지(리샘플한 비율에 NaN, FarSense 창이 너무 짧거나
  샘플링이 1 Hz 미만, 창이 6초보다 짧음): 이 경우 그 창은 판정하지 않고 `error`로 보고합니다. 61초 창, 30 Hz
  이상에서는 일어나지 않습니다(아래 2,652개 창에서 0회).

## 빌드

`native/`에서:

| 명령 | 결과 | 용도 |
|---|---|---|
| `make` | `build/csi_judge` | x86-64 기준(SSE2) 최적화 빌드. 어느 x86-64에서나 실행 |
| `make v3` | `build/csi_judge-v3` | x86-64-v3(AVX2 + FMA, 2013년 이후 x86). 기준 빌드보다 1.4배 빠름 |
| `make native` | `build/csi_judge-native` | `-march=native`(이 CPU 전용, AVX-512/FMA 사용) |
| `make aarch64` | `build/csi_judge-aarch64` | LG 보드용 정적 aarch64(zig cc, Cortex-A78). 처음 한 번 uv가 ziglang 0.13을 받음 |
| `make asan` / `make tsan` | `build/csi_judge-asan`, `-tsan` | 주소·정의되지 않은 동작 / 스레드 경쟁 검사 |
| `make profile` | `build/csi_judge-profile` | 구간 타이머(`src/prof.hpp`) 켠 빌드, 한 스레드로 실행 |
| `make test` | `build/unit_tests` | 수치 부품 단위 시험(ASan/UBSan 켜고 실행) |

필요한 것: g++ 13 이상(C++20; gcc 15.2로 확인), 가중치 변환용 저장소 `.venv`의 Python(numpy). 빌드 첫 단계에서
`tools/export_model.py`가 `backend/tfm_deck.npz`, `tfm_deck.json`, `tfm_phys.json`을 `build/model_data.inc`로
옮깁니다(모든 값을 16진 부동소수점 리터럴로, 비트 그대로).

부동소수점 설정: 모든 빌드가 `-ffp-contract=off`(컴파일러가 곱셈·덧셈을 FMA로 합치지 않음), `-ffast-math`
없음. FMA는 FarSense 에너지 한 곳에서만 명시적으로 씁니다(아래 정확도 참고).

## 사용법

```bash
native/build/csi_judge --fold env3 captures/20261022_040441.bin           # 1분 캡처: 창 [0, 61)
native/build/csi_judge --fold scnC --t0 0,5,10 captures/20261023_132301.bin  # 긴 캡처의 원하는 창
native/build/csi_judge --fold scnC --ref inst1.bin,inst2.bin,inst3.bin capture.bin   # 방의 설치 빈 방 분으로 보정
native/build/csi_judge --threads 6 --t0-file starts.txt long.bin           # 창 여러 개를 6스레드로
native/build/csi_judge --threads 4 --t0 3000 long.bin                      # 창 하나를 4스레드로(지연시간)
```

창마다 JSON 한 줄: `stem`, `fold`, `t0`, `frames`(남은 프레임), `rate_hz`, `rate_ok`(30 Hz 이상),
`T_s`(스윙 주기), `swing_a`, `swing_ab`, `w`, `p`, `label`. `--raw`는 원시·보정 입력(13 x 61)을, `--timing`은
단계별 초와 `wall_s`를 더합니다. 판정할 수 없는 창은 `error`에 이유가 들어갑니다(Python이 예외를 내는 경우와
같은 조건). `--index`는 판정 대신 프레임 색인을 출력합니다(시험용).

`--threads N`: 창이 여러 개면 창 단위로 나눠 처리량을 늘리고, 창이 하나면 그 창의 서로 독립인 단계(스윙 주기,
FarSense, 호흡선, 반사 채널 ...)와 게이트를 N개 스레드에 나눠 지연시간을 줄입니다. 결과는 직렬과 비트 단위로
같습니다(시험으로 확인).

## 시험

```bash
make -C native test                                                     # 단위 시험
.venv/bin/python -m pytest -q native/tests                              # Python 백엔드와 비교(색인, 판정, 오류)
OPENBLAS_NUM_THREADS=1 .venv/bin/python native/tests/diff_test.py \
    native/tests/data/jobs_all.csv ORACLE.npz native/build/csi_judge --threads 8   # 전체 비교(아래 표)
```

- `tests/unit.cpp`: FFT(1~4096점, 0 채움 입력 포함)를 long double DFT와, 고유값 분해를 정의식(AV = VΛ,
  직교성; 무작위·계수 부족·중복 고유값·0 행렬)과, 중앙값 네트워크를 `nth_element`와(1~70개, 동률 포함), numpy
  규칙(반올림, 보간, 백분위, 복소 나눗셈, pairwise 합)을 비교합니다.
- `tests/test_native.py`: 프레임 색인을 Python `MTKIndex`와 필드 단위로(실제 캡처, 끝이 잘린 파일, 중간 레코드
  손상, 닫히지 않은 그룹, 레이아웃이 바뀐 크기 클래스(대체 경로), plane 0이 없는 그룹, 빈 파일), 판정과 원시
  채널, 캡처 밖 창의 오류, `--ref` 보정을 `stream_phys`와 비교합니다.
- `tests/diff_test.py` + `tools/py_oracle.py`: Python이 같은 창에서 낸 원시·보정 입력, 스윙 주기, CSI rate, P와
  비교합니다. `tests/data/jobs_all.csv`는 덱 검증 창(`verify_deck_rows`) 중 이 노트북에 캡처가 있는
  2,652개(환경 775 + Day 1 1,877)입니다.

## 정확도

최종 빌드, 2,652개 창, Python 기준과 비교:

| 항목 | 결과(이식용 `make`, `make native` 같음) | 허용 오차 |
|---|---|---|
| 판정할 수 없던 창 | 0 / 2,652 | 0 |
| P 최대 차이 | 7.8e-16 | 1e-6 |
| 판정(P > 0.5) 뒤집힘 | 0 | 0 |
| 스윙 주기 T 다른 창 | 0 | 0 |
| CSI rate 최대 차이 | 0 | 정확 |
| NaN 위치 다른 칸 | 0 | 0 |
| 채널 상대 오차 최대(창·채널 최대 절댓값 대비) | 3.9e-11 (swing_ab), 그 밖 3.1e-11 이하 | 1e-6 |
| 보정 입력 최대 차이 | 7.7e-10 (표준화 단위) | |

결과 원문은 `bench/diff_all_{portable,native}_2026-12-05.txt`. Python 기준(`tools/py_oracle.py`)의 P는 덱 검증
결과(`verify_deck_rows.csv.gz`의 p)와 4.4e-16 이내로 같습니다.

비트 단위로 같지 않은 이유: numpy의 SIMD 절댓값·복소 곱셈(이 노트북에서 FMA 사용), BLAS(OpenBLAS)의 합산 순서,
pocketfft와 이 구현의 FFT, LAPACK `eigh`와 이 구현의 고유값 분해, numpy와 glibc의 cos/sin. 모두 반올림 수준입니다.
결과가 순서에 따라 달라지는 곳은 numpy와 똑같이 맞췄습니다: 1차원 합의 pairwise 합산, 축 0 합의 순차 합산,
복소 나눗셈(Smith 방식), 복소 평균(합 x 1/n), 중앙값·nan중앙값·백분위·`np.interp` 규칙, Python 반올림(짝수 쪽),
FarSense 에너지의 float32 행렬곱(OpenBLAS의 FMA 사슬).

FarSense 에너지: numpy의 float32 행렬곱은 FMA 사슬입니다. FMA 명령이 있는 대상(aarch64, `make native`)은 그 명령을
그대로 쓰고, 기준 x86-64(SSE2)는 double 연산으로 같은 값을 냅니다(float 곱은 double에서 정확하므로). 두 방식은 double
반올림이 float 중간값에 정확히 걸리는 경우(약 2^-28 확률)에만 1 ulp 다를 수 있습니다. 위 표에서 두 빌드의 결과는
같았습니다.

허용 오차: 채널 값은 창·채널의 최대 절댓값 대비 1e-6, P는 1e-6, 스윙 주기와 NaN 위치는 완전 일치, 판정 뒤집힘 0.

## 성능

측정 환경: 노트북 i7-11600H(Tiger Lake, 6코어 12스레드, AVX-512), gcc 15.2, Python 3.12 + numpy 2.5.2(AVX-512
SIMD, OpenBLAS 1스레드). 한 코어(11번)에 고정, 5회 중앙값(Python 2회). 창 40개: 1분 환경 캡처 10개의 [0, 61) +
Day 1(2.6시간) 창 30개(0, 300, ..., 8700 s). 지연시간은 색인과 프로세스 시작을 뺀 창 하나의 디코드부터 판정까지.
재현: `bench/build_variants.sh` 후 `bench/bench.py`. 원 결과: `bench/results_2026-12-05.json`(Python, v0, 컴파일러
변형), `bench/results_2026-12-06.json`(12-06 변경 전후, 같은 실행).

최종 열은 12-06 변경(스윙 주기 개수 세기 판정, 중복 계산 제거) 뒤의 값입니다. 같은 실행에서 변경 전은 창당
지연시간 중앙값 `make` 93.0 ms, `make v3` 64.6, `make native` 62.9였습니다(12-05 측정값 93 / 66 / 63).

| | Python | C++ 첫 구현(v0) | 최종 `make` (x86-64 기준) | 최종 `make v3` (AVX2+FMA) | 최종 `make native` |
|---|---|---|---|---|---|
| 창당 지연시간 중앙값 | 273 ms | 139 ms | 83 ms | 57 ms | 59 ms |
| 1분 캡처의 창 | 219 ms | 125 ms | 72 ms | 50 ms | 51 ms |
| Day 1 창 | 281 ms | 140 ms | 83 ms | 58 ms | 60 ms |
| Python 대비 | 1 | 2.0배 | 3.3배 | 4.7배 | 4.6배 |
| 1분 캡처 10개를 CLI로(시작, 색인, 판정) | 3.28 s | 1.31 s | 0.81 s | 0.62 s | 0.67 s |
| Day 1 창 30개를 CLI로 | 13.4 s | 4.18 s | 2.50 s | 1.88 s | 1.94 s |
| 최대 RSS, 1분 캡처 | 147 MB | 38 MB | 28 MB | 28 MB | 28 MB |
| 최대 RSS, Day 1(1.7 GB 캡처) | 2,066 MB | 1,697 MB | 89 MB | 89 MB | 89 MB |
| 색인, 1분 캡처 / Day 1 | 16 ms / 4.56 s | 2 ms / 0.25 s | 2 ms / 0.26 s | | 2 ms / 0.25 s |

v0는 Python 경로를 단계 그대로 옮긴 첫 정상 동작 버전(정확도는 최종과 같음)이고, 비교를 위해 그대로 보존해 같은
조건에서 다시 쟀습니다(`--repeat` 옵션만 같음). v3와 native의 차이(1~2 ms)는 실행 간 잡음 수준입니다.

단계별(창 40개 중앙값, ms):

| 단계 | v0 `make` | 최종 `make` | 최종 `make native` |
|---|---|---|---|
| 창 디코드 | 13.9 | 4.7 | 4.1 |
| 직접경로 게이트 | (반사에 포함) | 11.0 | 7.8 |
| 비율·리샘플 | 1.1 | 1.1 | 1.0 |
| 스텝 + 스윙 주기 | 20.3 | 7.0 | 6.2 |
| plf | 3.5 | 2.8 | 2.4 |
| 스윙 비율 | 2.0 | 1.9 | 2.0 |
| FarSense(pk_w, rpm) | 47.7 | 37.5 | 19.8 |
| 반사(g15_res, u_g15v) | 23.9 | 3.9 | 3.2 |
| 호흡선(bs_w, bs_f) | 25.3 | 13.7 | 11.4 |

스윙이 보인 창(w > 0, Day 1에 많음)은 FarSense와 호흡선을 스윙을 뺀 신호로 한 번 더 계산하므로 그 두 단계가 두 배입니다.

컴파일러·옵션 비교(12-05, 12-06 변경 전; 창당 지연시간 중앙값): gcc -O2 109 ms, -O3 93, -O3 + LTO 97, -O3 + PGO 96, clang -O3 93;
x86-64-v3 66; -march=native 63, native + LTO + PGO 67, clang native 70. LTO와 PGO는 이득이 없어(오차 범위 안에서 조금
느림) 기본 빌드에 넣지 않았습니다. `-march=native`는 512비트 벡터(`-mprefer-vector-width=512`)가 256비트보다 FFT에서
빨라(311묶음 5.9 대 7.0 ms) 켰습니다. AVX-512가 없는 x86에는 v3가 거의 같은 속도입니다.

처리량(Day 1 전체 1,860개 창, 5초 간격, 한 프로세스): Python 3.6창/s(한 프로세스). `make` 12.4 / 23.4 / 39.3 / 49.3창/s,
native(LTO+PGO 빌드) 16.9 / 30.7 / 53.1 / 64.4창/s(1 / 2 / 4 / 6스레드). 6코어에서 3.8~4배(12-05). 12-06 변경 뒤
native(일반 빌드) 19.4 / 35.7 / 60.5 / 79.2창/s, 같은 실행의 변경 전 17.9 / 31.4 / 54.8 / 69.3창/s.

창 하나를 여러 스레드로(`--threads N`, 창 1개, 벽시계 ms, 1 / 2 / 4 / 6스레드; 12-05, 변경 전):
- 1분 캡처(w = 0): `make` 67.7 / 39.5 / 33.0 / 34.3, native 40.4 / 23.9 / 19.6 / 20.1
- Day 1 스윙 창(w > 0): `make` 83.5 / 49.4 / 45.3 / 41.7, native 56.6 / 39.4 / 40.5 / 37.7

2스레드에서 1.4~1.7배, 그 이상은 거의 늘지 않습니다. 스윙 주기 → 스윙 비율 → (w > 0이면) 두 번째 FarSense가
순서대로 이어지는 경로가 한계입니다. 12-06 변경 전후를 번갈아 9회씩 잰 Day 1 스윙 창(native, 중앙값): 1스레드
64.8 → 61.3 ms, 2 / 4 / 6스레드 33.1 / 26.5 / 26.3 → 35.1 / 27.7 / 27.0 ms(잡음 범위). 여러 스레드에서는 첫 단계의
가장 긴 작업이 FarSense라 스윙 주기가 짧아진 효과가 가려지고, 스윙 비율 a, ab를 한 작업으로 합쳐 둘째 단계의 가장
긴 작업이 1 ms 정도 길어졌습니다.

측정하지 못한 것: **보드(aarch64)에서의 실행과 시간**. `make aarch64`로 정적 바이너리(1.0 MB, Cortex-A78, NEON
min/max와 FMA 경로)를 빌드했지만, 보드에 파일을 올려야 해서 실행하지 않았습니다. 노트북에는 aarch64 에뮬레이터도
없어 aarch64 결과의 정확도도 아직 확인하지 못했습니다.

## 적용한 최적화와 측정한 효과

개발 중 한 단계씩 재고 남긴 것입니다. 앞의 네 줄은 1분 캡처 창(20261022_040441, w = 0), 나머지는 Day 1 스윙
창(t0 = 3000 s, w > 0)이나 같은 창의 구간 타이머(`make profile`) 기준입니다.

| 변경 | 측정(전 → 후) | 결과 |
|---|---|---|
| 창 디코드: fftshift를 연속 두 구간 복사로, 14비트 부호 확장을 정수 연산으로, 구조적 null을 원시값 OR로 찾음(NaN 중간 배열 없음); 직접경로 게이트를 디코드 중에 8프레임씩 적용해 10 MB짜리 chain 1 행렬을 없앰 | 창 디코드 16 → 5 ms | 유지 |
| 게이트 IFFT: 8프레임을 레인으로 묶은 배치 FFT, 0 채움으로 자명한 앞 2단계 생략, 두 단계를 레지스터 안에서(radix-2²), `__restrict` | 1024점 x 8 x 311묶음: 이식용 31.7 → 6.9 ms, native 10.8 → 4.6 ms | 유지(결과 비트 동일) |
| 게이트 최댓값 탐색을 분기 없는 형태로 | 차이 없음(FFT가 지배) | 유지(무해) |
| 부반송파 중앙값: 정렬 네트워크(Batcher, 중앙 순위에 필요한 비교만 남김)를 8행씩, SSE2/AVX/AVX-512/NEON min·max 명령으로 | 이식용 스텝 단계 21.1 → 11.7 ms(아래 double 거름과 함께) | 유지 |
| 스윙 주기: 모든 지연을 제곱비(제곱근 없음)로 걸러 최솟값 근처만 정확히 재계산(`tfm_phys_fast`의 방식), 시간 블록이 캐시에 있는 동안 모든 지연을 처리 | native 14.5 → 6.9 ms(float32 거름), 8 ms(double 거름) | double로 유지: float32는 AVX-512에서 20% 빠르지만 SSE2에서 더 느림(스텝 21.1 대 16.6 ms)이고 오차 한계도 double이 단순. 12-06에 아래 개수 세기 판정으로 대체 |
| FarSense: Savitzky-Golay와 구간 DFT를 열 방향 axpy로(원소별 합산 순서는 같음), 8192점 위상표 | FarSense 23.7 → 19.7 ms | 유지 |
| 구간 DFT 누적을 레지스터 배열에 | 3.2 → 6.7 ms | 되돌림 |
| 구간 DFT를 대역 bin 4개씩 묶어 누적 행을 L1에 | native 6.6 → 5.8, 이식용 9.3 → 7.8 ms | 유지 |
| FarSense 에너지: FMA 명령이 있으면 하드웨어 fma(float 레인) | 이식용(double 흉내) 21.5 대 native 6.4 ms(같은 창) | 대상별 선택 |
| Gram 행렬(부분공간 31x31 복소, 호흡선 62x62): 행 단위 바깥곱 누적, 위 삼각형만 | 이식용 호흡선 11.0 → 9.1 ms | 유지 |
| 고유값 분해: 위 k개 벡터만(QL 회전을 기록해 k개 단위벡터에만 적용) | 62x62 한 번 0.37 → 0.25 ms | 유지 |
| tred2 저장을 전치해 내부 루프를 연속 접근으로 | 호흡선 고유값 2.8 → 2.2 ms(창당) | 유지(결과 동일) |
| Householder 반사를 Q를 만들지 않고 k개 벡터에 직접 | 5.5 → 4.7 ms(스윙 창, 22회) | 유지 |
| 색인 중 읽은 구간을 64 MB마다 매핑에서 해제(`madvise`) | Day 1 최대 RSS 1.73 GB → 91 MB, 시간 차이 없음 | 유지 |
| 64바이트 벡터 확장 타입의 비교 교환 | SSE2에서 원소별 스칼라 코드로 풀림 | 내장 명령으로 교체 |
| (12-06) 스윙 주기 세밀 탐색을 개수 세기 판정으로: 지연마다 중앙값을 구하는 대신 "지금까지의 최솟값보다 확실히 큰가"만 셈(한 표본의 부반송파 과반이 넘으면 그 표본의 중앙값이 넘고, 표본 과반이 넘으면 시간 중앙값이 넘음; 1e-12 상대 여유, 답이 정해지는 즉시 중단). 거친 주기의 지연부터 바깥으로 돌고, 판정으로 넘기지 못한 지연만 정확히 계산(창당 평균 5~7개) | 구간 타이머, 창 40개 평균: 거름 + 재계산 native 9.1~9.7 → 4.9~5.0 ms, 이식용 거름 13.1~13.3 → 5.2~5.4 ms | 유지(출력 비트 동일) |
| (12-06) 중복 계산 제거: sT는 세밀 탐색에서 구한 스텝 계열을, plf_g는 s025의 스텝 계열을 그대로 씀; swing_a = 0이면(2,652개 창 중 92.8%) u_g15v = g15_res(스윙 위상 평균의 0배를 빼는 것이므로); 스윙 비율 a와 ab가 중심화와 6초 이동평균을 함께 씀 | 단계 중앙값(`make`, 창 40개): 반사 4.40 → 3.85, 스윙 비율 2.27 → 1.91, plf 3.03 → 2.84 ms(sT 몫은 스텝 단계에). 두 변경 합계: 스텝 + 스윙 주기 15.8 → 7.0 ms, 창당 지연시간 `make` 93.0 → 83.2, `v3` 64.6 → 57.5, `native` 62.9 → 58.9 ms | 유지(출력 비트 동일) |

시간이 걸리는 단계의 결과는 모두 변경마다 Python 비교 시험(41개 창, 마지막에 2,652개)으로 확인했습니다. 12-06의 두
변경은 결과를 바꾸지 않는 변경이라, 바꾸기 전 바이너리와 2,652개 창의 출력(`--raw`, 모든 수 `%.17g`)을
이식용·native 빌드 모두 바이트 단위로 비교해 같음을 확인했습니다(따라서 위 정확도 표도 그대로입니다).

## 남은 병목과 다음 단계

- **FarSense**(창 시간의 30~40%): 10초 창 26개 x 각도 100개 x 대역 bin 66개의 float32 에너지가 핵심입니다. FMA가
  없는 기준 x86에서는 double로 흉내 내느라 두 배 이상 느립니다. 스윙이 보이면 한 번 더 돕니다.
- **스윙 주기**: 세밀 탐색의 지연 약 84개를 개수 세기로 판정하고 5~7개만 정확히 계산해도 약 5 ms(native)가
  남습니다. 탐색 범위(±1초)에서 곡선이 평평해 판정마다 표본의 85~90%를 봐야 끝나기 때문입니다.
- **게이트 FFT**: 창마다 1024점 IFFT 약 2,500번(8~11 ms).
- **보드에서의 측정**이 다음 단계입니다. 보드의 Python(32비트, BLAS·SIMD 없는 numpy)은 판정 하나에 1.88 s였습니다.
  보드에 `build/csi_judge-aarch64`를 올려 같은 창을 돌리면 시간과 정확도를 한 번에 확인할 수 있습니다.
- **스트리밍**: 보드는 5초마다 마지막 61초를 판정하므로 창의 92%가 겹칩니다. 디코드·게이트 결과를 프레임 단위로
  두고 다시 쓰면 판정당 약 12 ms(창 디코드 + 게이트)를 더 줄일 수 있습니다. FrameRing에 해당하는 상주 모드는
  아직 없습니다. 긴 캡처를 5초 간격으로 판정하는 배치도 같습니다(프레임 하나가 약 12개 창에 들어감). 게이트 입력을
  정하는 live 부반송파·null 구성은 창마다 정해지지만 Day 1의 1,861개 창 내내 같았으므로, 그 구성이 같을 때만
  재사용하면 결과는 비트 단위로 같습니다. 리샘플부터는 창마다 격자(첫 프레임 시각, 표본율)가 달라 다시 계산해야
  합니다.
- 정확도 쪽 트레이드오프: FarSense 에너지의 FMA 경로와 double 흉내 경로는 드물게(약 2^-28 확률) float 1 ulp 다를 수
  있습니다. 이번 2,652개 창에서는 두 빌드의 결과가 같았습니다.
