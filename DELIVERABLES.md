# 최종 산출물: Wi-Fi CSI 기반 사람 재실·부재 감지

이 브랜치(`deliverable/csi-presence-final`)는 main(`8935636`)에서 최종 발표 자료(보정수정후 버전)에 나온 모델과 그 실행 경로만
남긴 산출물 브랜치입니다. 판정 코드와 웹 화면은 최종 모델 하나만 씁니다. main은 그대로 두었습니다.

## 1. 산출물 표 (발표 자료 p33 "최종 산출물")

| No. | 결과물 | 이 브랜치의 위치 |
|---|---|---|
| 1 | 재실 감지 식별 AI·ML 모델 (Transformer 가중치, 학습·실시간 판정·데모 코드) | 2절, 3절 |
| 2 | 학습 및 성능 검증용 데이터셋 (3개 환경, 현장 실험 CSI와 분 단위 재실 라벨) | 라벨: `data/` (`ground_truth.csv`, `gt_tables.csv`, `ml_heads_train.csv`, `data/README.md`). 원시 CSI 캡처(`captures/*.bin`)는 용량 때문에 git에 넣지 않고 데이터셋으로 따로 전달 |
| 3 | CSI 데이터 수집 및 전처리 알고리즘 (보드 상시 수집, 전처리, 특징 13개 계산, 빈방 보정) | 4절 |
| 4 | 최종 과제 보고서 | `experiments/final_window_swa_20261130/report/final_report.md` |

## 2. 발표 자료에 나온 모델

| 모델 | 슬라이드 | 가중치 | 판정 코드 | 학습·평가 코드와 결과 |
|---|---|---|---|---|
| **최종 모델**: 60초 창 Transformer (특징 13개, 파라미터 3,665개, 60초 창 전체로 학습, 13~25 epoch 가중치 평균(SWA), seed 0 한 모델, P > 0.5면 재실, 30 Hz 미만 창은 판정하지 않음) | p2, p11~12, p19~26, p28~31, p33, p36, p40~43, p49 | `backend/tfm_deck.npz`, `backend/tfm_deck.json`, 채널 목록 `backend/tfm_phys.json` (판정 코드가 시작할 때 읽음) | `backend/tfm_phys.py` (`calibrate`, `predict`, `judge`), `backend/tfm_model.py` (`forward`) | `experiments/final_window_swa_20261130/lg/scripts/cy_v2_eval.py` (`v1_full_swa`), `export_final_model.py`; 결과 `lg/results/final60/` |
| **30초 모델**: 같은 방식, 30초 창(31 토큰, 파라미터 3,185개) | p27, p28, p44, p45 | `experiments/final_window_swa_20261130/models/tfm_deck30.npz`, `.json` (다시 학습해 덱의 30초 P를 모두 그대로 재현함을 확인) | `backend/tfm_model.py` `forward` (31 토큰 입력) | `lg/scripts/cy_final30.py`, `cy_final30_seeds.py`, `export_final30_model.py`; 결과 `lg/results/final30/` |
| **Model Size Study** (ablation 18개 설정 × seed 5개) | p50 | 학습 후 버림 (결과만 보존) | — | `lg/scripts/cy_v2_ablation.py`; 결과 `lg/results/ablation/table.csv`, `rows.csv.gz` |
| **E2E 모델** (원시 CSI 입력, `sbo.B.lfhftl.st16.att.noaug.xt`, seed 3개 × 폴드 5개) | p46~48 | `backend/e2e_deploy/` (`experiments/e2e/deploy_bundle_xt.py`로 변환; `check.json`: 창 1,458개에서 numpy와 torch 판정 차이 0) | `backend/e2e_np.py`, `backend/stream_e2e.py`, `backend/stream_run_e2e.py` | `experiments/e2e/` (`README.md`; 학습 `run.py`, `configs.py`, `e2e.py`), `experiments/final_deck_20261128/lg/e2e/` (`xt_fit.py`, `xt_loeo.py`); 결과 `experiments/final_deck_20261128/lg/results/e2e_loeo_*.xt.csv`, `laptop/rtp/e2e5s_xt_*.csv` |
| **25' LG PoC** (비교 대상, LG 보드 검출기를 녹화 캡처에 재생, 고정 문턱값) | p20, p36, p49 | 없음 (문턱값 37 / 26 / 37 dB, 데모 21 dB) | LG 검출기 `backend/vendor/csi_dump_parsing.py` (받은 그대로), 재생 `scripts/lg_detect_replay.py` (보드와 같은 numpy 1.26.4 환경 `.venv-board`에서 실행, `backend/vendor/__init__.py` 참고) | `experiments/final_deck_20261128/laptop/poc/`, `laptop/rtp/poc_*` |

모든 덱 수치(60초, 30초, Day 1·2, 데모, 입장·퇴장 지연)는 다음 한 줄로 다시 출력됩니다. 지연은 같은 폴더의
`delays.py`가 `lg/results/final60`, `final30`의 판정 행에서 계산해 둔 `delays_60.csv`, `delays_30.csv`를 출력합니다.

```
TZ=Asia/Seoul .venv/bin/python experiments/final_window_swa_20261130/laptop/deck/print_values.py
```

PoC, E2E, 데이터셋 분량(p18, p37~39) 수치의 출처는 `experiments/final_deck_20261128/README.md`의 "Slide → source" 표에 있습니다.
그중 다음 스크립트는 이 브랜치 파일만 읽어 덱 수치를 그대로 다시 출력합니다.

```
.venv/bin/python experiments/final_deck_20261128/laptop/prov/poc13.py              # p20 PoC 환경별, p49 문턱값 37 / 26 / 37 dB
.venv/bin/python experiments/final_deck_20261128/laptop/prov/poc_demo_segments.py  # p36 데모 PoC 45.7 % (21 dB)
.venv/bin/python experiments/final_deck_20261128/laptop/rtp/score5s.py             # p47~48 E2E Day 1, Day 2 (E2E xt 행)
.venv/bin/python experiments/final_deck_20261128/laptop/prov/p18_wrap.py           # p18 데이터셋 분량
```

## 3. 실시간 판정과 데모

| 용도 | 실행 |
|---|---|
| 보드에서 상시 수집 + 5초마다 판정 | `python3 -m backend.stream_run --out DIR --fold scnC --install 5` (설치 직후 빈방 5분으로 보정). 보드에 `/var/csi/csi_stream.sh`(캡처 스크립트의 보드 쪽, `scripts/capture_mtk_hourly.sh`가 설치)와 `backend/` 사본이 있어야 합니다. 복사와 실행 명령은 `README.md`의 The always-on run on the board |
| 웹 (Channel, Doppler, Physics, Realtime 탭) | `npm --prefix frontend run build`로 프런트엔드를 빌드한 뒤 `uv run uvicorn backend.app:app --port 8000`, 자세한 방법은 `README.md`의 Run. 캡처와 Realtime 탭은 보드와 연결된 노트북에서 `rig.env`를 채운 뒤 씁니다 (`README.md`의 Connecting the board) |
| Realtime 탭 | `backend/realtime.py` + `backend/realtime_presence.py`: 보드 스트림을 받아 최종 모델(작은 방 + 큰 방으로 학습한 폴드 `scnC`)로 5초마다 판정 |
| 데모 영상 (p21)과 생성 스크립트 | `experiments/final_window_swa_20261130/laptop/demo/` |
| 원시 캡처에서 덱 수치 검증 | `scripts/verify_deck_model.py` (903분 최대 차이 1.8e-7, 판정 차이 없음) |
| 보드 판정 시간 (60초 1.88 s, 30초 0.63 s) | `scripts/bench_deck_board.py`, `experiments/final_window_swa_20261130/verify/board_final_run1.json`, `board_final_run2.json` (최종 모델로 두 번 측정, 보드 P와 노트북 P 최대 차이 1.6e-8: `board_vs_laptop_p.txt`); 부하 시험은 `experiments/final_deck_20261130/laptop/board_stream/` |

## 4. CSI 수집과 전처리

| 단계 | 코드 |
|---|---|
| 보드 연결 (시리얼 콘솔은 깨우기·복구, 유선 랜은 데이터, 랜이 없으면 WiFi) | `rig.env.example` → `rig.env`, `scripts/rig_env.sh`, `backend/rig.py`; 절차는 `README.md`의 Connecting the board |
| 캡처 (LG O26, MT7921, 약 42 Hz; 노트북 `captures/`에 저장) | `scripts/capture_mtk_hourly.sh` (웹의 캡처 버튼과 cron이 같은 스크립트를 실행), `scripts/webcam_capture.sh`, `scripts/label_frames.sh` |
| 보드 상시 실행의 노트북 쪽 | `scripts/stream_pull.py` (구간 파일과 `judgments.jsonl`을 유선으로 가져옴) |
| 캡처 파싱 | `backend/mtk.py` (`MTKIndex`, `decode_complex`); 프레임 선택 `backend/framediff.py` (`_uniform_selection`) |
| 특징 13개 (1초마다; 움직임 3, 호흡 4, 비인체 구분 6) | `backend/tfm_phys_fast.py` (`series`, `series_grid`), 기준 산식 `backend/tfm_phys.py`, `backend/tfm_series.py`; 부품 `af8.py`, `af8_env1.py`, `farsense.py`, `framediff.py`, `breath_components.py`, `presence.py`, `doppler.py` |
| 보정 (log 후 (값 − 기준 5분 중앙값) ÷ exp(½ log 기준 MAD + ½ log 학습 방 MAD); 기준은 환경 폴드는 라벨 없이 고른 P 하위 5분(low-P5), 시나리오·Realtime·보드는 설치 직후 빈방 5분) | `backend/tfm_phys.py` `calibrate`; 스트리밍 `backend/stream_phys.py` (`Reference`, `calibrate`) |
| 라벨 | `scripts/build_ground_truth.py`, `scripts/gt_tables.py`, `backend/truth.py` |

## 5. 학습 재현

최종 60초, 30초 모델은 `experiments/final_window_swa_20261130/lg/reproduce/`로 다시 학습합니다.

```
bash experiments/final_window_swa_20261130/lg/reproduce/setup.sh WORK FEAT CAP [LABDATA]   # WORK: 새 폴더 또는 빈 폴더
bash experiments/final_window_swa_20261130/lg/reproduce/run.sh WORK PYTHON
```

- 학습 스크립트(`experiments/*/lg/scripts`, 일부 모듈은 이전 패키지 `final_deck_20261128`, `final_deck_20261130`에 있음)는
  lg 서버의 `/home/lg_csi/ml_lab`에서 실행한 그대로라 경로가 그 서버 기준입니다. `setup.sh`가 스크립트를 작업 폴더 `WORK`에
  복사하면서 경로만 바꾸고, 결과도 `WORK`에만 씁니다.
- git에 있는 입력: 라벨(`data/`), `backend/tfm_phys.json`(모델 채널 목록, 방별 설치 빈방 5분 `ref_keys`, 30초 특징 캐시의
  행 순서 `phys_channels`. 캐시 행에는 13개 채널 뒤에 이전 모델의 채널 `pk_u`, `bs_u`가 있음), 작은 입력 파일 12개(`experiments/final_window_swa_20261130/lg/inputs/`, 11 MB). 그중
  `lg/inputs/scripts/fit_ml_heads.py`와 `lg/inputs/data/ml_heads.json`은 학습 공용 모듈 `cy_proto.py`, `cy_curve_eval.py`가
  import할 때 읽는 11-03 ML 탭 모델 파일이라(최종 모델의 입력은 아님) 제품 코드(`scripts/`, `backend/`)에 두지 않고
  여기에만 두었습니다.
- git에 없는 입력 (`setup.sh`의 인자. 이 브랜치만으로는 재현 키트를 돌릴 수 없고, 아래 파일을 따로 받아야 합니다):
  - `FEAT`: 특징 캐시 `v2/feat/*.npz` 7개(129 MB). lg 캡처의 `caps`, `scnA~C`, `refB`는 `lg/scripts/cy_v2_extract.py`로,
    11-23 스트림의 `scnD`, `refD`는 `laptop/extract/v2_extract_d.py`로 만들었습니다. 다만 이 브랜치만으로는 다시 만들 수
    없습니다. `cy_v2_extract.py`는 `backend.phys_v2`를 lg의 백엔드 사본(`/home/lg_csi/ml_lab/v2/code`)에서 import하는데,
    이 브랜치에는 `lg/scripts/phys_v2.py`로만 있습니다. `v2_extract_d.py`는 노트북에만 있는 입력(11-23 스트림 폴더,
    Realtime 기준 파일, 작업 당시 임시 폴더의 창 목록)을 읽습니다. 특징 캐시 생성은 다시 돌려 보지 않았습니다.
  - `CAP`: 원시 캡처(데이터셋).
  - `LABDATA`: 30초 모델만 쓰는 큰 파일 6개(1.1 GB). 30초 특징 캐시 2개와, 데모와 Day 2 조각을 잘라 내는 11-23 스트림 4개입니다.
    없으면 두 스크립트 모두 `SKIP30=1`을 붙여 60초 모델만 다시 학습합니다(이때 `LABDATA`는 생략).
  - 상대 경로는 현재 폴더 기준으로 바꿉니다. 입력이 하나라도 없으면 `setup.sh`가 멈춥니다.
- `PYTHON`: numpy, pandas, scikit-learn, torch가 있는 Python (lg: `/home/lg_csi/feitcsi_parser-ml/.venv/bin/python`).
  scikit-learn과 torch는 학습에만 쓰여 `pyproject.toml`에는 없습니다. 아래 비트 단위 재현은 lg 환경(Python 3.12.13, numpy 2.5.2, pandas
  3.0.5, scikit-learn 1.9.0, torch 2.14.0+cu130 CPU 실행, scipy 1.18.0, Intel Core Ultra 9 285K)에서 확인했습니다. 다른
  버전, BLAS, CPU에서는 P가 조금 달라질 수 있고, 그러면 `compare.py`가 다른 항목을 출력합니다.
- `run.sh` 마지막에 `compare.py`가 새 결과를 이 브랜치와 비교합니다. 2026-12-01 lg에서 이 브랜치를 새 폴더에 복사해 실행한 결과:
  60초 모델의 행 4,571개(환경 903분, 시나리오 A~D 창)와 30초 모델의 행 5,323개 모두 P 차이 0, 판정 차이 0이었고,
  가중치 `backend/tfm_deck.npz`, `models/tfm_deck30.npz`도 비트 단위로 같았습니다. 위 입력 말고는 읽은 파일이 없었습니다.
  시간은 60초 모델 약 1분, 30초 모델 약 5분입니다. 12-02 정리(6절) 뒤에도 같은 방법으로 다시 실행해 모두 같음을 확인했고,
  `scripts/verify_deck_model.py`로 원시 캡처에서 다시 계산한 2,780개 창의 P도 정리 전 결과
  (`experiments/final_window_swa_20261130/verify/verify_deck_rows.csv.gz`)와 비트 단위로 같았습니다.
- E2E 모델 학습(`experiments/e2e`)과 특징 캐시 생성은 이 확인에 포함하지 않았습니다.
- 판정에는 이 조건이 필요 없습니다. 가중치와 판정 코드는 numpy만으로 동작합니다.

## 6. 뺀 것

발표 자료의 모델과 관계없는 이전 모델, 탭, 스크립트입니다. main에서 브랜치를 만들 때 뺀 것(12-01)과, 최종 모델만 남기며 더
뺀 것(12-02)입니다. 필요하면 main이나 이 브랜치의 이력(`f6f885d`)에 그대로 있습니다.

| 구분 | 뺀 것 |
|---|---|
| 웹 탭·화면 | FarSense, Hybrid, Hybrid 2, Classifier, ML (사람·이상 모델, Calib41), Transformer (11-09 모델), 프레임 차이 패널; Physics 탭의 11-12 비교 모델 seq15pwu(15F), seq17과 그 전체 데이터 확인·보드 시간 표; Realtime 탭의 15F 판정과 움직임 경보 채널(self ratio, 문턱값, 경보); Channel 탭에서 부르지 않던 타일 지표(`phase_unwrapped`, `phase_detrended`, `csi_ratio_phase_unwrapped`, LG 파서의 `lg_*`)와 Doppler `amplitude`; Channel 탭의 Swap Correction 버튼과 `csi_ratio_*_corrected` 지표; FeitCSI `.dat` 캡처 열기 |
| API | `/api/farsense`, `/api/hybrid`, `/api/hybrid2`, `/api/classifier` (`/features`, `/item`), `/api/af8`, `/api/ml/heads`, `/api/ml/calib41`, `/api/tfm`, `/api/motion-signal`, `/api/frame-diff`, `/api/phase1`, `/api/presence`, `/api/lgdetect`, `/api/lgparse`, `/api/snapshot`, `/api/realtime/threshold` |
| backend 모듈 | `breathing`, `calib41`, `classifier`, `feature_marks`, `hybrid`, `hybrid2`, `hybrid2_calc`, `liu_features`, `ml_columns`, `ml_heads`, `motion`, `motionsig`, `af8_explain`, `lgdetect`, `lgproc`, `stream`, `preprocess`, `vendor/csi_parse.py`, `vendor/csitool.py`, FeitCSI(Intel AX200) `.dat` 리더 `index.py`, `batch.py`, `parser.py`와 그 의존성 CSIKit, Intel 캡처의 rx 스트림 뒤바뀜을 고치던 스왑 보정 `ratio.py`(MediaTek 캡처에는 뒤바뀜이 없음). 남은 모듈에서도 이전 모델·탭에만 쓰이던 함수를 뺌: AF8·11특징 분류기(`af8`, `af8_env1`), 17채널 입력(`tfm_series.series`), 옛 Presence 검출기(`presence`), FarSense 탭(`farsense.compute_farsense`), 프레임 차이(`framediff`), 스펙트럼 측대역 분석(`spectro`), 카메라 채점 보조(`truth`) 등 |
| 가중치·데이터 | `backend/tfm_plf.npz`, `tfm_plf.json` (11-09 모델), `backend/tfm_phys.npz` (11-12 5-seed 모델), `backend/tfm_phys_results.json`; `backend/tfm_phys.json`에서 seq15pwu, seq17 항목과 11-12 확인 행 |
| scripts | `add_bs_columns.py`, `eval_pipeline.py`, `fit_ml_heads.py` (학습 입력 사본은 `lg/inputs/scripts/`), `fit_motionsig.py`, `fit_tfm_calib41.py`, `fit_tfm_phys.py`, `verify_tfm_phys.py`, `verify_tfm_phys_fast.py`, `run_experiment.sh`, `stage2~5_*.py`, `build_board_bundle.sh` (10월 af8·h2 보드 번들), `bench_tfm_phys_board.py`, `run_tfm_phys_board.sh`, `tfm_phys_results.py`, `ingest_notes.py` |
| tests | 위 모듈·함수의 테스트와 지운 API의 테스트 |
| experiments | `final_deck_20261128`, `final_deck_20261130`에서 최종 덱 수치·재현에 쓰이지 않는 이전 결과(crop-min, seed 3, 새 보정 덱의 가중치·행·덱 생성 스크립트 등 167개, 5.4 MB)와 `experiments/e2e`의 탐색용 스크립트·`out/` |
| docs·기타 | `hybrid.md`, `hybrid2.md`, `motion_signal.md`, `handoff-motionsig.md`, `one_minute_classifier.md`, `board_calculator.md`, `experiment_log.csv`, `superpowers/`, `figures/`, `frame_step.md` (프레임 차이 패널); 8월 인수인계 메모 `.handoff.md`, 쓰지 않는 cron 설정 `crontab.calib`, `crontab.csi.bak` (`scripts/capture_mtk_hourly.sh --show-cron`이 다시 만듦) |

## 7. 남겨 둔 것 중 최종 모델이 직접 쓰지 않는 것

| 파일 | 남긴 이유 |
|---|---|
| `backend/tfm_series.py`의 `CH` | 30초 학습 경로의 `cy_short_extract.py`가 import할 때 읽는 이전 17채널 입력의 채널 이름 |
| `backend/breath_components.py`의 `KEYS` | 학습 입력 생성 스크립트 `lg/inputs/scripts/fit_ml_heads.py`가 읽는 열 이름 |
| `experiments/final_deck_20261128/`, `final_deck_20261130/` | 이전 판정 방식의 패키지지만 PoC, E2E, 데이터셋 분량, 보드 부하 시험 수치와 학습 스크립트 일부의 출처. 이전 실험 스크립트 일부는 이번에 뺀 backend 함수를 부르는 함수를 그대로 담고 있음 (최종 모델의 학습·재현 경로에서는 부르지 않음) |
| `scripts/cv_presence.py`, `label_frames.sh`, `mjpeg_detect_relay.py` | 로그용 웹캠 영상의 사람 검출로 라벨 작성을 돕는 도구 |
