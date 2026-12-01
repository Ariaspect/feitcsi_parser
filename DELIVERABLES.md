# 최종 산출물: Wi-Fi CSI 기반 사람 재실·부재 감지

이 브랜치(`deliverable/csi-presence-final`)는 main(`8935636`)에서 최종 발표 자료(보정수정후 버전)에 나온 모델과 그 실행 경로만
남긴 산출물 브랜치입니다. main은 그대로 두었습니다.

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
| **최종 모델**: 60초 창 Transformer (특징 13개, 파라미터 3,665개, 60초 창 전체로 학습, 13~25 epoch 가중치 평균(SWA), seed 0 한 모델, P > 0.5면 재실, 30 Hz 미만 창은 판정하지 않음) | p2, p11~12, p19~26, p28~31, p33, p36, p40~43, p49 | `backend/tfm_deck.npz`, `backend/tfm_deck.json` | `backend/tfm_phys.py` (`calibrate`, `predict`, `judge`), `backend/tfm_model.py` (`forward`) | `experiments/final_window_swa_20261130/lg/scripts/cy_v2_eval.py` (`v1_full_swa`), `export_final_model.py`; 결과 `lg/results/final60/` |
| **30초 모델**: 같은 방식, 30초 창(31 토큰, 파라미터 3,185개) | p27, p28, p44, p45 | `experiments/final_window_swa_20261130/models/tfm_deck30.npz`, `.json` (다시 학습해 덱의 30초 P를 모두 그대로 재현함을 확인) | `backend/tfm_model.py` `forward` (31 토큰 입력) | `lg/scripts/cy_final30.py`, `cy_final30_seeds.py`, `export_final30_model.py`; 결과 `lg/results/final30/` |
| **Model Size Study** (ablation 18개 설정 × seed 5개) | p50 | 학습 후 버림 (결과만 보존) | — | `lg/scripts/cy_v2_ablation.py`; 결과 `lg/results/ablation/table.csv`, `rows.csv.gz` |
| **E2E 모델** (원시 CSI 입력, `sbo.B.lfhftl.st16.att.noaug.xt`, seed 3개 × 폴드 5개) | p46~48 | `backend/e2e_deploy/` (`experiments/e2e/deploy_bundle_xt.py`로 변환; `check.json`: 창 1,458개에서 numpy와 torch 판정 차이 0) | `backend/e2e_np.py`, `backend/stream_e2e.py`, `backend/stream_run_e2e.py` | `experiments/e2e/` (학습 `run.py`, `configs.py`, `e2e.py`), `experiments/final_deck_20261128/lg/e2e/` (`xt_fit.py`, `xt_loeo.py`); 결과 `experiments/final_deck_20261128/lg/results/e2e_loeo_*.xt.csv`, `laptop/rtp/e2e5s_xt_*.csv` |
| **25' LG PoC** (비교 대상, LG 보드 검출기를 녹화 캡처에 재생, 고정 문턱값) | p20, p36, p49 | 없음 (문턱값 37 / 26 / 37 dB, 데모 21 dB) | `backend/lgdetect.py`, `scripts/lg_detect_replay.py` | `experiments/final_deck_20261128/laptop/poc/`, `laptop/rtp/poc_*` |

모든 덱 수치(60초, 30초, 지연, Day 1·2, 데모)는 다음 한 줄로 다시 출력됩니다.

```
TZ=Asia/Seoul .venv/bin/python experiments/final_window_swa_20261130/laptop/deck/print_values.py
```

PoC, E2E, 데이터셋 분량(p18, p37~39) 수치의 출처는 `experiments/final_deck_20261128/README.md`의 "Slide → source" 표에 있습니다.

## 3. 실시간 판정과 데모

| 용도 | 실행 |
|---|---|
| 보드에서 상시 수집 + 5초마다 판정 | `python3 -m backend.stream_run --out DIR --model seq13pw --fold scnC --install 5` (설치 직후 빈방 5분으로 보정) |
| 웹 (Channel, Doppler, Physics, Realtime 탭) | `uv run uvicorn backend.app:app --port 8000` 후 프런트엔드 빌드, 자세한 방법은 `README.md`의 Run |
| Realtime 탭 | `backend/realtime.py` + `backend/realtime_presence.py`: 보드 스트림을 받아 최종 모델(작은 방 + 큰 방으로 학습한 폴드 `scnC`)로 5초마다 판정 |
| 데모 영상 (p21)과 생성 스크립트 | `experiments/final_window_swa_20261130/laptop/demo/` |
| 원시 캡처에서 덱 수치 검증 | `scripts/verify_deck_model.py` (903분 최대 차이 1.8e-7, 판정 차이 없음) |
| 보드 판정 시간 (60초 1.88 s, 30초 0.63 s) | `scripts/bench_deck_board.py`, `experiments/final_window_swa_20261130/verify/board_final_run1.json`, `board_final_run2.json` (최종 모델로 두 번 측정, 보드 P와 노트북 P 최대 차이 1.6e-8: `board_vs_laptop_p.txt`); 부하 시험은 `experiments/final_deck_20261130/laptop/board_*` |

## 4. CSI 수집과 전처리

| 단계 | 코드 |
|---|---|
| 보드 상시 수집 (LG O26, MT7921, ~40 Hz) | `scripts/capture_continuous.sh`, `capture_mtk_hourly.sh`, `csi_live_ship.sh`, `sync_captures.sh`, `scripts/stream_pull.py` |
| 캡처 파싱 | `backend/mtk.py` (`MTKIndex`, `decode_complex`), `backend/lgproc.py` |
| 특징 13개 (1초마다; 움직임 3, 호흡 4, 비인체 구분 6) | `backend/tfm_phys_fast.py` (`series`, `series_grid`), 기준 산식 `backend/tfm_phys.py`, `backend/tfm_series.py`; 부품 `af8.py`, `af8_env1.py`, `farsense.py`, `framediff.py`, `breath_components.py`, `presence.py`, `doppler.py` |
| 빈방 보정 (log 후 (값 − 빈방 중앙값) ÷ exp(½ log 빈방 MAD + ½ log 학습 방 MAD)) | `backend/tfm_phys.py` `calibrate`; 스트리밍 `backend/stream_phys.py` (`Reference`, `calibrate`) |
| 라벨 | `scripts/build_ground_truth.py`, `scripts/gt_tables.py`, `backend/truth.py` |

## 5. 학습 재현 조건

학습 스크립트(`experiments/*/lg/scripts`)는 lg 서버의 `/home/lg_csi/ml_lab`에서 실행한 그대로 복사한 것이라 경로가 그 서버
기준입니다. 원시 캡처에서 특징 캐시를 만드는 추출 스크립트(`cy_v2_extract.py`, `laptop/extract/`)부터 다시 돌려야 하고, 일부
모듈은 이전 패키지에 있습니다(`experiments/final_deck_20261128/lg/scripts`, `lg/tmp`, `experiments/final_deck_20261130/lg/scripts`).
가중치와 판정 코드는 numpy만으로 동작하므로 판정에는 이 조건이 필요 없습니다.

## 6. main에서 뺀 것

발표 자료의 모델과 관계없는 이전 모델, 탭, 스크립트입니다. 필요하면 main에 그대로 있습니다.

| 구분 | 뺀 것 |
|---|---|
| 웹 탭 | FarSense, Hybrid, Hybrid 2, Classifier, ML (사람·이상 모델, Calib41), Transformer (11-09 모델), 프레임 차이 패널 |
| API | `/api/farsense`, `/api/hybrid`, `/api/hybrid2`, `/api/classifier` (`/features`, `/item`), `/api/af8`, `/api/ml/heads`, `/api/ml/calib41`, `/api/tfm`, `/api/motion-signal`, `/api/frame-diff`, 그리고 화면에서 부르지 않던 `/api/phase1`, `/api/presence`, `/api/lgdetect`, `/api/lgparse` (모듈 `presence.py`, `framediff.py`, `lgdetect.py`, `lgproc.py`는 남김) |
| backend 모듈 | `breathing`, `calib41`, `classifier`, `feature_marks`, `hybrid`, `hybrid2`, `hybrid2_calc`, `liu_features`, `ml_columns`, `ml_heads`, `motion`, `motionsig` |
| scripts | `add_bs_columns.py`, `eval_pipeline.py`, `fit_ml_heads.py`, `fit_motionsig.py`, `fit_tfm_calib41.py`, `fit_tfm_phys.py`, `verify_tfm_phys.py`, `verify_tfm_phys_fast.py`, `run_experiment.sh`, `stage2~5_*.py`, `build_board_bundle.sh` (10월 af8·h2 보드 번들) |
| tests | 위 모듈의 테스트와 지운 API의 테스트 케이스 |
| docs | `hybrid.md`, `hybrid2.md`, `motion_signal.md`, `handoff-motionsig.md`, `one_minute_classifier.md`, `board_calculator.md`, `experiment_log.csv`, `superpowers/`, `figures/` |

## 7. 남겨 둔 이전 모델 흔적

판정 경로가 import 시점에 읽거나 함수 단위로 섞여 있어 파일째 뺄 수 없는 것들입니다.

| 파일 | 남긴 이유 |
|---|---|
| `backend/tfm_plf.npz`, `tfm_plf.json` | `backend/tfm_model.py`가 import할 때 읽음 (11-09 모델 가중치, 판정에는 쓰지 않음) |
| `backend/tfm_phys.npz`, `tfm_phys.json` | `backend/tfm_phys.py`가 import할 때 읽음 (11-12 5-seed 모델; 채널 목록과 Physics 탭의 비교 모델 seq15pwu, seq17) |
| `backend/af8.py`, `farsense.py` 등 | 특징 계산 함수와 이전 모델 코드가 한 파일에 있음 |
| `experiments/final_deck_20261128/`, `final_deck_20261130/` | 이전 판정 방식의 패키지지만 PoC, E2E, 데이터셋 분량, 보드 부하 시험 수치와 학습 스크립트 일부의 출처 |
| `backend/realtime.py`의 움직임 경보 채널 | Realtime 탭이 최종 모델 판정과 함께 보여 주는 11-02 실시간 시험의 경보 (모델 아님, 문턱값 하나) |
| `scripts/run_tfm_phys_board.sh`, `bench_tfm_phys_board.py` | Physics 탭에 표시하는 11-12 모델의 보드 시간 측정. 최종 모델의 보드 시간은 `bench_deck_board.py` |
| `scripts/cv_presence.py`, `label_frames.sh`, `mjpeg_detect_relay.py` | 로그용 웹캠 영상의 사람 검출로 라벨 작성을 돕는 도구 |
| 모듈 docstring의 옛 이름 | 일부 docstring이 지운 탭, 스크립트, 문서 이름(Transformer 탭, `fit_tfm_phys.py`, `docs/hybrid.md` 등)을 이력으로 언급함 |
| `docs/frame_step.md` | 지운 프레임 차이 패널의 문서지만, 남긴 `backend/framediff.py`(특징 계산 부품)의 설계 근거가 여기 있음 |
