# 새 기기에서 재현하기

아무것도 설치되지 않은 Linux 기기에서 이 브랜치(`deliverable/csi-presence-final`)를 받아,
웹 앱 실행, 발표 자료 숫자 확인, 원시 캡처에서 모델 출력 다시 계산, 재학습, 보드 연결까지 하는 순서입니다.
단계마다 필요한 것과 나와야 하는 결과를 적었습니다. 산출물별 위치는 [`DELIVERABLES.md`](DELIVERABLES.md),
기능별 설명은 [`README.md`](README.md)에 있습니다.

| 단계 | 필요한 것 | 확인하는 것 | 걸리는 시간 |
|---|---|---|---|
| [1. 설치](#1-설치) | 인터넷 | | 5분 정도 |
| [2. 테스트](#2-테스트) | | 이 기기에서 코드가 도는지 | 1분 |
| [3. 발표 자료 숫자](#3-발표-자료-숫자) | (git에 있는 판정 결과) | 덱의 모든 숫자 | 몇 초 |
| [4. 웹 앱](#4-웹-앱) | (캡처가 있으면 캡처 화면까지) | 화면 | |
| [5. 원시 캡처에서 모델 출력](#5-원시-캡처에서-모델-출력) | 데이터셋 | 백엔드의 P가 덱의 P와 같은지 | 2분 정도 |
| [6. 재학습](#6-재학습) | 데이터셋, 특징 캐시, 30초 모델 입력, PyTorch | 다시 학습한 가중치가 이 브랜치와 같은지 | 60초 모델 1분, 30초 모델 5분 정도 |
| [7. 보드 연결](#7-보드-연결) | LG TV 보드, USB–RS-232C, 랜선 | 캡처, Realtime 탭, 보드 상시 실행 | |

1~4단계는 git에 있는 것만으로 됩니다. 5~6단계의 데이터는 용량과 개인정보(사람이 있는 방의 측정) 때문에
저장소에 넣지 않았고 따로 전달합니다([데이터 배치](#데이터-배치)).

기준 환경은 x86_64 Ubuntu입니다(작성 기기 Ubuntu 26.04). 캡처와 보드 연결은 `ip`, `iw`, `fcntl`을 쓰므로
Linux에서만 됩니다.

## 1. 설치

시스템 도구: git, curl, [uv](https://docs.astral.sh/uv/)(Python 관리), Node.js 20 이상.
Python 3.12는 uv가 받으므로 따로 설치하지 않아도 됩니다. Ubuntu의 apt `nodejs`는 버전이 낮을 수 있어
nvm으로 설치합니다.

```bash
sudo apt update && sudo apt install -y git curl
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
exec $SHELL -l                   # 새 셸에서 uv, nvm이 잡힘
nvm install 22
```

저장소를 받고, 잠금 파일(`uv.lock`, `package-lock.json`)에 적힌 버전 그대로 설치합니다.

```bash
git clone -b deliverable/csi-presence-final https://github.com/Ariaspect/feitcsi_parser.git
cd feitcsi_parser
uv sync --locked                 # .venv: Python 3.12 + 런타임(numpy, pandas, scipy, FastAPI) + 테스트 도구
npm ci                           # 루트 개발 도구(concurrently)
npm --prefix frontend ci         # 프런트엔드
npm run build                    # frontend/dist
```

웹캠 프레임 라벨링(YOLO)을 쓸 기기만 `uv sync --locked --group cv`를 더 합니다(7단계, 선택).

## 2. 테스트

```bash
uv run pytest -q                 # 예상: 313 passed, 14 skipped
npm --prefix frontend test       # 예상: 166 passed
```

건너뛰는 14개는 실제 캡처가 필요한 시험입니다. `captures/`에 데이터셋을 연결하면(4단계) 함께 돌아 327 passed가 됩니다.
`npm run build`를 하지 않았으면 빌드한 화면을 확인하는 시험 2개가 더 건너뜁니다.

## 3. 발표 자료 숫자

발표 자료의 숫자는 모두 git에 있는 판정 결과(`experiments/final_window_swa_20261130/lg/results/`)에서 다시 계산됩니다.
데이터는 필요 없습니다. 시각이 한국 시간으로 찍히도록 `TZ`를 줍니다.

```bash
TZ=Asia/Seoul uv run python experiments/final_window_swa_20261130/laptop/deck/print_values.py
```

처음 몇 줄이 아래와 같아야 합니다.

```
작은 방: KPI#1 100%, KPI#2 81.9%, 전체 89.1%  (n (105, 105, 131, 160, 236, 265))
큰 방: KPI#1 92.3%, KPI#2 92.0%, 전체 92.2%  (n (132, 143, 115, 125, 247, 268))
가정집: KPI#1 100%, KPI#2 91.9%, 전체 95.1%  (n (105, 105, 147, 160, 252, 265))
세 환경: KPI#1 96.9%, KPI#2 88.3%, 전체 92.1%  (n (342, 353, 393, 445, 735, 798))
KPI#3 spread 6.0 %p, range (89.1, 95.1)
Day 1: KPI#1 93.7, KPI#2 95.2, 전체 94.4; ...
Day 2: KPI#1 99.8, KPI#2 87.8, 전체 93.2; ...
```

뒤이어 조건별 정확도, 데모(100), 30초 모델(전체 78.7%), 입·퇴실 지연이 나옵니다. 숫자마다 덱의 어느 쪽인지는
[`experiments/final_window_swa_20261130/README.md`](experiments/final_window_swa_20261130/README.md)에 있습니다.

## 4. 웹 앱

```bash
npm run serve                    # API + 빌드한 화면, http://localhost:8000
curl -s localhost:8000/api/health   # {"status":"ok"}
```

- 캡처가 없어도 됩니다. Realtime 탭은 보드 연결 설정(`rig.env`, 7단계)이 없으면 "no wired path configured"로 기다립니다.
- 데이터셋을 받았으면 저장소의 `captures/`로 연결합니다. 하위 폴더까지 읽습니다.
  ```bash
  ln -s /data/csi/dataset captures
  ```
  그러면 캡처 목록에서 캡처를 열어 Channel, Doppler 탭(CSI)과 Physics 탭(그 캡처의 61초 창에 대한 최종 모델의 판정)을 볼 수 있습니다.
- 개발 모드(코드 고치면 바로 반영): `npm run dev:all` 후 http://localhost:5173. 다른 기기에서 접속하는 설정은
  README [Run](README.md#run)에 있습니다.

## 5. 원시 캡처에서 모델 출력

백엔드 코드(웹의 Physics 탭, Realtime 탭과 같은 코드)로 데이터셋의 원시 캡처에서 P를 다시 계산해, 덱의 P와 비교합니다.
대상은 세 환경의 채점 대상 903분과 Day 1(실생활룸, 10-23)의 5초 간격 창 1,877개입니다.

```bash
CSI_CAPTURES=/data/csi/dataset OPENBLAS_NUM_THREADS=1 \
  uv run python scripts/verify_deck_model.py experiments/final_window_swa_20261130 8    # 8 = 프로세스 수
```

결과는 `experiments/final_window_swa_20261130/verify/verify_deck_summary.json`과 `verify_deck_rows.csv.gz`에 씁니다.
git에 있는 같은 파일(lg에서 계산)을 덮어쓰므로 `git diff`로 비교할 수 있고, `git checkout -- experiments/final_window_swa_20261130/verify`로
되돌립니다. 요약에서 확인할 값:

| 항목 | lg의 결과 |
|---|---|
| `environment_rows` | n 903, `max_abs_dp` 1.8e-7, `verdict_flips` 0, `rate_ok` true |
| `day1_windows` | n 1,877, `max_abs_dp` 4.4e-7, `verdict_flips` 0, `rate_ok` true |
| `accuracy.env1-3` | KPI#1 96.88, KPI#2 88.31, 전체 92.11 |

P 차이 1e-7 수준은 계산 순서와 BLAS 차이이고, 판정이 바뀐 창이 없어야 합니다. lg에서 2분 정도 걸렸습니다
(2026-12-04, 새 HOME과 데이터 패키지로 이 명령 그대로: 위 표와 같은 값, 116초).

## 6. 재학습

최종 60초 모델과 30초 모델을 처음부터 다시 학습해 이 브랜치의 가중치·판정과 비교합니다. 학습은 런타임과 따로
PyTorch, scikit-learn이 있는 Python을 씁니다(`pyproject.toml`에는 없음). lg에서 쓴 버전으로 맞춥니다.

```bash
uv venv ~/csi-train --python 3.12
uv pip install --python ~/csi-train numpy==2.5.2 pandas==3.0.5 scipy==1.18.0 scikit-learn==1.9.0
uv pip install --python ~/csi-train torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
```

작업 폴더를 만들고(스크립트를 복사하면서 경로만 바꿈) 학습합니다.

```bash
R=experiments/final_window_swa_20261130/lg/reproduce
bash $R/setup.sh ~/csi-work /data/csi/feat /data/csi/dataset /data/csi/labdata
bash $R/run.sh ~/csi-work ~/csi-train/bin/python
```

마지막 줄이 `ALL EQUAL`이면 60초 모델의 행 4,571개와 30초 모델의 행 5,323개의 P와 판정, 두 가중치 파일
(`backend/tfm_deck.npz`, `experiments/final_window_swa_20261130/models/tfm_deck30.npz`)이 모두 같다는 뜻입니다.

- 30초 모델 입력(`labdata`)이 없으면 두 명령 앞에 `SKIP30=1`을 붙이고 `setup.sh`의 마지막 인자를 뺍니다. 60초 모델만 학습합니다.
- 비트 단위 일치는 lg(Intel Core Ultra 9 285K)에서 두 번 확인했습니다. 학습 당시 환경(Python 3.12.13, torch cu130 빌드를
  CPU로 실행)과, 2026-12-04에 새 HOME에서 이 절의 명령 그대로 만든 환경(uv가 받은 Python 3.12.16, torch 2.14.0+cpu
  휠, 데이터 패키지)입니다. 둘 다 `ALL EQUAL`이었고, 뒤의 것은 `setup.sh`와 `run.sh`에 5분 걸렸습니다.
  CPU나 BLAS가 다르면 P가 조금 달라질 수 있고, 그러면 `compare.py`가 다른 항목을 출력합니다.
- 특징 캐시(`feat`)는 이 브랜치만으로는 다시 만들 수 없습니다. 이유는 [`DELIVERABLES.md`](DELIVERABLES.md) 5절에 있습니다.

## 7. 보드 연결

캡처, Realtime 탭, 보드 상시 실행에 필요합니다. 자세한 설명은 README [Connecting the board](README.md#connecting-the-board)에 있습니다.

1. **도구**: `sudo apt install -y openssh-client iproute2 iw iputils-ping psmisc tmux tio`
   (웹캠 프레임을 쓰면 `v4l-utils`, 웹캠 실시간 보기는 `ffmpeg`)
2. **설정 파일**: `cp rig.env.example rig.env`. 이 기기와 보드에 맞는 값만 채웁니다. 빈 값은 그 기능을 끕니다.
3. **시리얼**(보드가 절전에 들어갔거나 네트워크가 죽었을 때 깨우고 복구): USB–RS-232C를 보드의 RS-232C 제어 포트에 꽂고
   `tmux new -d -s tio 'tio -b 115200 /dev/ttyUSB0'`.
4. **랜선**(데이터 경로, 빠름): `ip -br link`로 케이블을 꽂으면 UP이 되는 인터페이스를 찾아 `WIRED_IFACE`에 넣고,
   양쪽에 같은 서브넷 고정 주소를 줍니다(AP의 WiFi 서브넷과 겹치지 않게). 보드 주소는 `BOARD`에 넣습니다.
5. **ssh 키**: 이 기기의 공개 키를 보드 root의 `~/.ssh/authorized_keys`에 넣고(시리얼 콘솔에서) `ssh root@<BOARD_IP> true`로 확인합니다.
6. **WiFi**: 보드가 측정할 AP의 SSID를 `WIFI_SSID`에 넣습니다. 측정 대상 AP의 MAC은 설정하지 않습니다.
   캡처에서 프레임이 가장 많은 송신기를 자동으로 씁니다(README [Source MAC](README.md#source-mac)).
7. **첫 캡처**: `scripts/capture_mtk_hourly.sh --duration 60`, 그다음 `tail captures/mtk_capture.log`.
   로그에 `LINK  wired board <BOARD_IP> via <WIRED_IFACE>`와 `AP <SSID> …`가 나오면 됩니다. 웹 캡처 목록에도 나타납니다.
8. **Realtime 탭**: 웹 서버를 다시 시작하면(`rig.env`를 읽음) 보드 스트림을 받기 시작합니다. 방을 비운 채
   설치 기준(빈방 5분)을 잡으면 5초마다 판정합니다.
9. **보드 상시 실행**(선택): 백엔드를 보드에 복사해 보드에서 직접 판정합니다. 명령은 README
   [The always-on run on the board](README.md#the-always-on-run-on-the-board)에 있습니다.

## 데이터 배치

따로 받는 데이터 패키지(2026-12-04, 27 GB)의 `csi/` 폴더를 `/data/csi`에 두면 위 명령을 그대로 쓸 수 있습니다
(경로는 바꿔도 됩니다). 받은 뒤 `cd /data/csi && sha256sum -c --quiet SHA256SUMS`로 확인합니다(출력이 없으면 모두 일치).

```
/data/csi/
  dataset/        원시 캡처 1,917개(26 GB): <yyyymmdd>/<stem>.bin, 같은 이름의 _meta.json(조건, 메모), 있으면 _cv.json(웹캠 사람 검출 결과)
  feat/           특징 캐시 7개(129 MB): caps.npz scnA.npz scnB.npz scnC.npz scnD.npz refB.npz refD.npz
  labdata/        30초 모델 입력 6개(1.1 GB):
                    cy_short_phys_std_30.pkl
                    env2data13/lowp5_seq13pw.pkl
                    demo1123/demo.bin  demo1123/install.bin
                    scnD1123/cat_scn_stream_1795411939929.bin  scnD1123/cat_scn_stream_1795413023149.bin
```

라벨(정답 표)은 git의 `data/`에 있습니다([`data/README.md`](data/README.md)). 웹캠 프레임(사람이 찍힌 사진, 10 GB)은
패키지에 넣지 않았습니다. 패키지 안의 `README.md`에 뺀 것과 그 이유가 있습니다.
