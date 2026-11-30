# 커넥톰 유래 접근 경보와 휴머노이드 회피 연구

[확실] 논문: **A connectome-derived looming alarm in a humanoid dodging loop: alarm source, decoder symmetry, and the limits of a hemisphere-level input model**. 저자: Dongwon Park, EMSYS Robotics(D365 공개 저자 정보 확정 기록). 기준 과학 감사 커밋은 **53c833f23ec958aae718705f0c674b6f70a342a6**입니다.

이 디렉터리는 기존 비공개 저장소의 이력을 복제하지 않은 별도 공개 스냅숏입니다. [공개 연구 사이트](https://dan22dongwon.github.io/connectome-looming-alarm/) · [GitHub 저장소](https://github.com/Dan22dongwon/connectome-looming-alarm) · [검토 기준 릴리스](https://github.com/Dan22dongwon/connectome-looming-alarm/releases/tag/v1.0.0).

![기존 물리 시뮬레이션 녹화](media/poster.jpg)

[기존 회피 영상 열기](media/featured.mp4) · [영문 README](README.md)

## 핵심 결과와 범위

- D450 등록 1차 비교: G0 178/256, TTC 169/256, 정확 McNemar p=0.4261600154669939. 차이를 검출하지 못했으며 동등성을 입증한 것은 아닙니다.
- G1sym 231/256은 **등록 보조 비교**입니다. 배선 자체의 독립적 인과 효과로 해석하지 않습니다.
- D452 거울 짝 96개에서 감지기×방향 상호작용이 확인됐으나 방향·환경 번호·자세는 분리되지 않았습니다.
- D403 경보 출처 교환은 규칙·임계·시점을 함께 바꿉니다. 순수 시점 효과가 아닙니다.
- 모두 개발 분할의 시뮬레이션 결과입니다. 실물 로봇 검증이나 일반적 성능 우월성을 주장하지 않습니다.

## CPU에서 한 실험 재계산

Python 3.12.15가 기록된 환경입니다. 아래 D450 검증에는 외부 Python 패키지가 필요 없습니다.

~~~bash
python3 -m venv .venv
.venv/bin/python -I -B scripts/doctor.py
.venv/bin/python -I -B scripts/verify.py
.venv/bin/python -I -B scripts/reproduce.py d450 --out output/d450.json
~~~

회피 성공·실패 분모, 세 짝 비교, 정확 검정, 조건부 CP 및 보조 Newcombe 구간을 저장 결과와 대조합니다. 기존 출력 파일은 덮어쓰지 않습니다.

D452 등록 통계와 전체 지원 그래프:

~~~bash
.venv/bin/python -m pip install -r requirements-analysis.txt
.venv/bin/python -I -B scripts/reproduce.py all --out output/all.json
.venv/bin/python -I -B scripts/plot_results.py
.venv/bin/python -I -B -m unittest discover -s tests -v
~~~

여기서 all은 **구현·검증된 D450/D452 재집계 전부**를 뜻합니다. 모든 과거 신경·로봇 실험을 재실행한다는 뜻이 아닙니다. 다른 기록은 명시된 재현 수준과 보류 사유를 확인해야 합니다.

## 웹사이트 실행

~~~bash
python3 scripts/build_site.py
python3 scripts/preview_site.py
~~~

브라우저에서 **http://127.0.0.1:8767/connectome-looming-alarm/** 를 엽니다. 실험 검색, 같은 에피소드 비교, 통계·출처·재현 안내를 제공합니다. 기존 물리 시뮬레이션 녹화 110편과 D450의 32개 동일 에피소드에 대한 세 조건의 기록 궤적이 있습니다. 궤적 시각화는 새 물리 시뮬레이터 영상으로 소개하지 않습니다.

**인터랙티브 실험실.** 어느 호스트에서나 기본 화면인 **로봇 회피**에서 현재 구성(GF 경보 → R0clip G1 정책, 6 m, 초속 10 m)으로 미리 계산한 실제 실행 15개를 볼 수 있습니다. 공의 방향과 조준점을 고르면 기록된 G1 뼈대가 피하거나 맞는 장면이 재생됩니다. 각 조건을 한 번씩 돌린 탐색용 실행이며 D450/D452에 포함되지 않습니다. 사이트 위쪽 버튼으로 전체 화면을 한국어로 바꿀 수 있습니다. 여덟 번째 화면 `#lab`에서 3D로 공을 배치하고 발사하면, 본인 컴퓨터에서 실제 폐루프(Isaac Lab 물리, 연구 GF/TTC 작업자, R0clip G1 정책)가 돕니다. 실행 명령은 `python3 lab/backend/lab_server.py`입니다. 발사할 때마다 탐색적 실행으로 표시되며 D450/D452 결과와 섞이지 않습니다. 정적 호스트를 포함한 어디서나 **기록 재생** 모드로 D450 공 256개와 D452 거울쌍 96개의 단계별 보관 기록을 G0/G1sym/TTC 세 조건으로 재생할 수 있습니다. 새로 계산하지 않으며, 기록에 없는 조건은 다른 공으로 대체하지 않고 거부합니다. 원격 GPU 계산은 설계만 했고 배포하지 않았습니다. [lab/README.md](lab/README.md), [lab/PAGES_FEASIBILITY.md](lab/PAGES_FEASIBILITY.md), [lab/REMOTE_GPU_DESIGN.md](lab/REMOTE_GPU_DESIGN.md)를 보십시오.

## 전수 목록과 검증 기록

[목록](experiments/manifest.json)은 19개 저장 계열의 결과 기록 441개를 포함합니다. 독립 실험 441회로 세지 않습니다. [보고서 목록](experiments/report-inventory.json)은 초기 P1~P4 기록 62개를 포함한 JSON/CSV 1,554개를 보존합니다. 성공·실패·정정 전 분석을 삭제하지 않습니다.

[논문 숫자 연결 988개](reference/paper/numbers.csv), [실제 재계산 결과](validation/reproduction.json), [원본/공개본 해시 대응](provenance/export-map.json), [보안·라이선스 검사](docs/SECURITY_LICENSE_REVIEW.md)를 제공합니다.

| 수준 | 실제 상태 |
|---|---|
| L1 결과 확인 | PASS: 해시·논문 숫자 연결 범위 |
| L2 원자료 재집계 | 전체적으로 PARTIAL: 명시한 D450/D452 통계는 일치, 다른 분석은 전부 재실행하지 않음 |
| L3 신경 모델 | NOT TESTED: 코드 제공, 그래프·주석 데이터 별도 확보 필요 |
| L4 로봇 폐루프 | BLOCKED: 정책·자산·시뮬레이터 별도 필요, GPU 실행하지 않음 |

[외부 자산](docs/EXTERNAL_ASSETS.md)의 접근 절차·권리 제한을 확인하십시오. 원래 정책 체크포인트, 주석 유래 그래프 표, 시뮬레이터 자산은 포함하지 않습니다. reference 코드는 경로를 가린 역사적 스냅숏이며, 모든 과거 실행기가 즉시 실행된다고 보장하지 않습니다.

[확실] 코드 MIT, 연구 결과·그림·영상 CC BY-NC 4.0. 제3자 권리는 [NOTICE](NOTICE)를 따릅니다. 공개 사이트에서 기존 실험 기록과 재현 명령을 제공합니다. 원고 PDF는 별도 배포 대상입니다. 새 독립 과학 실험도 수행하지 않았습니다.

[확실] 원본 수치 NPZ 66개(106.1 MB)도 data/recorded_npz/에 바이트 동일하게 포함했습니다. `python -I -B scripts/verify_raw.py --out output/raw-hit-check.json`으로 2,112행 전체를 직접 대조할 수 있습니다. 로봇 자산·정책 가중치는 포함하지 않습니다.

[확실] 전체 공개본 무결성은 저장소 루트에서 `sha256sum --check --strict SHA256SUMS`로 검사한다. [파일별 해시](SHA256SUMS)와 [2026-11-29 재검증 기록](validation/resume-20261129.json)을 제공하며, CPU·Pages 작업은 해시·전체 공개 Git 이력·산출물 링크 검사 통과를 요구한다.
