"""[확실] Korean dictionary for the website language switch (web/i18n.js → web/i18n-ko.json).

Keys are the English units exactly as the site renders them (normalised innerHTML, see web/i18n.js). PATTERNS cover
strings that contain run-specific numbers. Identifiers, file names, hashes and numbers are never translated, and
archived record fields (experiment purposes written in the original research notes) are shown as archived.

    python3 scripts/build_i18n.py                       # write web/i18n-ko.json
    python3 scripts/build_i18n.py --coverage strings.json   # report rendered units without a translation
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "i18n-ko.json"

U: dict[str, str] = {
    # ---------------------------------------------------------------- shell
    "Skip to content": "본문으로 건너뛰기",
    '<span class="mark">◉</span> LOOMING ALARM <small>RESEARCH ATLAS</small>': '<span class="mark">◉</span> 접근 경보 <small>연구 아틀라스</small>',
    "Home": "홈", "Experiments": "실험", "Compare": "비교", "Results": "결과", "Reproduce": "재현",
    "Data &amp; Code": "데이터·코드", "Limitations": "한계", "Interactive Lab": "인터랙티브 실험실",
    "Main navigation": "주 메뉴",
    '<span class="dot"></span> FROZEN RESEARCH SNAPSHOT <code>53c833f</code><span>Simulation evidence · no real-robot validation</span>':
        '<span class="dot"></span> 고정된 연구 스냅숏 <code>53c833f</code><span>시뮬레이션 근거 · 실제 로봇 검증 없음</span>',
    "Connectome-derived looming alarm · research artifact": "커넥톰 유래 접근 경보 · 연구 산출물",
    'Source-linked evidence. Failures retained. <a href="docs/PUBLICATION_CHECKLIST.md">Publication checklist</a>':
        '근거마다 출처를 연결했습니다. 실패도 남겨 두었습니다. <a href="docs/PUBLICATION_CHECKLIST.md">공개 점검표</a>',
    "Connectome-derived looming alarm · Research atlas": "커넥톰 유래 접근 경보 · 연구 아틀라스",
    "Loading the research atlas…": "연구 아틀라스를 불러오는 중…",
    # ---------------------------------------------------------------- home
    "Drosophila connectome → Unitree G1 simulation": "초파리 커넥톰 → Unitree G1 시뮬레이션",
    "A fly-derived alarm.<br>A humanoid dodge.<br>Evidence you can inspect.": "초파리에서 온 경보.<br>휴머노이드의 회피.<br>직접 확인할 수 있는 근거.",
    "Explore a connectome-derived looming alarm in a humanoid dodging loop: alarm source, decoder symmetry, and the limits of a hemisphere-level input model.":
        "휴머노이드 회피 루프 안에서 커넥톰 유래 접근 경보를 살펴봅니다. 경보 출처, 해독기 대칭성, 반구 단위 입력 모델의 한계를 다룹니다.",
    "Pre-registered comparisons": "사전 등록된 비교", "Negative results retained": "음성 결과도 유지",
    "Explore the motion ↗": "움직임 보기 ↗", "Reproduce a result": "결과 재현하기",
    "Fixed readout <em>procedure</em> · development split · no real-robot safety claim": "판독 <em>절차</em> 고정 · 개발 분할 · 실제 로봇 안전성 주장 없음",
    "Recorded physics simulation": "기록된 물리 시뮬레이션", "avoid": "회피", "hit": "맞음",
    "GF alarm · controller v1": "GF 경보 · 제어기 v1",
    "Existing f3_d336_video_far_d7p4 recording. An illustrative scene, not the main statistical sample.": "기존 f3_d336_video_far_d7p4 녹화입니다. 예시 장면이며 주 통계 표본이 아닙니다.",
    "Open the execution record ↗": "실행 기록 열기 ↗",
    "archived result records · 19 families": "보관된 결과 기록 · 19개 계열",
    "complete report files, including early failures": "초기 실패를 포함한 전체 보고서 파일",
    "source-matched existing simulation videos": "출처가 대조된 기존 시뮬레이션 영상",
    "paper-number bindings checked": "논문 수치 연결 검사",
    "What the results support": "결과가 뒷받침하는 것",
    "The primary negative finding is part of the result. The decoder comparison and alarm-source swap answer different questions.":
        "1차 음성 결과도 결과의 일부입니다. 해독기 비교와 경보 출처 교환은 서로 다른 질문에 답합니다.",
    "D450 · primary": "D450 · 1차", "No detected G0–TTC difference": "G0–TTC 차이 검출 안 됨",
    "178/256 versus 169/256 avoided contact. Failure to detect a difference does not establish equivalence.":
        "접촉 회피 178/256 대 169/256. 차이를 검출하지 못했다고 동등성이 입증되지는 않습니다.",
    "Inspect paired counts →": "짝 비교 수 보기 →", "D450 · secondary": "D450 · 보조",
    "G1sym improves this comparison": "이 비교에서는 G1sym이 더 좋음",
    "The registered symmetric-decoder comparison is secondary. It is not evidence for an independent causal effect of wiring.":
        "등록된 대칭 해독기 비교는 보조 비교입니다. 배선의 독립적 인과 효과에 대한 근거가 아닙니다.",
    "Compare identical episodes →": "같은 에피소드 비교 →", "D452 · confirmation": "D452 · 확인",
    "A smaller observed side asymmetry": "관측된 좌우 비대칭이 더 작음", "96 mirror pairs": "거울 짝 96개",
    "Detector × side interactions are confirmed in this distribution. Body posture and environment index remain coupled to side.":
        "이 분포에서 감지기 × 방향 상호작용이 확인되었습니다. 몸 자세와 환경 번호는 여전히 방향과 묶여 있습니다.",
    "Read the scope →": "범위 읽기 →", "Follow the evidence chain": "근거 사슬 따라가기",
    "Recorded episode → reaggregation command → result table → paper number. Hashes preserve the connection to the frozen source snapshot.":
        "기록된 에피소드 → 재집계 명령 → 결과 표 → 논문 수치. 해시가 고정된 원본 스냅숏과의 연결을 보존합니다.",
    "recomputed from episode rows": "에피소드 행에서 다시 계산", "D450 · Avoidance": "D450 · 회피",
    "G0 versus TTC: registered primary, p = 0.42616. G1sym: registered secondary. Exact per-arm CP 95% intervals; 256 paired trajectories in a fixed distribution.":
        "G0 대 TTC: 등록 1차, p = 0.42616. G1sym: 등록 보조. 조건별 정확 CP 95% 구간, 고정 분포에서 짝지은 궤적 256개.",
    "Download PNG": "PNG 내려받기", "D452 · Left and right": "D452 · 왼쪽과 오른쪽",
    "96 mirrored pairs. Side, environment index and asymmetric pose remain confounded. No real robot tested.":
        "거울 짝 96개. 방향, 환경 번호, 비대칭 자세는 여전히 섞여 있습니다. 실제 로봇은 시험하지 않았습니다.",
    "D450 · Avoidance: G0 versus TTC: registered primary, p = 0.42616. G1sym: registered secondary. Exact per-arm CP 95% intervals; 256 paired trajectories in a fixed distribution.":
        "D450 · 회피: G0 대 TTC: 등록 1차, p = 0.42616. G1sym: 등록 보조. 조건별 정확 CP 95% 구간, 고정 분포에서 짝지은 궤적 256개.",
    "D452 · Left and right: 96 mirrored pairs. Side, environment index and asymmetric pose remain confounded. No real robot tested.":
        "D452 · 왼쪽과 오른쪽: 거울 짝 96개. 방향, 환경 번호, 비대칭 자세는 여전히 섞여 있습니다. 실제 로봇은 시험하지 않았습니다.",
    "See the robot dodge ↗": "로봇 회피 보기 ↗", "Explore the motion": "움직임 보기",
    "Latest setup · precomputed real runs": "최신 구성 · 미리 계산한 실제 실행",
    "GF alarm → R0clip standing policy → G1 dodge": "GF 경보 → R0clip 서기 정책 → G1 회피",
    "The current D450 configuration (6 m, 10 m/s), run in advance on the authors' machine for 15 launch directions. Exploratory runs, not part of the D450/D452 results. The figure is drawn from recorded simulator body positions.":
        "현재 D450 구성(6 m 거리, 초속 10 m)을 발사 조건 15가지로 연구자 컴퓨터에서 미리 돌렸습니다. 탐색용 실행이며 D450/D452 결과에 들어가지 않습니다. 그림은 시뮬레이터가 기록한 몸 부위 위치로 그렸습니다.",
    "Open the robot dodge ↗": "로봇 회피 열기 ↗",
    "Unitree G1 skeleton dodging a ball, drawn from simulator body positions of a precomputed real run": "미리 계산한 실제 실행에서 시뮬레이터가 기록한 몸 부위 위치로 그린, 공을 피하는 Unitree G1 뼈대",
    '<strong>First study, v1 controller.</strong> These clips come from the first study, before the R0clip standing policy used in D450/D452. The current setup is shown in <a href="#lab/gallery">Interactive Lab · Robot dodge</a>.':
        '<strong>첫 연구, v1 제어기.</strong> 이 영상들은 D450/D452에서 쓴 R0clip 서기 정책 이전, 첫 연구의 녹화입니다. 현재 구성은 <a href="#lab/gallery">인터랙티브 실험실 · 로봇 회피</a>에서 볼 수 있습니다.',
    # ---------------------------------------------------------------- experiments
    "Complete evidence catalogue": "전체 근거 목록", "Experiments, diagnostics &amp; corrections": "실험, 진단, 정정",
    "Browse every tracked result record. These are records, not 441 independent experiments. The additional report inventory retains early P1–P4 work, failures, versions and diagnostic runs.":
        "추적 중인 결과 기록을 모두 볼 수 있습니다. 이것은 기록이며 독립 실험 441개가 아닙니다. 추가 보고서 목록에는 초기 P1–P4 작업, 실패, 판본, 진단 실행이 남아 있습니다.",
    "All research families": "모든 연구 계열",
    "e0 · LC4 / LPLC2 input and looming detection": "e0 · LC4 / LPLC2 입력과 접근 감지",
    "f1 · Early robot dodging and controller limits": "f1 · 초기 로봇 회피와 제어기 한계",
    "f1_ctrl · Controller operating-point checks": "f1_ctrl · 제어기 작동점 점검",
    "f2 · FlyWire circuit extraction": "f2 · FlyWire 회로 추출",
    "f3_closed_loop · First-study recording timelines": "f3_closed_loop · 첫 연구 녹화 시계열",
    "f3_design · Closed-loop design and latency diagnostics": "f3_design · 폐루프 설계와 지연 진단",
    "f3_detect · Alarm readout calibration and decoding": "f3_detect · 경보 판독 보정과 해독",
    "f3_gate · Policy gates and negative controls": "f3_gate · 정책 관문과 음성 대조",
    "f3_loop · Surrogate-signal experiments": "f3_loop · 대리 신호 실험",
    "f3_main · First study: learned upper controller": "f3_main · 첫 연구: 학습된 상위 제어기",
    "f3_record · First-study recording runs": "f3_record · 첫 연구 녹화 실행",
    "f3_sanity · Training and reward diagnostics": "f3_sanity · 학습과 보상 진단",
    "f3_spec · Input, hemisphere and wiring probes": "f3_spec · 입력, 반구, 배선 탐색",
    "f3_stage2 · Second-stage training comparisons": "f3_stage2 · 2단계 학습 비교",
    "f3_sweep_kl · Loss-weight sweeps": "f3_sweep_kl · 손실 가중치 탐색",
    "f3_v2 · Fixed rule, wiring and calibration comparisons": "f3_v2 · 고정 규칙, 배선, 보정 비교",
    "f3_v2_frames · Wiring recording timelines": "f3_v2_frames · 배선 녹화 시계열",
    "f4 · Standing policy, D450 and D452": "f4 · 서기 정책, D450과 D452",
    "p0 · Factorial, input-sharing and validation analyses": "p0 · 요인 설계, 입력 공유, 검증 분석",
    "LC4 / LPLC2 input and looming detection": "LC4 / LPLC2 입력과 접근 감지",
    "Early robot dodging and controller limits": "초기 로봇 회피와 제어기 한계",
    "Controller operating-point checks": "제어기 작동점 점검", "FlyWire circuit extraction": "FlyWire 회로 추출",
    "First-study recording timelines": "첫 연구 녹화 시계열", "Closed-loop design and latency diagnostics": "폐루프 설계와 지연 진단",
    "Alarm readout calibration and decoding": "경보 판독 보정과 해독", "Policy gates and negative controls": "정책 관문과 음성 대조",
    "Surrogate-signal experiments": "대리 신호 실험", "First study: learned upper controller": "첫 연구: 학습된 상위 제어기",
    "First-study recording runs": "첫 연구 녹화 실행", "Training and reward diagnostics": "학습과 보상 진단",
    "Input, hemisphere and wiring probes": "입력, 반구, 배선 탐색", "Second-stage training comparisons": "2단계 학습 비교",
    "Loss-weight sweeps": "손실 가중치 탐색", "Fixed rule, wiring and calibration comparisons": "고정 규칙, 배선, 보정 비교",
    "Wiring recording timelines": "배선 녹화 시계열", "Standing policy, D450 and D452": "서기 정책, D450과 D452",
    "Factorial, input-sharing and validation analyses": "요인 설계, 입력 공유, 검증 분석",
    "441 tracked result records": "추적 결과 기록 441개", "1,554 complete report files": "전체 보고서 파일 1,554개",
    "Record": "기록", "Research family": "연구 계열", "Paper bindings": "논문 수치 연결", "Reproduction L1 / L2 / L3 / L4": "재현 L1 / L2 / L3 / L4",
    "Report": "보고서", "Stage / registration": "단계 / 등록", "Available artifact": "있는 산출물",
    "archived experiment/analysis result": "보관된 실험·분석 결과", "diagnostic or static validation (see source)": "진단 또는 정적 검증 (출처 참조)",
    "recording evidence": "녹화 근거", "Not specified in archived provenance": "보관된 출처 정보에 명시되지 않음",
    "PASS": "통과", "BLOCKED": "막힘", "NOT TESTED": "시험 안 함", "PARTIAL": "부분",
    "← Previous": "← 이전", "Next →": "다음 →", "Close": "닫기",
    'L1 = integrity and numeric bindings; L2 = raw-data reaggregation; L3 = neural rerun; L4 = full closed loop. Statuses apply only to the documented scope. <a href="experiments/manifest.json">Download machine-readable manifest</a>':
        'L1 = 무결성과 수치 연결, L2 = 원자료 재집계, L3 = 신경 모델 재실행, L4 = 전체 폐루프. 상태는 문서에 적힌 범위에만 적용됩니다. <a href="experiments/manifest.json">기계 판독용 목록 내려받기</a>',
    "Search experiments": "실험 검색", "Search D450, wiring, share_49…": "D450, wiring, share_49 검색…",
    "Filter experiment family": "실험 계열 거르기", "Inventory selection": "목록 선택",
    "Result": "결과", "Execution / analysis code": "실행·분석 코드", "Inputs": "입력", "Model / controller": "모델 / 제어기",
    "Resources": "자원", "Recorded provenance": "기록된 출처 정보",
    "No exact entrypoint in archived provenance. See the script inventory; no command has been invented.":
        "보관된 출처 정보에 정확한 진입점이 없습니다. 스크립트 목록을 보십시오. 명령을 지어내지 않았습니다.",
    "Recorded model, controller, environment and resources": "기록된 모델, 제어기, 환경, 자원",
    "Read archived setup/run/calibration fields; not inferred from filename.": "보관된 설정·실행·보정 필드를 읽었습니다. 파일 이름에서 추론하지 않았습니다.",
    "Release SHA256 and available paper-number bindings verified by scripts/verify.py; not a scientific validity verdict.":
        "공개 SHA256과 확인 가능한 논문 수치 연결을 scripts/verify.py로 검증했습니다. 과학적 타당성 판정은 아닙니다.",
    "No validated public raw-data reaggregation adapter for this record.": "이 기록에는 검증된 공개 원자료 재집계 어댑터가 없습니다.",
    "Not run; graph tables/annotations must be obtained under upstream terms.": "실행 안 함. 그래프 표와 주석은 원 제공처 조건에 따라 따로 받아야 합니다.",
    "Not run; simulator, robot assets and exact controller checkpoints required. Checkpoint redistribution unresolved.":
        "실행 안 함. 시뮬레이터, 로봇 자산, 정확한 제어기 체크포인트가 필요합니다. 체크포인트 재배포 문제는 해결되지 않았습니다.",
    "Historical records retain original claims and defects; current interpretation is in Limitations. No new neural or robot run was performed for this release. Hash verification is not scientific replication.":
        "과거 기록은 당시 주장과 결함을 그대로 담고 있습니다. 현재 해석은 '한계'에 있습니다. 이번 공개를 위해 새 신경·로봇 실행은 하지 않았습니다. 해시 검증은 과학적 재현이 아닙니다.",
    "SHA256 verified; historical report": "SHA256 검증됨 · 과거 보고서",
    # ---------------------------------------------------------------- compare
    "Recorded motion and state": "기록된 움직임과 상태", "Compare the same episode": "같은 에피소드 비교",
    "Explore the recorded G0, G1sym and TTC trajectories side by side, then inspect existing physics-simulator videos. No new simulation was run.":
        "기록된 G0, G1sym, TTC 궤적을 나란히 보고, 기존 물리 시뮬레이터 영상을 확인합니다. 새 시뮬레이션은 돌리지 않았습니다.",
    "<strong>Recorded-state trajectory view.</strong> The markers below show saved robot-root and ball positions, not a rendered body or a fresh physics run. All 32 block-0 ball trajectories are included for all three arms, sampled at 20 ms.":
        "<strong>기록된 상태의 궤적 보기.</strong> 아래 표식은 저장된 로봇 중심과 공의 위치입니다. 렌더링한 몸이나 새 물리 실행이 아닙니다. 블록 0의 공 궤적 32개를 세 조건 모두 20 ms 간격으로 담았습니다.",
    "D450 matched episode": "D450 짝 에피소드", "Play": "재생", "Pause": "일시정지",
    'Source: <a class="source" href="data/d450-trajectories.json">Recorded trajectories and original NPZ SHA256</a><a class="source" href="data/d450_episodes.csv">All D450 episode outcomes (CSV)</a>':
        '출처: <a class="source" href="data/d450-trajectories.json">기록된 궤적과 원본 NPZ SHA256</a><a class="source" href="data/d450_episodes.csv">D450 전체 에피소드 결과 (CSV)</a>',
    "Top view: world x/y relative to the initial robot root, same scale in all arms. The parked ball is hidden when outside the plotted region. Lines below each panel show the recorded readout score and lateral command. Outcome labels come from the entire episode.":
        "위에서 본 모습: 처음 로봇 중심을 기준으로 한 x/y이며 세 조건의 축척이 같습니다. 대기 중인 공은 그림 범위 밖이면 숨깁니다. 각 칸 아래 선은 기록된 판독 점수와 옆 방향 명령입니다. 결과 표시는 에피소드 전체에서 정했습니다.",
    "Existing simulator recordings": "기존 시뮬레이터 녹화",
    "All 110 original-speed D336/D341 clips, including contact failures. Conditions were selected after earlier results; scenes followed a registered rule.":
        "원래 속도의 D336/D341 영상 110편 전부이며 접촉 실패도 포함합니다. 조건은 앞선 결과를 본 뒤 골랐고, 장면은 등록된 규칙을 따랐습니다.",
    "Play both from start": "둘 다 처음부터 재생", "Execution record": "실행 기록", "Neural / command timeline": "신경·명령 시계열",
    "Download recording": "녹화 내려받기", "Browse every recording (110)": "녹화 전체 보기 (110)", "Run / condition": "실행 / 조건",
    "Outcome": "결과", "Source": "출처", "Video": "영상", "Timeline": "시계열",
    "Three matched recorded trajectories and their measured alarm/control signals": "짝지은 기록 궤적 세 개와 측정된 경보·제어 신호",
    "Recorded frame": "기록 프레임", "Select a matched recording": "짝지은 녹화 고르기",
    "circuit_gf recording, avoid": "circuit_gf 녹화, 회피", "circuit_gf recording, hit": "circuit_gf 녹화, 맞음",
    "engineered recording, avoid": "engineered 녹화, 회피", "engineered recording, hit": "engineered 녹화, 맞음",
    "AVOIDED CONTACT": "접촉 회피", "CONTACT RECORDED": "접촉 기록됨", "x →  / y ↑  · grid 1 m": "x →  / y ↑  · 격자 1 m",
    # ---------------------------------------------------------------- results
    "Numbers with provenance": "출처가 있는 수치", "Results &amp; uncertainty": "결과와 불확실성",
    "Nine reproducible or source-linked views. Blue and teal distinguish study conditions; the inference label identifies primary, secondary or descriptive evidence.":
        "재현 가능하거나 출처가 연결된 그림 아홉 개입니다. 파랑과 청록은 연구 조건을 구분하고, 추론 표시는 1차·보조·기술 근거를 나타냅니다.",
    "D450 G0–TTC is the registered primary negative result. G1sym is secondary. The 2 × 2 source swap does not isolate timing; wiring contrasts also change input statistics and refitted decoders.":
        "D450 G0–TTC는 등록된 1차 음성 결과입니다. G1sym은 보조입니다. 2 × 2 출처 교환은 시점만 따로 떼어 내지 못하고, 배선 비교는 입력 통계와 다시 맞춘 해독기도 함께 바꿉니다.",
    "Success and failure counts": "성공과 실패 수",
    "No failures removed. Avoidance is absence of recorded ball contact, not a general safety claim.": "실패를 하나도 빼지 않았습니다. 회피는 기록된 공 접촉이 없다는 뜻이며 일반적인 안전성 주장이 아닙니다.",
    "recomputed conditional CP intervals": "다시 계산한 조건부 CP 구간", "D450 · Paired differences": "D450 · 짝 차이",
    "Intervals are conditional on the observed discordant-pair count, not unconditional population risk-difference intervals. Cluster dependence remains.":
        "구간은 관측된 불일치 짝 수에 조건부입니다. 무조건적인 모집단 위험 차이 구간이 아닙니다. 군집 의존성은 남아 있습니다.",
    "recomputed histogram, descriptive": "다시 계산한 히스토그램, 기술 통계", "Alarm lead distributions": "경보 여유 시간 분포",
    "Available recorded command lead values; missing lead values are not silently assigned zero. Timing was not independently randomised.":
        "기록된 명령 여유 시간 값만 썼습니다. 빠진 값을 몰래 0으로 채우지 않았습니다. 시점은 독립적으로 무작위화되지 않았습니다.",
    "recomputed registered statistics": "다시 계산한 등록 통계", "D452 · Interactions": "D452 · 상호작용",
    "Mirror-pair t intervals shown. Registered studentized sign flips use 200,000 draws and Holm(2); block sensitivity has only six units.":
        "거울 짝 t 구간을 표시했습니다. 등록된 스튜던트화 부호 뒤집기는 200,000회 추출과 Holm(2)를 씁니다. 블록 민감도 분석의 단위는 여섯 개뿐입니다.",
    "archived aggregate, not newly reaggregated": "보관된 집계, 새로 재집계하지 않음", "Alarm / direction 2 × 2": "경보 / 방향 2 × 2",
    "Archived cell means, not pooled episode rates. Parent calibration retained in source swaps. This is not a pure alarm-onset intervention.":
        "보관된 칸 평균이며 합친 에피소드 비율이 아닙니다. 출처 교환에서도 원래 보정을 유지했습니다. 순수한 경보 시점 개입이 아닙니다.",
    "archived aggregates; no independent wiring effect": "보관된 집계 · 배선의 독립 효과 없음", "Wiring contrasts and readout dependence": "배선 비교와 판독 의존성",
    "Archived cell-mean 95% intervals, not multiplicity-adjusted family verdicts. Wiring, input statistics and refitted decoders vary together. False-alarm/decoder quality qualifications remain in source files.":
        "보관된 칸 평균의 95% 구간이며 다중성 보정을 한 계열 판정이 아닙니다. 배선, 입력 통계, 다시 맞춘 해독기가 함께 바뀝니다. 오경보와 해독기 품질에 관한 단서는 원본 파일에 있습니다.",
    "existing recording timeline": "기존 녹화 시계열", "Recorded neural and command signals": "기록된 신경·명령 신호",
    "First available GF hit recording in the media index. Example only; original 50 Hz timeline. Action is the recorded control variable, not an inferred force. Missing output keys are unavailable in other records. Here both GF channels are present.":
        "영상 목록에서 처음 나오는 GF 맞음 녹화입니다. 예시일 뿐이며 원래 50 Hz 시계열입니다. 행동은 기록된 제어 변수이며 추정한 힘이 아닙니다. 빠진 출력 키는 다른 기록에도 없습니다. 여기에는 GF 두 채널이 모두 있습니다.",
    "All 988 frozen paper-number bindings": "고정된 논문 수치 연결 988개 전체", "Graph inputs, units and reproduction commands": "그래프 입력, 단위, 재현 명령",
    "All 17 frozen paper figures": "고정된 논문 그림 17개 전체",
    "Archived figures preserve earlier stages and negative results. Figure 9 shows the earlier two-realisation hemisphere subset; the new wiring panel above includes all five primary realisations. Historical figure wording is read with the current limitations.":
        "보관된 그림은 이전 단계와 음성 결과를 보존합니다. 그림 9는 예전의 두 실현 반구 부분집합을 보여 주고, 위의 새 배선 그림은 1차 실현 다섯 개를 모두 담습니다. 과거 그림의 문구는 현재 한계와 함께 읽어야 합니다.",
    "Original figure inputs and caption": "원래 그림 입력과 설명",
    "Signal path from visual stimulus to the robot controller": "시각 자극에서 로봇 제어기까지의 신호 경로",
    "Extracted circuit structure and cell groups": "추출된 회로 구조와 세포 집단", "E0 looming detection ROC by method": "방법별 E0 접근 감지 ROC",
    "Initial robot movement speed by controller setting": "제어기 설정별 로봇 초기 이동 속도", "Detector comparisons across alarm conditions": "경보 조건별 감지기 비교",
    "Learning curves for the controller training runs": "제어기 학습 실행의 학습 곡선", "Robot body limit sweep across commanded speeds": "명령 속도별 로봇 몸 한계 탐색",
    "Effect of launch distance on avoidance measurements": "발사 거리가 회피 측정에 미치는 영향",
    "Historical wiring contrast with two hemisphere realisations": "두 반구 실현을 쓴 과거 배선 비교",
    "First-study avoidance results with the v1 controller": "v1 제어기의 첫 연구 회피 결과", "Surrogate and closed-loop detector comparison": "대리 신호와 폐루프 감지기 비교",
    "Representative v1 episode with alarm score, bearing and lateral command": "경보 점수, 방향, 옆 방향 명령을 보여 주는 대표 v1 에피소드",
    "P4 negative test results": "P4 음성 시험 결과", "Frames from a recorded circuit episode": "기록된 회로 에피소드의 프레임",
    "Frames from a recorded engineered detector episode": "기록된 공학적 감지기 에피소드의 프레임",
    "P0 alarm and direction intervention axes": "P0 경보와 방향 개입 축", "P0.5 alarm-source by direction-source comparison": "P0.5 경보 출처 × 방향 출처 비교",
    # ---------------------------------------------------------------- reproduce
    "Four distinct reproducibility levels": "서로 다른 재현 수준 네 가지", "Verify first. Reaggregate next.": "먼저 검증하고, 그다음 재집계합니다.",
    "The CPU path runs without a simulator. Neural and closed-loop reruns need separately obtained inputs and assets and have not been executed for this release.":
        "CPU 경로는 시뮬레이터 없이 돕니다. 신경·폐루프 재실행에는 따로 구해야 하는 입력과 자산이 필요하며, 이번 공개를 위해 실행하지 않았습니다.",
    "01 / quick start · Python 3.12": "01 / 빠른 시작 · Python 3.12", "Reproduce the D450 comparison": "D450 비교 재현",
    "No third-party Python package is needed for this command. An existing output is never overwritten. Expected: G0 178/256, TTC 169/256, G1sym 231/256; primary p = 0.4261600154669939.":
        "이 명령에는 외부 Python 패키지가 필요 없습니다. 기존 출력은 덮어쓰지 않습니다. 기대값: G0 178/256, TTC 169/256, G1sym 231/256, 1차 p = 0.4261600154669939.",
    "02 / full CPU statistics": "02 / 전체 CPU 통계", "Recalculate supported registered tests": "지원되는 등록 검정 다시 계산",
    "D452 includes 200,000 registered sign flips, Holm correction, bootstrap and cluster sensitivity. This is statistical reanalysis of stored episodes, not a neural or robot experiment.":
        "D452에는 등록된 부호 뒤집기 200,000회, Holm 보정, 부트스트랩, 군집 민감도가 들어 있습니다. 저장된 에피소드의 통계 재분석이며 신경·로봇 실험이 아닙니다.",
    "What each level means here": "여기서 각 수준의 뜻", "Status and precise scope": "상태와 정확한 범위",
    "L1 · Existing-result verification": "L1 · 기존 결과 검증",
    "PASS for archived checksums and 988 paper-number bindings. Does not certify all historical claims.": "보관된 체크섬과 논문 수치 연결 988개는 통과. 과거 주장 전부를 보증하지는 않습니다.",
    "L2 · Raw-data reaggregation": "L2 · 원자료 재집계",
    "PARTIAL overall. D450/D452 specified endpoint and registered-test outputs match; mechanism analyses and other records are retained but not all re-executed.":
        "전체로는 부분 통과. D450/D452의 지정 지표와 등록 검정 출력은 일치합니다. 기전 분석과 다른 기록은 남아 있지만 모두 다시 실행하지는 않았습니다.",
    "L3 · Neural-model rerun": "L3 · 신경 모델 재실행",
    "NOT TESTED. Source provided; obtain graph inputs and resolve annotation terms. No neural simulation run here.": "시험 안 함. 소스는 제공합니다. 그래프 입력을 받고 주석 이용 조건을 해결해야 합니다. 여기서 신경 시뮬레이션은 돌리지 않았습니다.",
    "L4 · Full robot closed loop": "L4 · 로봇 전체 폐루프",
    "BLOCKED for a turnkey public rerun: exact controller checkpoints and simulator/assets must be obtained separately. GPU execution not attempted.":
        "공개 상태 그대로 재실행하기는 막혀 있습니다. 정확한 제어기 체크포인트와 시뮬레이터·자산을 따로 구해야 합니다. GPU 실행은 시도하지 않았습니다.",
    "English README": "영문 README", "Inputs, versions &amp; commands": "입력, 판본, 명령", "External assets and licensing": "외부 자산과 이용 허락",
    # ---------------------------------------------------------------- data
    "Inspect and download": "확인과 내려받기", "Data, code &amp; research lineage": "데이터, 코드, 연구 계보",
    "The public snapshot links each research artifact to its recorded source. Original commit hashes identify the source evidence.":
        "공개 스냅숏은 연구 산출물마다 기록된 출처를 연결합니다. 원래 커밋 해시가 근거의 출처를 가리킵니다.",
    "Evidence": "근거", "Experiment and result manifest": "실험과 결과 목록", "All 1,554 archived reports and checksums": "보관된 보고서 1,554개 전체와 체크섬",
    "D450: all 1,536 ball / no-ball episode rows": "D450: 공 있음·없음 에피소드 행 1,536개 전체", "D452: all 576 ball episode rows": "D452: 공 에피소드 행 576개 전체",
    "D450: 96 recorded traces across 32 matched episodes": "D450: 짝 에피소드 32개의 기록 궤적 96개",
    "66 public raw NPZ recordings: paths, hashes and outcome verification": "공개 원본 NPZ 기록 66개: 경로, 해시, 결과 검증",
    "110 recorded videos with source and pairing evidence": "출처와 짝 근거가 있는 녹화 영상 110편",
    "Code &amp; provenance": "코드와 출처", "Reaggregate registered statistics": "등록 통계 재집계", "Verify hashes and paper values": "해시와 논문 수치 검증",
    "Regenerate the charts": "그래프 다시 만들기", "Original → release SHA256 and transformations": "원본 → 공개본 SHA256과 변환",
    "Frozen original tracked-file hashes": "고정된 원본 추적 파일 해시", "Actual CPU reaggregation result": "실제 CPU 재집계 결과",
    "Complete release file checksums": "공개 파일 전체 체크섬", "Latest local verification record": "최근 로컬 검증 기록",
    "Security and license review": "보안·이용 허락 검토", "Download all 66 original numeric NPZ recordings": "원본 수치 NPZ 기록 66개 전체 내려받기",
    '<a href="https://github.com/Dan22dongwon/connectome-looming-alarm">GitHub repository</a> · <a href="https://github.com/Dan22dongwon/connectome-looming-alarm/releases/tag/v1.0.0">Reviewed snapshot and checksums</a>. Manuscript PDFs, FlyWire annotation-derived graph tables, simulator/robot asset binaries and policy checkpoints are outside this release.':
        '<a href="https://github.com/Dan22dongwon/connectome-looming-alarm">GitHub 저장소</a> · <a href="https://github.com/Dan22dongwon/connectome-looming-alarm/releases/tag/v1.0.0">검토된 스냅숏과 체크섬</a>. 원고 PDF, FlyWire 주석에서 만든 그래프 표, 시뮬레이터·로봇 자산 바이너리, 정책 체크포인트는 이번 공개에 들어 있지 않습니다.',
    "Browse all source-linked records": "출처가 연결된 기록 전체 보기",
    "Each record links to the archived result, exact entrypoints when provenance identifies them, and paper-number references. Additional report downloads are deterministic gzip files; decompress with Python or gzip.":
        "기록마다 보관된 결과, 출처 정보가 가리키는 경우 정확한 진입점, 논문 수치 참조를 연결합니다. 추가 보고서 내려받기는 결정적 gzip 파일이며 Python이나 gzip으로 풀 수 있습니다.",
    "Open the complete catalogue": "전체 목록 열기",
    # ---------------------------------------------------------------- limitations
    "Interpretation is part of the artifact": "해석도 산출물의 일부입니다", "Limits, failures &amp; corrections": "한계, 실패, 정정",
    "The archive preserves observations, including failed stages and superseded analyses. Historical wording is not silently promoted into a current conclusion.":
        "보관 자료는 실패한 단계와 대체된 분석을 포함한 관찰을 보존합니다. 과거 문구를 몰래 현재 결론으로 올리지 않습니다.",
    "Alarm source is a bundled intervention": "경보 출처 교환은 묶음 개입입니다",
    "D403 swaps the source of an alarm while keeping each parent calibration. Rule, threshold and onset change together. Its effect size is specific to the comparator, upper rule and body.":
        "D403은 각 원래 보정을 유지한 채 경보 출처를 바꿉니다. 규칙, 임계값, 시점이 함께 바뀝니다. 효과 크기는 비교 대상, 상위 규칙, 몸에 따라 다릅니다.",
    "The primary negative result stays visible": "1차 음성 결과를 감추지 않습니다",
    "D450 G0 versus TTC did not detect a difference. G1sym versus TTC is a registered secondary comparison, not a replacement primary endpoint.":
        "D450 G0 대 TTC에서 차이를 검출하지 못했습니다. G1sym 대 TTC는 등록된 보조 비교이며 1차 지표를 대신하지 않습니다.",
    "Wiring is not isolated": "배선 효과는 분리되지 않았습니다",
    "Wiring, input statistics and refitted decoder coefficients/standardisation/thresholds change together. The readout procedure is fixed, not the numerical decoder. Main hemisphere comparisons have five realisations; secondary comparisons have two.":
        "배선, 입력 통계, 다시 맞춘 해독기 계수·표준화·임계값이 함께 바뀝니다. 고정된 것은 판독 절차이며 수치 해독기가 아닙니다. 주 반구 비교의 실현은 다섯 개, 보조 비교는 두 개입니다.",
    "Marginal and joint laws differ": "주변 분포와 결합 분포는 다릅니다",
    "Within-group relabelling under the stated joint exchangeability and symmetry conditions can preserve a GF marginal law. Shared inputs also matter for the joint law. A changed weight multiset removes a sufficient guarantee; it does not prove output distributions differ.":
        "명시한 결합 교환 가능성과 대칭 조건 아래 집단 내 재배정은 GF 주변 분포를 보존할 수 있습니다. 결합 분포에는 공유 입력도 영향을 줍니다. 가중치 다중집합이 바뀌면 충분 보장이 사라질 뿐, 출력 분포가 다르다는 증명은 아닙니다.",
    "share_49: a historical classification corrected": "share_49: 과거 분류를 정정함",
    "The earlier preservation label was incorrect. D465 records that share_49 changes the weight multiset. Mean checks in D458/D463 are not proofs of distributional equality; the D465 signature check is static, not a neural rerun.":
        "예전의 '보존' 표시는 틀렸습니다. D465는 share_49가 가중치 다중집합을 바꾼다고 기록합니다. D458/D463의 평균 점검은 분포가 같다는 증명이 아니며, D465의 서명 검사는 정적 검사이지 신경 모델 재실행이 아닙니다.",
    "Simulation, dependence and generalisation": "시뮬레이션, 의존성, 일반화",
    "All evidence is simulated and from the development split. Mirrored trajectories do not separate side from environment index or asymmetric posture. Pair-level intervals do not remove block/type dependence. No general robot-superiority or real-world safety claim follows.":
        "모든 근거는 시뮬레이션이며 개발 분할에서 나왔습니다. 거울 궤적은 방향을 환경 번호나 비대칭 자세와 분리하지 못합니다. 짝 단위 구간이 블록·유형 의존성을 없애지는 않습니다. 로봇이 일반적으로 우월하다거나 현실에서 안전하다는 주장은 나오지 않습니다.",
    "Controller names are checked against execution": "제어기 이름은 실제 실행과 대조했습니다",
    "Both main studies use the same v1 checkpoint. v5 body-limit experiments and later R0clip standing-policy experiments are distinct. Old recording-folder labels are not reliable controller evidence.":
        "두 주 연구는 같은 v1 체크포인트를 씁니다. v5 몸 한계 실험과 뒤의 R0clip 서기 정책 실험은 별개입니다. 예전 녹화 폴더 이름은 제어기 근거로 믿을 수 없습니다.",
    "Missing recordings remain missing": "없는 녹화는 없는 채로 둡니다",
    "The 110 videos are existing D336/D341 recording runs, not D450/D452 recordings. D450 is visualised from saved state. Earlier overwritten gate clips and unrecorded P4 scenes cannot be reconstructed as authentic simulator video from the available artifacts.":
        "영상 110편은 기존 D336/D341 녹화 실행이며 D450/D452 녹화가 아닙니다. D450은 저장된 상태로 그렸습니다. 예전에 덮어쓴 관문 영상과 녹화하지 않은 P4 장면은 남은 자료로 진짜 시뮬레이터 영상처럼 되살릴 수 없습니다.",
    "share_49 correction evidence": "share_49 정정 근거", "Historical decision log (snapshot)": "과거 결정 기록 (스냅숏)", "Reproduction boundaries": "재현 범위",
    # ---------------------------------------------------------------- lab: header and tabs
    "Interactive Lab · exploratory": "인터랙티브 실험실 · 탐색용", "Launch a ball at the GF-to-G1 loop": "GF→G1 루프에 공 던지기",
    "Robot dodge": "로봇 회피", "15 precomputed real runs · works on any host": "미리 계산한 실제 실행 15개 · 어디서나 작동",
    "Recorded replay": "기록 재생", "registered D450 run · works on any host": "등록된 D450 실행 · 어디서나 작동",
    "Local real computation": "로컬 실제 계산", "needs the lab server on this machine": "이 컴퓨터에 실험실 서버 필요",
    "Remote real computation": "원격 실제 계산", "planned · not available": "계획 중 · 사용 불가",
    "Computation mode": "계산 방식",
    "3D view": "3D 보기", "3D launch editor": "3D 발사 편집기",
    "Drag to turn the view. Wheel or pinch zooms the page.": "끌어서 시점을 돌립니다. 휠이나 두 손가락으로 페이지를 확대합니다.",
    "Drag on the floor: press at the launch point, release toward the aim. Right-drag or Shift-drag orbits. Wheel zooms.":
        "바닥을 끌어서 설정합니다. 발사 지점에서 누르고 조준점 쪽에서 뗍니다. 오른쪽 끌기나 Shift 끌기로 시점을 돌리고, 휠로 확대합니다.",
    "Figures are recorded simulator body positions per condition, drawn as skeletons in the robot frame at launch (not mesh renders). The ball is the recorded PhysX ball.":
        "인형은 조건마다 시뮬레이터가 기록한 몸 부위 위치를 발사 시점의 로봇 좌표계에서 뼈대로 그린 것입니다(3D 모델 렌더링이 아님). 공은 기록된 PhysX 공입니다.",
    "Before a run, the robot is a placeholder marker. After a run, the figure is drawn from recorded simulator body positions (a skeleton, not a mesh render).":
        "실행 전에는 로봇 자리에 표식만 있습니다. 실행 뒤에는 시뮬레이터가 기록한 몸 부위 위치로 인형을 그립니다(뼈대이며 3D 모델 렌더링이 아님).",
    "Recorded replay: each condition is a neutral marker at the recorded robot root position, with a tick for its heading. Limb motion was not recorded, so none is drawn. Ball positions are the recorded PhysX ball.":
        "기록 재생: 조건마다 기록된 로봇 중심 위치에 중립 표식과 방향 눈금을 그립니다. 팔다리 움직임은 기록되지 않아 그리지 않습니다. 공 위치는 기록된 PhysX 공입니다.",
    "Launch": "발사", "Launch settings": "발사 설정",
    "Pick where the ball comes from and where it is aimed. Each choice opens one real run that was computed in advance (6 m, 10 m/s, launch at 1.2 s).":
        "공이 어디서 날아오고 어디를 노리는지 고르십시오. 고를 때마다 미리 계산해 둔 실제 실행 하나가 열립니다(6 m 거리, 초속 10 m, 1.2초에 발사).",
    "Real G1 video": "실제 G1 영상", "3D skeleton": "3D 뼈대",
    "rendered from this run's recorded joint angles · 0.5× speed": "이 실행에서 기록된 관절각으로 렌더링 · 0.5배속",
    "Real G1 appearance rendered from the recorded run": "기록된 실행을 실제 G1 모습으로 렌더링한 영상",
    "Real G1 video: the G1 visual meshes placed at this run's recorded joint angles and root pose for every 20 ms step (research CPU renderer, no physics re-run). 3D skeleton: the recorded body positions of the run. The ball is the recorded PhysX ball; it turns red after contact.":
        "실제 G1 영상: 20 ms마다 이 실행에서 기록된 관절각과 몸통 위치·자세에 G1 외형 메시를 그대로 놓아 그렸습니다(연구용 CPU 렌더러, 물리를 다시 계산하지 않음). 3D 뼈대: 이 실행의 기록된 몸 부위 위치입니다. 공은 기록된 PhysX 공이며, 닿은 뒤에는 빨간색으로 바뀝니다.",
    "Unitree G1 stepping aside as the ball passes, rendered from the recorded joint angles of a precomputed real run": "미리 계산한 실제 실행의 기록된 관절각으로 렌더링한, 공이 지나갈 때 옆으로 비켜서는 Unitree G1",
    "GF alarm → G1sym decoder → R0clip standing policy → G1 dodge": "GF 경보 → G1sym 판독기 → R0clip 서기 정책 → G1 회피",
    "0 % → 90.2 %": "0 % → 90.2 %",
    "Standing still, the G1 is hit by every ball aimed 15 cm beside it (0/32 avoided, no-dodge gate). With the fly GF circuit's alarm read by the symmetric decoder G1sym, it avoided 231 of 256 balls in the registered D450 run. Watch real runs of the same setup, computed in advance on the authors' machine and rendered from their recorded joint angles.":
        "가만히 서 있으면 몸 옆 15 cm로 오는 공을 모두 맞습니다(회피 0/32, 회피 없음 기준 실행). 초파리 GF 회로의 경보를 대칭 판독기 G1sym으로 읽으면, 등록된 D450 실행에서 공 256개 중 231개를 피했습니다. 같은 구성을 연구자 컴퓨터에서 미리 실제로 계산하고, 기록된 관절각으로 렌더링한 실행을 볼 수 있습니다.",
    "Pick where the ball comes from. Each choice opens one real run that was computed in advance under the D450 conditions (6 m, 10 m/s, aimed 15 cm to the approach side, launch at 1.2 s), with the GF circuit and the symmetric decoder G1sym.":
        "공이 날아오는 방향을 고르십시오. 고를 때마다 D450 조건(6 m 거리, 초속 10 m, 공이 오는 쪽 15 cm 조준, 1.2초에 발사)에서 GF 회로와 대칭 판독기 G1sym으로 미리 계산한 실제 실행 하나가 열립니다.",
    "precomputed real runs · works on any host": "미리 계산한 실제 실행 · 어디서나 작동",
    "Choose a ball": "공 고르기", "Ball comes from": "공이 날아오는 방향", "Aimed at": "조준점", "Highlight condition": "강조할 조건",
    "Ball direction": "공 방향", "Aim point": "조준점", "Condition to highlight": "강조할 조건",
    "front 0°": "정면 0°", "body centre": "몸 가운데",
    "Loading the recorded run…": "기록된 실행을 불러오는 중…",
    "Playing. Use ▶ and the slider below the 3D view to replay.": "재생 중입니다. 3D 보기 아래 ▶ 버튼과 슬라이더로 다시 볼 수 있습니다.",
    "No precomputed run for this choice.": "이 선택에 대해 미리 계산한 실행이 없습니다.",
    "The precomputed runs could not be loaded.": "미리 계산한 실행을 불러오지 못했습니다.",
    "Each figure is a recorded skeleton from the simulator body positions of that run (not a mesh render). Drag the 3D view to turn it.":
        "인형은 그 실행에서 시뮬레이터가 기록한 몸 부위 위치로 그린 뼈대입니다(3D 모델 렌더링이 아님). 3D 보기를 끌어서 돌릴 수 있습니다.",
    "Bearing": "방향", "Distance": "거리", "Aim offset": "조준 거리", "Speed": "속도", "Launch time": "발사 시각", "Seed": "시드",
    "deg, + = robot left · approach direction": "도, + = 로봇 왼쪽 · 접근 방향", "m from aim point · D450: 6 m": "조준점에서 m · D450: 6 m",
    "m on robot lateral axis · D450: ±0.15 m, approach side": "로봇 옆 방향 축의 m · D450: ±0.15 m, 접근하는 쪽",
    "m/s · D450: 10 m/s": "m/s · D450: 10 m/s", "s after reset · D450: 1.0–1.5 s": "재설정 뒤 초 · D450: 1.0–1.5 s",
    "worker Poisson + reset RNG · same seed → same neural noise": "작업자 포아송 + 재설정 난수 · 같은 시드 → 같은 신경 잡음",
    "Conditions (same ball)": "조건 (같은 공)",
    "<b>Inside the D450 launch envelope.</b> A new launch here is still one exploratory run, not a D450 data point.":
        "<b>D450 발사 범위 안입니다.</b> 여기서 새로 발사해도 탐색용 실행 1회일 뿐 D450 자료가 아닙니다.",
    "Show recorded ball": "기록된 공 보기", "Launch (real computation)": "발사 (실제 계산)", "Remote run (not available)": "원격 실행 (사용 불가)",
    "D450-like example": "D450과 비슷한 예",
    "What each condition uses": "각 조건이 쓰는 것",
    "<b>G0</b>: GF circuit, registered alarm decoder <code>f3_alarm_decoders.json</code>, threshold from <code>f3_alarm_timing_v5c_pooled_fa010.json</code>.":
        "<b>G0</b>: GF 회로, 등록된 경보 해독기 <code>f3_alarm_decoders.json</code>, 임계값은 <code>f3_alarm_timing_v5c_pooled_fa010.json</code>.",
    "<b>G1sym</b>: the same GF circuit with the symmetric decoder <code>d443/alarm_decoders_g1sym.json</code> and <code>d443/alarm_timing_g1sym.json</code>.":
        "<b>G1sym</b>: 같은 GF 회로에 대칭 해독기 <code>d443/alarm_decoders_g1sym.json</code>과 <code>d443/alarm_timing_g1sym.json</code>.",
    "<b>TTC ⑦-d321</b>: engineered time-to-contact integrator, no connectome, D321 calibration.":
        "<b>TTC ⑦-d321</b>: 공학적으로 만든 충돌까지 시간(TTC) 적분기. 커넥톰을 쓰지 않으며 D321 보정.",
    "<b>NO-DODGE</b>: command 0, a contact reference only.": "<b>NO-DODGE</b>: 명령 0. 접촉 기준용입니다.",
    "The server reads the definitions from the frozen research code and refuses to run if they differ. The exact file hashes are written into each run's <code>config.json</code>.":
        "서버는 고정된 연구 코드에서 정의를 읽고, 다르면 실행을 거부합니다. 정확한 파일 해시는 실행마다 <code>config.json</code>에 기록됩니다.",
    "Recorded replay always shows the three registered conditions on the same ball (NO-DODGE was not part of D450/D452). The seed is fixed by the registered plan.":
        "기록 재생은 언제나 같은 공에 대한 등록 조건 세 가지를 보여 줍니다(NO-DODGE는 D450/D452에 없었습니다). 시드는 등록 계획으로 고정되어 있습니다.",
    "Each launch runs the frozen research loop on this machine and is labelled exploratory.": "발사할 때마다 이 컴퓨터에서 고정된 연구 루프를 돌리며, 탐색용으로 표시됩니다.",
    "Not available: no remote service is deployed.": "사용 불가: 배포된 원격 서비스가 없습니다.",
    "<b>ROBOT DODGE · PRECOMPUTED REAL RUNS.</b> Each choice opens one run of the full loop (head camera → LC4/LPLC2 → GF circuit or TTC → alarm → G1 dodge → contact) that was computed in advance with Isaac Lab and the frozen research code. Your browser only plays it back. These runs are exploratory and are not part of the D450/D452 results. One run per setting: a re-run can change an outcome that sits near the alarm threshold.":
        "<b>로봇 회피 · 미리 계산한 실제 실행.</b> 고를 때마다 전체 루프(머리 카메라 → LC4/LPLC2 → GF 회로 또는 TTC → 경보 → G1 회피 → 접촉)를 Isaac Lab과 고정된 연구 코드로 미리 계산해 둔 실행 하나가 열립니다. 브라우저는 그것을 재생만 합니다. 탐색용 실행이며 D450/D452 결과에 들어가지 않습니다. 설정마다 1회 실행이라, 경보 임계값 근처의 결과는 다시 돌리면 바뀔 수 있습니다.",
    "<b>REMOTE REAL COMPUTATION · NOT AVAILABLE.</b> Planned only. No service is deployed and nothing is sent anywhere.":
        "<b>원격 실제 계산 · 사용 불가.</b> 계획만 있습니다. 배포된 서비스가 없으며 어디로도 아무것도 보내지 않습니다.",
    "<b>LOCAL REAL COMPUTATION · NO SERVER.</b> No local lab server answered, so launching is disabled and no new result can appear. To run the real loop on a machine with Isaac Lab and the frozen research checkout: <code>python3 lab/backend/lab_server.py</code>, then open the address it prints.":
        "<b>로컬 실제 계산 · 서버 없음.</b> 로컬 실험실 서버가 응답하지 않아 발사가 꺼져 있고 새 결과는 나오지 않습니다. Isaac Lab과 고정된 연구 원본이 있는 컴퓨터에서 실제 루프를 돌리려면 <code>python3 lab/backend/lab_server.py</code>를 실행한 뒤 출력된 주소를 여십시오.",
    "Remote real computation · planned, not available": "원격 실제 계산 · 계획 중, 사용 불가",
    "No public GPU service exists for this loop. A remote version would run the same frozen code as Local real computation, one queued job at a time per GPU, with sign-in, quotas and time limits. The design, resource figures and cost inputs are in <code>lab/REMOTE_GPU_DESIGN.md</code>. Until such a service is approved and deployed, this button stays disabled. No request leaves your browser.":
        "이 루프를 위한 공개 GPU 서비스는 없습니다. 원격판은 로컬 실제 계산과 같은 고정 코드를 GPU마다 한 번에 작업 하나씩, 로그인·사용량 제한·시간 제한과 함께 돌리게 됩니다. 설계, 자원 수치, 비용 입력은 <code>lab/REMOTE_GPU_DESIGN.md</code>에 있습니다. 서비스가 승인되고 배포되기 전까지 이 버튼은 꺼져 있습니다. 브라우저 밖으로 나가는 요청은 없습니다.",
    "Place a ball in 3D and follow one causal chain: visual features → LC4/LPLC2 input → GF circuit → alarm decoder → L4 dodge command → Unitree G1 R0clip policy → contact judgment. Four modes are kept strictly apart. <b>Robot dodge</b> shows real runs of the full loop that were computed in advance for a grid of launches. <b>Recorded replay</b> plays the registered D450 episodes. <b>Local real computation</b> runs a new exploratory episode on your machine. <b>Remote real computation</b> is planned and not available.":
        "공을 3D로 배치하고 하나의 인과 사슬을 따라갑니다: 시각 특징 → LC4/LPLC2 입력 → GF 회로 → 경보 해독기 → L4 회피 명령 → Unitree G1 R0clip 정책 → 접촉 판정. 네 가지 방식은 엄격히 구분됩니다. <b>로봇 회피</b>는 여러 발사 조건에 대해 전체 루프를 미리 계산한 실제 실행을 보여 줍니다. <b>기록 재생</b>은 등록된 D450 에피소드를 재생합니다. <b>로컬 실제 계산</b>은 내 컴퓨터에서 새 탐색용 에피소드를 돌립니다. <b>원격 실제 계산</b>은 계획만 있고 사용할 수 없습니다.",
    "TTC ⑦-d321": "TTC ⑦-d321",
    # ---------------------------------------------------------------- lab: result panel
    "This run · real computation · exploratory": "이 실행 · 실제 계산 · 탐색용",
    "Precomputed real run · exploratory · not a new computation in your browser": "미리 계산한 실제 실행 · 탐색용 · 브라우저에서 새로 계산한 것이 아님",
    "Config + result log": "설정 + 결과 기록", "Config": "설정", "Result log": "결과 기록", "Re-run same config": "같은 설정으로 다시 실행",
    "Real computation · Isaac Lab + research GF/TTC worker + R0clip": "실제 계산 · Isaac Lab + 연구 GF/TTC 작업자 + R0clip",
    "Exploratory · not D450/D452 evidence": "탐색용 · D450/D452 근거 아님",
    "Inside the D450 launch envelope (still a single new run)": "D450 발사 범위 안 (그래도 새 실행 1회)",
    "Condition": "조건", "Alarm": "경보", "Lead": "여유 시간", "Decoded ball side": "해독된 공 방향", "Dodge": "회피 방향",
    "Alarm→2 cm": "경보→2 cm 이동", "Lateral at arrival": "도착 때 옆 이동", "Failure cause (registered rule)": "실패 원인 (등록 규칙)",
    "Diagnostic replay": "진단 재생", "<b class=\"bad\">HIT</b>": "<b class=\"bad\">맞음</b>", "<b class=\"good\">avoided</b>": "<b class=\"good\">피함</b>",
    "HIT": "맞음", "avoided": "피함", "left": "왼쪽", "right": "오른쪽", "left (+y)": "왼쪽 (+y)", "right (−y)": "오른쪽 (−y)",
    "matches live": "실시간과 일치", "mismatch": "불일치", "missing": "없음", "n/a": "해당 없음", "fell": "넘어짐",
    "no alarm or too late": "경보 없음 또는 너무 늦음", "direction (frontal: moved toward the aim side)": "방향 (정면: 조준 쪽으로 이동)",
    "motor capacity / time (frontal)": "운동 능력·시간 (정면)", "direction (side decoded wrongly)": "방향 (공 방향을 잘못 해독)",
    "motor capacity / time (moved the right way, still hit)": "운동 능력·시간 (올바른 쪽으로 움직였지만 맞음)",
    "What the detector saw": "감지기가 본 화면",
    "Grey head-camera crop (55 × 160) fed to the worker at this step. Shown only around the flight.": "이 순간 작업자에 들어간 머리 카메라 흑백 영상(55 × 160)입니다. 공이 날아가는 동안만 보여 줍니다.",
    "Phase": "단계", "waiting for launch": "발사 대기", "ball in flight": "공 비행 중", "after arrival": "도착 후",
    "Ball angular size": "공의 시각 크기", "LC4 input L / R": "LC4 입력 왼쪽 / 오른쪽", "LPLC2 input L / R": "LPLC2 입력 왼쪽 / 오른쪽",
    "GF spikes L / R (80 ms window)": "GF 스파이크 왼쪽 / 오른쪽 (80 ms 구간)", "Alarm score / threshold": "경보 점수 / 임계값",
    "Alarm (latched)": "경보 (유지)", "Decoded side": "해독된 방향", "L4 lateral command": "L4 옆 방향 명령", "Ball contact force": "공 접촉 힘",
    "ON": "켜짐", "off": "꺼짐", "TTC: no GF": "TTC: GF 없음",
    "Signal chain over time": "시간에 따른 신호 사슬", "Select a condition to trace:": "따라갈 조건 선택:",
    "Instantaneous LC4/LPLC2 rates and GF spike counts come from a CPU replay of the exact crops this run fed the worker. The replay reproduced the live alarm score (|Δ| ≤ 1e-4) and latch at every step. Decisions shown are the live run's.":
        "순간 LC4/LPLC2 발화율과 GF 스파이크 수는 이 실행이 작업자에 넣은 영상을 그대로 CPU에서 다시 돌려 얻었습니다. 재생은 모든 순간에서 실시간 경보 점수(|Δ| ≤ 1e-4)와 경보 유지를 재현했습니다. 표시된 판단은 실시간 실행의 것입니다.",
    "The diagnostic replay did not reproduce the live run exactly, so instantaneous input/GF traces are hidden. The rows show live values only (cumulative max for GF).":
        "진단 재생이 실시간 실행을 정확히 재현하지 못해 순간 입력·GF 곡선을 숨겼습니다. 표에는 실시간 값만 있습니다(GF는 누적 최댓값).",
    "NO-DODGE has no detector: only the robot and contact rows carry data.": "NO-DODGE에는 감지기가 없어 로봇과 접촉 줄에만 자료가 있습니다.",
    "Runs on this machine": "이 컴퓨터의 실행 기록", "No server, no history.": "서버가 없어 기록도 없습니다.", "No runs yet.": "아직 실행이 없습니다.",
    "What runs where": "어디서 무엇이 돌아가나",
    "On a static host such as GitHub Pages, <b>Robot dodge</b> and <b>Recorded replay</b> work. Robot dodge plays real runs that were computed in advance; Recorded replay plays archived D450/D452 episodes. Neither computes anything new in your browser. A new launch geometry needs Isaac Lab/PhysX with an RTX camera, the R0clip checkpoint and the brian2 GF circuit. Today those run only through the local lab server. The assessment is in <code>lab/PAGES_FEASIBILITY.md</code>.":
        "GitHub Pages 같은 정적 호스팅에서는 <b>로봇 회피</b>와 <b>기록 재생</b>이 작동합니다. 로봇 회피는 미리 계산한 실제 실행을, 기록 재생은 보관된 D450/D452 에피소드를 재생합니다. 둘 다 브라우저에서 새로 계산하지 않습니다. 새 발사 조건을 계산하려면 RTX 카메라가 있는 Isaac Lab/PhysX, R0clip 체크포인트, brian2 GF 회로가 필요하고, 지금은 로컬 실험실 서버로만 돌아갑니다. 검토 내용은 <code>lab/PAGES_FEASIBILITY.md</code>에 있습니다.",
    "3D scene. The numeric fields set the same launch.": "3D 장면. 숫자 칸으로도 같은 발사를 설정할 수 있습니다.",
    "Play recorded run": "기록된 실행 재생", "Run time": "실행 시간", "No local lab server": "로컬 실험실 서버 없음",
    "Pick at least one condition": "조건을 하나 이상 고르십시오",
    "Map of recorded launch conditions": "기록된 발사 조건 지도", "Recorded time series": "기록된 시계열", "Time series of the selected condition": "선택한 조건의 시계열",
    # ---------------------------------------------------------------- lab: replay panel
    "<b>RECORDED REPLAY · NO COMPUTATION.</b> You are browsing archived episodes of a registered run (D450 confirmation run · 256 balls × G0/G1sym/TTC, seed fixed by its plan). Settings choose which recorded ball to show. A setting outside the recorded conditions is reported as unsupported and is never filled in with a different ball.":
        "<b>기록 재생 · 계산 없음.</b> 등록된 실행(D450 확인 실행 · 공 256개 × G0/G1sym/TTC, 시드는 계획에 고정)의 보관된 에피소드를 보고 있습니다. 설정은 어떤 기록된 공을 보여 줄지 고르는 데 쓰입니다. 기록된 조건 밖의 설정은 지원하지 않는다고 알리며, 다른 공으로 대신 채우지 않습니다.",
    "<b>RECORDED REPLAY · NO COMPUTATION.</b> You are browsing archived episodes of a registered run (D452 mirror-pair run · 96 pairs = 192 balls × G0/G1sym/TTC, seed fixed by its plan). Settings choose which recorded ball to show. A setting outside the recorded conditions is reported as unsupported and is never filled in with a different ball.":
        "<b>기록 재생 · 계산 없음.</b> 등록된 실행(D452 거울 짝 실행 · 96쌍 = 공 192개 × G0/G1sym/TTC, 시드는 계획에 고정)의 보관된 에피소드를 보고 있습니다. 설정은 어떤 기록된 공을 보여 줄지 고르는 데 쓰입니다. 기록된 조건 밖의 설정은 지원하지 않는다고 알리며, 다른 공으로 대신 채우지 않습니다.",
    "Recorded replay · registered run · not a new computation": "기록 재생 · 등록된 실행 · 새 계산 아님", "Recorded balls": "기록된 공",
    "Recorded run": "기록된 실행", "D450 confirmation run · 256 balls": "D450 확인 실행 · 공 256개", "D452 mirror-pair run · 96 pairs = 192 balls": "D452 거울 짝 실행 · 96쌍 = 공 192개",
    "Recorded launch conditions": "기록된 발사 조건",
    "Every point is an archived episode (10 m/s, 6 m, aim ±0.15 m). The cross is your setting. Click a point to replay it.":
        "점 하나가 보관된 에피소드 하나입니다(초속 10 m, 6 m, 조준 ±0.15 m). 십자 표시는 현재 설정입니다. 점을 누르면 재생합니다.",
    "Pick a recorded ball to see its signals.": "기록된 공을 고르면 신호를 볼 수 있습니다.", "Recorded signals": "기록된 신호", "condition:": "조건:",
    "Archived per-step values (20 ms) of the registered run: alarm score, latch, decoded side, L4 command, robot root and ball contact. Camera crops, instantaneous GF spikes and limb positions were not recorded in that run, so they are not shown. Nothing here is recomputed.":
        "등록된 실행에서 20 ms마다 보관한 값입니다: 경보 점수, 경보 유지, 해독된 방향, L4 명령, 로봇 중심, 공 접촉. 카메라 영상, 순간 GF 스파이크, 팔다리 위치는 그 실행에서 기록되지 않아 보여 주지 않습니다. 여기 있는 것은 다시 계산한 값이 아닙니다.",
    "Replay data (JSON)": "재생 자료 (JSON)", "A recorded ball matches this setting.": "이 설정과 맞는 기록된 공이 있습니다.",
    "No recorded ball has exactly this setting. These are the nearest recorded balls.": "이 설정과 정확히 같은 기록된 공은 없습니다. 가장 가까운 기록된 공들입니다.",
    "Each is an archived episode with its own bearing and launch time. The differences are listed and nothing is adjusted.": "각각 고유한 방향과 발사 시각을 가진 보관된 에피소드입니다. 차이를 그대로 적었고 아무것도 조정하지 않았습니다.",
    "Recorded ball": "기록된 공", "Δ bearing": "Δ 방향", "Δ launch": "Δ 발사", "Aim": "조준", "G0 / G1sym / TTC": "G0 / G1sym / TTC", "Replay": "재생",
    '<span class="good">avoid</span>': '<span class="good">회피</span>', '<span class="bad">hit</span>': '<span class="bad">맞음</span>',
    "<b>Shown: the recorded ball that matches your setting.</b>": "<b>표시 중: 설정과 맞는 기록된 공.</b>",
    "Not a new computation": "새 계산 아님", "Same ball for all three conditions": "세 조건 모두 같은 공", "Recorded outcome": "기록된 결과",
    "Outcome, alarm step and lead come from the registered episode table (<code>data/d450_episodes.csv</code>); the curves come from the archived npz of the same episode. Alarm time = first latched step × 20 ms, the same convention as the local lab.":
        "결과, 경보 순간, 여유 시간은 등록된 에피소드 표(<code>data/d450_episodes.csv</code>)에서, 곡선은 같은 에피소드의 보관된 npz에서 왔습니다. 경보 시각 = 처음 경보가 유지된 순간 × 20 ms이며 로컬 실험실과 같은 규칙입니다.",
    "Outcome, alarm step and lead come from the registered episode table (<code>data/d452_episodes.csv</code>); the curves come from the archived npz of the same episode. Alarm time = first latched step × 20 ms, the same convention as the local lab.":
        "결과, 경보 순간, 여유 시간은 등록된 에피소드 표(<code>data/d452_episodes.csv</code>)에서, 곡선은 같은 에피소드의 보관된 npz에서 왔습니다. 경보 시각 = 처음 경보가 유지된 순간 × 20 ms이며 로컬 실험실과 같은 규칙입니다.",
    "Hit flag": "맞음 표시", "LC4/LPLC2 input, GF spikes, camera": "LC4/LPLC2 입력, GF 스파이크, 카메라",
    "not recorded in D450": "D450에서 기록 안 됨", "not recorded in D452": "D452에서 기록 안 됨",
    # ---------------------------------------------------------------- canvas labels
    "G1 position (placeholder marker)": "G1 위치 (자리 표식)", "launch": "발사", "bearing (+ = robot left) →": "방향 (+ = 로봇 왼쪽) →",
    "Visual input": "시각 입력", "GF L / R": "GF 왼쪽 / 오른쪽", "Alarm score": "경보 점수", "L4 command": "L4 명령", "Robot lateral": "로봇 옆 이동",
    "Contact": "접촉", "GF view": "GF 시야 진입", "alarm": "경보", "arrival": "도착", "contact": "접촉",
    "ALARM · dodging": "경보 · 회피 중", "AVOIDED": "피함", "waiting for the ball": "공을 기다리는 중", "Loading camera frames…": "카메라 영상을 불러오는 중…",
    "No crop stored for this step (only around the flight)": "이 순간의 영상은 저장되지 않았습니다 (공이 날아가는 동안만 저장)",
    "robot lateral axis (aim line)": "로봇 옆 방향 축 (조준선)", "head-camera view ±33.7°": "머리 카메라 시야 ±33.7°", "forward +x": "앞 +x", "left +y": "왼쪽 +y",
    "recorded replay · markers = recorded robot root position and heading (limb motion not recorded)": "기록 재생 · 표식 = 기록된 로봇 중심 위치와 방향 (팔다리 움직임은 기록 안 됨)",
    "LC4+LPLC2 rate, Hz (L —, R - -)": "LC4+LPLC2 발화율, Hz (왼쪽 —, 오른쪽 - -)", "ball angular size, deg": "공의 시각 크기, 도",
    "spikes per 80 ms window (L —, R - -)": "80 ms당 스파이크 (왼쪽 —, 오른쪽 - -)", "TTC arm: integrator, no GF": "TTC 조건: 적분기, GF 없음",
    "cumulative max (live)": "누적 최댓값 (실시간)", "decoder probability vs threshold; shaded = latched": "해독기 확률 대 임계값 · 음영 = 경보 유지",
    "lateral m/s (+ = left)": "옆 방향 m/s (+ = 왼쪽)", "m from launch pose (+ = left)": "발사 때 자세에서 m (+ = 왼쪽)",
    "shaded = research hit flag; line = contact force at policy-step end, N (can miss a short impact)": "음영 = 연구의 맞음 표시 · 선 = 정책 순간 끝의 접촉 힘, N (짧은 충돌은 놓칠 수 있음)",
    "+1 left, −1 right": "+1 왼쪽, −1 오른쪽",
}

PATTERNS: list[tuple[str, str]] = [
    (r"At t = ([\d.]+) s · (.+) · recorded", r"t = $1 s · $2 · 기록"),
    (r"At t = ([\d.]+) s · (.+)", r"t = $1 s · $2"),
    (r"Run (\d{8}T\d{6}-[0-9a-f]+)", r"실행 $1"),
    (r"(G0|G1sym|TTC ⑦-d321|NO-DODGE) raw", r"$1 원자료"),
    (r"(G0|G1sym|TTC ⑦-d321) source npz", r"$1 원본 npz"),
    (r"(avoid|hit) · (-?[\d.]+°)", r"$1 · $2"),
    (r"(b\d+-e\d+-env\d+) · (left|right) · (-?[\d.]+°)", r"$1 · $2 · $3"),
    (r"(left|right) ([\d.]+)°", r"$1 $2°"),
    (r"([\d.]+) cm (left|right)", r"$2 $1 cm"),
    (r"(\d+) matching records; open a row for code, inputs, provenance and limitations", r"일치하는 기록 $1개 · 행을 누르면 코드, 입력, 출처, 한계를 볼 수 있습니다"),
    (r"(\d+) matching report files; execution/validity not inferred from presence", r"일치하는 보고서 파일 $1개 · 파일이 있다고 실행·타당성을 추론하지 않습니다"),
    (r"Computed in advance on ([\d-]+) · one run of this setting · shown as recorded", r"$1에 미리 계산 · 이 설정의 1회 실행 · 기록 그대로 표시"),
    (r"Source \(env (\d+)\)", r"출처 (env $1)"),
    (r"(\d+) (D45\d) balls · colour = outcome of", r"$2 공 $1개 · 색 = 다음 조건의 결과:"),
    (r"(D45\d) · Recorded ball (\S+) · bearing (\S+) · aim (\S+ m) · launch (\S+ s)", r"$1 · 기록된 공 $2 · 방향 $3 · 조준 $4 · 발사 $5"),
    (r"Recorded replay · registered (D45\d) run", r"기록 재생 · 등록된 $1 실행"),
    (r"Open mirror partner \((left|right), (\S+)\)", r"거울 짝 열기 ($1, $2)"),
    (r"seed (\d+) · physics repeats exactly; RTX camera frames do not, so one run near the alarm threshold is one sample",
     r"시드 $1 · 물리는 정확히 반복되지만 RTX 카메라 영상은 그렇지 않아, 경보 임계값 근처의 실행 1회는 표본 하나일 뿐입니다"),
    (r"Outside the D450 envelope: (.+)", r"D450 범위 밖: $1"),
    (r"<b>Outside the demo limits:</b> (.+)", r"<b>데모 허용 범위 밖:</b> $1"),
    (r"<b>Exploratory geometry\.</b> Differs from the D450 envelope: (.+?)\. The decoders and thresholds were calibrated at 10 m/s from 6 m\. The head camera sees about ±33\.7°, so this ball may never be seen\.",
     r"<b>탐색용 조건.</b> D450 범위와 다른 점: $1. 해독기와 임계값은 6 m 거리, 초속 10 m에서 보정되었습니다. 머리 카메라 시야가 약 ±33.7°라 이 공은 아예 보이지 않을 수 있습니다."),
    (r"<b>Exploratory geometry\.</b> Differs from the D450 envelope: (.+?)\. The decoders and thresholds were calibrated at 10 m/s from 6 m\.",
     r"<b>탐색용 조건.</b> D450 범위와 다른 점: $1. 해독기와 임계값은 6 m 거리, 초속 10 m에서 보정되었습니다."),
    (r"<b>Inside the D450 launch envelope\.</b> A new launch here is still one exploratory run, not a D450 data point\. The head camera sees about ±33\.7°, so this ball may never be seen\.",
     r"<b>D450 발사 범위 안입니다.</b> 여기서 새로 발사해도 탐색용 실행 1회일 뿐 D450 자료가 아닙니다. 머리 카메라 시야가 약 ±33.7°라 이 공은 아예 보이지 않을 수 있습니다."),
    (r"\|bearing\| outside 0\.25–26°", r"|방향|이 0.25–26° 밖"), (r"distance ≠ 6 m", r"거리 ≠ 6 m"), (r"speed ≠ 10 m/s", r"속도 ≠ 10 m/s"),
    (r"\|aim\| ≠ 0\.15 m", r"|조준| ≠ 0.15 m"), (r"aim not on the approach side", r"조준점이 접근하는 쪽이 아님"), (r"launch outside 1\.0–1\.5 s", r"발사 시각이 1.0–1.5 s 밖"),
    (r"<b>No recorded episode for this setting\.</b> It differs from every recorded (D45\d) ball in: (.+?)\. Recorded replay never substitutes a different ball or interpolates between balls\. To see this setting, it must be computed: use <b>Local real computation</b> \(or the planned remote service\)\. You can still browse the recorded balls on the map below\.",
     r"<b>이 설정에 해당하는 기록된 에피소드가 없습니다.</b> 기록된 $1 공 모두와 다른 점: $2. 기록 재생은 다른 공으로 대신하거나 공 사이를 보간하지 않습니다. 이 설정을 보려면 계산해야 합니다: <b>로컬 실제 계산</b>(또는 계획 중인 원격 서비스)을 쓰십시오. 아래 지도에서 기록된 공은 계속 볼 수 있습니다."),
    (r"speed ([\d.]+) m/s \(every recorded ball flew ([\d.]+) m/s\)", r"속도 $1 m/s (기록된 공은 모두 $2 m/s)"),
    (r"distance ([\d.]+) m \(recorded balls start ([\d.]+) m from the aim point\)", r"거리 $1 m (기록된 공은 조준점에서 $2 m 떨어져 출발)"),
    (r"aim (-?[\d.]+) m \(recorded aims are ±([\d.]+) m\)", r"조준 $1 m (기록된 조준은 ±$2 m)"),
    (r"aim on the far side \(recorded balls aim at the approach side outside the frontal band\)", r"조준점이 먼 쪽 (기록된 공은 정면 구간 밖에서 접근하는 쪽을 조준)"),
    (r"\|bearing\| ([\d.]+)° \(recorded range ([\d.]+)–([\d.]+)°\)", r"|방향| $1° (기록 범위 $2–$3°)"),
    (r"launch ([\d.]+) s \(recorded range ([\d.]+)–([\d.]+) s\)", r"발사 $1 s (기록 범위 $2–$3 s)"),
    (r"<b>Settings changed\. The panels below still show recorded ball (\S+)</b> \(bearing (\S+), aim (\S+) m, launch (\S+) s\)\. They are not results for your new setting\.",
     r"<b>설정이 바뀌었습니다. 아래 칸은 여전히 기록된 공 $1을 보여 줍니다</b> (방향 $2, 조준 $3 m, 발사 $4 s). 새 설정의 결과가 아닙니다."),
    (r"<b>Shown: a recorded ball, not your setting\.</b> No recorded ball has exactly the setting you chose; the nearest one differs in (.+?)\. The editor now shows the recorded ball's own values\. Every outcome and curve below belongs to that recorded episode\. None of it is a result for the setting you chose, which would need a new computation\.",
     r"<b>표시 중: 기록된 공이며 내 설정이 아닙니다.</b> 고른 설정과 정확히 같은 기록된 공은 없습니다. 가장 가까운 공과의 차이: $1. 편집기는 이제 기록된 공 자체의 값을 보여 줍니다. 아래 결과와 곡선은 모두 그 기록된 에피소드의 것이며, 고른 설정의 결과가 아닙니다. 그 결과를 보려면 새로 계산해야 합니다."),
    (r"bearing (\S+) → (\S+)", r"방향 $1 → $2"), (r"launch (\S+ s) → (\S+ s)", r"발사 $1 → $2"), (r"aim (\S+ m) → (\S+ m)", r"조준 $1 → $2"),
    (r"(D3\d\d) (far|near|wiring) (d\dp\d)( env8)? · (\d+) · (-?[\d.]+°)", r"$1 $2 $3$4 · $5 · $6"),
    (r"launch · (-?[\d.]+°) · ([\d.]+ m) · ([\d.]+ m/s)", r"발사 · $1 · $2 · $3"),
    (r"aim (-?[\d.]+) m", r"조준 $1 m"),
    (r"ALARM · (.+)", r"경보 · $1"),
    (r"score ([\d.]+) · alarm (\d)", r"점수 $1 · 경보 $2"),
    (r"command vy (-?[\d.]+) m/s", r"명령 vy $1 m/s"),
    (r"● aim \+0\.15  ■ aim −0\.15 · teal avoid, red hit \((D45\d) G0: (\d+)/(\d+) avoided\)", r"● 조준 +0.15  ■ 조준 −0.15 · 청록 회피, 빨강 맞음 ($1 G0: $2/$3 회피)"),
    (r"([\d.]+|—) N · <b class=\"bad\">hit</b>", r'$1 N · <b class="bad">맞음</b>'),
    (r"Running (.+): diagnostic GF replay \(CPU\) · done: (.+)", r"$1 실행 중: 진단용 GF 재생 (CPU) · 끝남: $2"),
    (r"Running (.+): physics step (\d+)/(\S+) · done: (.+)", r"$1 실행 중: 물리 $2/$3 · 끝남: $4"),
    (r"(\S+)<br>Controller (\S+) · env (\d+) · (\S+)<br>Checkpoint (\S+)", r"$1<br>제어기 $2 · env $3 · $4<br>체크포인트 $5"),
    (r"Ball side and dodge use the robot frame at the alarm: \+ = left\. Lead = arrival time − alarm time\. Arrival is ([\d.]+) s after launch at t = ([\d.]+) s\. \"Hit\" is any ball contact with the robot body before the ball first touches the floor \(research contact rule\)\.",
     r"공 방향과 회피 방향은 경보 순간의 로봇 좌표계 기준입니다: + = 왼쪽. 여유 시간 = 도착 시각 − 경보 시각. 공은 t = $2 s에 발사되어 $1 s 뒤에 도착합니다. '맞음'은 공이 바닥에 처음 닿기 전에 로봇 몸에 닿은 모든 접촉입니다(연구의 접촉 규칙)."),
    (r"(<span class=\"(?:good|bad)\">(?:avoid|hit)</span>) / (<span class=\"(?:good|bad)\">(?:avoid|hit)</span>) / (<span class=\"(?:good|bad)\">(?:avoid|hit)</span>)", r"$1 / $2 / $3"),
    (r"([^:<>]{3,80}): (.+)", r"$1: $2"),
    (r"Public input files \((\d+)\)", r"공개 입력 파일 ($1)"), (r"Paper-number links \((\d+)\)", r"논문 수치 연결 ($1)"),
    (r"(\S+) · frozen paper figure", r"$1 · 고정된 논문 그림"),
    (r"(\d+) KB<br>SHA256 verified; historical report", r"$1 KB<br>SHA256 검증됨 · 과거 보고서"),
]


def build() -> dict:
    for s, _ in PATTERNS:
        re.compile(s)
    return {"units": U, "patterns": PATTERNS}


def coverage(path: Path) -> int:
    d = json.loads(path.read_text(encoding="utf-8"))
    pats = [re.compile("^" + s + "$") for s, _ in PATTERNS]
    ident = re.compile(r"^[\w./:@+-]+$|^data/|^reference/|^sha |^b\d+·e\d+$|^\d|^f3_d3\d\d_video|[가-힣]|^<span class=\"swatch\"|\s$")
    missing = [k for k in list(d["units"]) + list(d["canvas"]) if k.strip() and k not in U and not any(p.match(k.strip()) for p in pats)
               and not ident.search(k) and re.search(r"[A-Za-z]{3}", re.sub(r"<[^>]+>", "", k))]
    for k in missing:
        print("MISSING:", k[:200])
    print(f"{len(missing)} untranslated units")
    return 1 if missing else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", type=Path)
    a = ap.parse_args()
    if a.coverage:
        sys.exit(coverage(a.coverage))
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=0, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(U)} units, {len(PATTERNS)} patterns")
