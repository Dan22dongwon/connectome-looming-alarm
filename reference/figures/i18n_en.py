"""영어판 그림의 글자 번역표 (D454). 그림 스크립트의 **글자 요소만** 바꾼다 - 숫자 · 자료 · 순서는 바꾸지 않는다.

- `EXACT`: 그려진 글자 전체 → 영어. 글자 안의 숫자는 원래 글자 그대로 옮겨 적었다(시험이 숫자 보존을 확인한다).
- 동그라미 번호 ①~⑧은 영문 원고의 표기 \\inp{n} = "(n)"에 맞춰 바꾼다.
- 표에 없는 한글이 남으면 `common.translate_figure`가 저장을 멈춘다(빠뜨린 채 저장하지 않는다).
"""
from __future__ import annotations

import re

CIRCLED = {"①": "(1)", "②": "(2)", "③": "(3)", "④": "(4)", "⑤": "(5)", "⑥": "(6)", "⑦": "(7)", "⑧": "(8)"}

EXACT = {
    # fig01
    "F-3 폐루프 구조 (학습은 상위층만)": "F-3 closed-loop structure (only the upper layer learns)",
    "공 위치·조준점은 보상 계산에만 쓰고 관측에는 넣지 않는다 (규칙 3)":
        "Ball position and aim point are used only for the reward, never in the observation (rule 3)",
    "상위층 (학습)\n{정지, 좌, 우} 행동": "Upper layer\n(learned)\n{stop, left,\nright}",
    "인코더 v3\n시간 배경 + 상단 55행": "Encoder v3\ntemporal\nbackground\n+ top 55 rows",
    "입력 규칙\ne0_feature_rate_v1": "Input rule\ne0_feature_\nrate_v1",
    "카메라\n(머리, 50 fps)": "Camera\n(head,\n50 fps)",
    "판독\nDN 창 발화 → 경보·방향": "Readout\nDN window\nspikes →\nalarm, direction",
    "하위 제어기\n동결 (D84)": "Low-level\ncontroller\nfrozen (D84)",
    "회로 (LIF)\n345세포 · 1160간선": "Circuit (LIF)\n345 cells\n1160 edges",
    # fig02
    "DN 세포 수": "DN cell count",
    "LC4 시냅스": "LC4 synapses",
    "LC4·LPLC2 → 하강 뉴런 (세포 수)": "LC4, LPLC2 → descending neurons (cell count)",
    "LPLC2 시냅스": "LPLC2 synapses",
    "반구별": "By hemisphere",
    "시냅스 수 (임계 5)": "Synapse count (threshold 5)",
    "우": "Right",
    "좌": "Left",
    "회로: LC4·LPLC2 → DN (FlyWire v783, 임계 5시냅스)": "Circuit: LC4, LPLC2 → DN (FlyWire v783, threshold 5 synapses)",
    # fig03
    "E0 ROC · dev dev · 인코더 e0_encoder_v2": "E0 ROC · dev dev · encoder e0_encoder_v2",
    "LPLC2 기능 모사": "LPLC2 model",
    "LPLC2 기능 모사 (AUC 0.839)": "LPLC2 model (AUC 0.839)",
    "TTC 적분": "TTC integrator",
    "TTC 적분 (AUC 0.915)": "TTC integrator (AUC 0.915)",
    "TTC 중계": "TTC relay",
    "TTC 중계 (AUC 0.892)": "TTC relay (AUC 0.892)",
    "적중률 (접근 클립)": "Hit rate (approach clips)",
    "커넥톰 (경로 B)": "Connectome (path B)",
    "커넥톰 (경로 B) (AUC 0.774)": "Connectome (path B) (AUC 0.774)",
    "학습 기준선": "Learned baseline",
    "학습 기준선 (AUC 0.863)": "Learned baseline (AUC 0.863)",
    "헛경보율 (비접근 클립)": "False-alarm rate (non-approach clips)",
    # fig04
    "명령 없음": "No command",
    "방위 (머리 기준)": "Bearing (head frame)",
    "전진 (C)": "Forward (C)",
    "회피율 (오라클 타이밍)": "Dodge rate (oracle timing)",
    "횡걸음 (A)": "Side-step (A)",
    "후진 (D)": "Backward (D)",
    # fig05
    "0.43 s 이상 남긴 비율": "Fraction leaving ≥ 0.43 s",
    "② DN 패턴": "(2) DN pattern",
    "③ 섞은 회로": "(3) shuffled circuit",
    "④ η 함수 감지기": "(4) η detector",
    "⑥ GF 단독": "(6) GF alone",
    "감지기 성격 (dev 캡처, 인코더 v3, 그래프 v0.3.0)": "Detector characteristics (dev captures, encoder v3, graph v0.3.0)",
    "같은 헛경보 기준 · 10 m/s": "Same false-alarm criterion · 10 m/s",
    "경보 시점 · 10 m/s (중앙 · 사분위)": "Alarm time · 10 m/s (median · quartiles)",
    "경보 후 접촉까지 남는 시간 (s)": "Time left from alarm to contact (s)",
    "고정 규칙": "Fixed rule",
    "방위 방향 정답률": "Bearing-side accuracy",
    "방향 판독 (우연 0.5)": "Direction readout (chance 0.5)",
    "이동 상태": "Locomotion state",
    "이동 상태별 헛경보": "False alarms by locomotion state",
    "필요 0.43 s": "Required 0.43 s",
    "해독기 (dev 교차검증)": "Decoder (dev cross-validation)",
    "해독기 (캡처 적용)": "Decoder (applied to captures)",
    "헛경보율 (공 없는 클립)": "False-alarm rate (ball-free clips)",
    # fig06
    "① 정답 입력의 학습 곡선": "(1) learning curve with the oracle input",
    "⑤a 항상 경보 (같은 절차)": "(5a) always alarming (same procedure)",
    "⑤b 경보 없음 (같은 절차)": "(5b) never alarming (same procedure)",
    "관문 4차 (이산)": "Gate 4 (discrete)",
    "관문 6차 (+ 밀집 보상)": "Gate 6 (+ dense reward)",
    "관문 7차 (600 it)": "Gate 7 (600 it)",
    "관문 7차 (600 it) · 방위 +": "Gate 7 (600 it) · bearing +",
    "관문 7차 (600 it) · 방위 −": "Gate 7 (600 it) · bearing −",
    "관문 8차 (모방 + 미세조정)": "Gate 8 (imitation + fine-tuning)",
    "관문 8차 (모방 + 미세조정) · 방위 +": "Gate 8 (imitation + fine-tuning) · bearing +",
    "관문 8차 (모방 + 미세조정) · 방위 −": "Gate 8 (imitation + fine-tuning) · bearing −",
    "방위 부호별 (실선 + / 파선 −)": "By bearing sign (solid + / dashed −)",
    "사람 규칙 0.925": "Human rule 0.925",
    "회피율 (평가, 1에피소드/환경)": "Dodge rate (evaluation, 1 episode/env)",
    # fig07
    "경보 선행 시간 (s) — 오라클 경보, 학습 없음": "Alarm lead time (s) — oracle alarm, no learning",
    "고원 0.0859 = 정면 띠 몫 (한계 20)": "Plateau 0.0859 = frontal-band share (Limitation 20)",
    "몸 한계 (0.56, 0.58]": "Body limit (0.56, 0.58]",
    "몸 한계 0.54 s": "Body limit 0.54 s",
    "바닥 0.0014 + 0.02 = 문턱": "Floor 0.0014 + 0.02 = threshold",
    "비움 T90(보수적 동반값)\n  off0.15_need0.22 0.4 s\n  off0.00_need0.37 0.52 s":
        "Open T90 (conservative companion value)\n  off0.15_need0.22 0.4 s\n  off0.00_need0.37 0.52 s",
    "세밀 격자 밖(거친 격자·T90 실행) — 잇지 않는다": "Coarse-grid / T90 points (not joined)",
    "실험 A: 몸이 낼 수 있는 한계 (피격률 대 경보 선행)": "Experiment A: what the body can do (hit rate vs alarm lead)",
    "오프셋 0.15 (필요 0.22 m)": "Offset 0.15 (needs 0.22 m)",
    "중앙 조준 (필요 0.37 m)": "Centre aim (needs 0.37 m)",
    "피격률": "Hit rate",
    # fig08
    "④ η 함수 감지기 (D322 재측정)": "(4) η detector (D322 re-measurement)",
    "⑦ 단순 적분 (D322 재측정)": "(7) TTC integrator (D322 re-measurement)",
    "바닥 칸\n판정에서 뺌\n(둘 다 0.0000)": "Floor cell\nexcluded from verdict\n(both 0.0000)",
    "발사 거리 (m)": "Launch distance (m)",
    "실험 C 주 판독(2차): 거리별 회피율 — 막대는 Wilson 95 %":
        "Experiment C, primary readout (second study): dodge rate by distance — bars are Wilson 95 %",
    "오프셋 0.15": "Offset 0.15",
    "중앙 조준": "Centre aim",
    "회피율 (공 전체 분모)": "Dodge rate (all balls in the denominator)",
    # fig09
    "⑥ − 섞기 (칸 평균 · 95 % 구간)": "(6) − shuffle (cell mean · 95 % interval)",
    "반구 보존 s2": "Hemisphere-preserving s2",
    "반구 보존 s3": "Hemisphere-preserving s3",
    "배선 비교: ⑥ 대 섞기 GF — 같은 두 세포, 판독은 배선마다 재적합":
        "Wiring comparison: (6) vs shuffled GF — same two cells, readout re-derived per wiring",
    "보조 판독 (로봇 적합 · 4칸)": "Secondary readout (robot fit · 4 cells)",
    "전역 섞기 s1": "Global shuffle s1",
    "전역 섞기 s2": "Global shuffle s2",
    "전역 섞기 s3": "Global shuffle s3",
    "전역 섞기 s4": "Global shuffle s4",
    "전역 섞기 s5": "Global shuffle s5",
    "주 판독 (dev 적합 · 판정 7칸)": "Primary readout (dev fit · 7 verdict cells)",
    # fig10
    "1차(제어기 v1) 학습 폐루프: 입력별 회피율\n(점 = 시드, 막대 = 군집 부트스트랩 95 % · 해칭 = D315·D321 결함)":
        "First study (controller v1), learned closed loop: dodge rate by input\n"
        "(dots = seeds, bars = cluster bootstrap 95 % · hatching = D315, D321 defects)",
    "① 정답": "(1) oracle",
    "⑤ 하한 0.0009": "(5) lower bound 0.0009",
    "⑦ 단순 적분": "(7) TTC integrator",
    "대리 (2단계 학습 회, 사전 등록 주 분석)": "Surrogate (stage-2 learning run, pre-registered primary analysis)",
    "사람 규칙(정답 신호) 0.925": "Human rule (oracle signal) 0.925",
    "폐루프 (실제 카메라+감지기, 주 결과)": "Closed loop (real camera + detector, main result)",
    "회피율": "Dodge rate",
    # fig11
    "개방 루프 순위는 폐루프를 예측하지 못한다\n(● 사람 규칙 · □ 학습된 정책)":
        "Open-loop ranking does not predict the closed loop\n(● human rule · □ learned policy)",
    "개방 루프 클립의 쓸모 (방향 맞고 ≥ 0.43 s)": "Open-loop clip usefulness (correct side and ≥ 0.43 s)",
    "사람 규칙 (D160): ● 폐루프 · ▽ 대리\n④·⑦은 D322 고친 값":
        "Human rule (D160): ● closed loop · ▽ surrogate\n(4), (7) are D322-corrected values",
    "폐루프 회피율": "Closed-loop dodge rate",
    "하한 ⑤b": "Lower bound (5b)",
    "학습된 정책 (D196): 간격 기준 0.05 이내": "Learned policy (D196): within the 0.05 gap criterion",
    "회피율 (사람 규칙)": "Dodge rate (human rule)",
    "회피율 (학습된 정책)": "Dodge rate (learned policy)",
    # fig12
    " 경보 래치": " alarm latched",
    "경보 점수": "Alarm score",
    "방향": "Direction",
    "보고된 쪽 (±1)": "Reported side (±1)",
    "시간 (s, 에피소드 시작 기준)": "Time (s, from episode start)",
    "실제 방위 (°)": "True bearing (°)",
    "점수": "Score",
    "좌우 명령": "Lateral command",
    "한 장면: circuit_gf · 피함|방위+ · 피함": "One episode: circuit_gf · dodged|bearing+ · dodged",
    # fig13
    "P-4: 버티기 자세는 넘어짐을 줄이지 못했다 (판정 단계)": "P-4: the bracing posture did not reduce falls (verdict stage)",
    "넘어짐 비율": "Fall rate",
    # fig16
    "(g) 입력량 보존\n좌우 교차 (5실현 평균)": "(g) input-preserving\nL-R crossing (5-run mean)",
    "④ η 함수\n(커넥톰 없음)": "(4) η detector\n(no connectome)",
    "⑥ 원래 GF 배선 (같은 공)": "(6) intact GF wiring (same balls)",
    "⑧ 좌우 전용\n(커넥톰 없음)": "(8) side-only\n(no connectome)",
    "가중치 보존 섞기\n(좌우 깸)": "Weight-preserving\n(breaks L-R)",
    "값": "Value",
    "경보 선행 중앙값 (s)": "Median alarm lead (s)",
    "반구 보존 섞기\n(좌우 지킴)": "Hemisphere-pres.\n(keeps L-R)",
    "방향 정확도\n(경보 켠 공)": "Direction accuracy\n(alarmed balls)",
    "섞은 배선": "Shuffled wiring",
    "신규: 입력량 보존 교차 (구간은 실현 단위 t)": "New: input-preserving crossing (interval: realisation-level t)",
    "전역 섞기\n(좌우+가중치)": "Global shuffle\n(L-R + weights)",
    "커넥톰을 쓰지 않는 팔": "Arms without the connectome",
    "헛경보율\n(공 없는 에피소드)": "False-alarm rate\n(ball-free episodes)",
    "효과 크기 ⑥ − 팔\n(짝 칸 평균 · 95 %)": "Effect size (6) − arm\n(paired cell mean · 95 %)",
    # fig17
    "경보 = GF": "Alarm = GF",
    "경보 = 좌우 전용": "Alarm = side-only",
    "경보 축 교체\n((⑥+X2) − (X3+⑧))/2": "Alarm-axis swap\n(((6)+X2) − (X3+(8)))/2",
    "네 칸을 같은 공에서": "The four cells on the same balls",
    "등록된 세 효과 (칸 평균 · 95 %)": "The three registered effects (cell mean · 95 %)",
    "방향 = GF": "Direction = GF",
    "방향 = 좌우 전용": "Direction = side-only",
    "방향 축 교체\n((⑥+X3) − (X2+⑧))/2": "Direction-axis swap\n(((6)+X3) − (X2+(8)))/2",
    "상호작용\n(⑥−X2) − (X3−⑧)": "Interaction\n((6)−X2) − (X3−(8))",
    "신규 팔 (X2 · X3)": "New arms (X2 · X3)",
    "회피율 (판정 7칸 평균)": "Dodge rate (mean of 7 verdict cells)",
    "회피율 차이": "Dodge-rate difference",
    # common.PENDING_NOTE
    "결과 대기": "Result pending",
}

_CIRCLED_RE = re.compile("|".join(map(re.escape, CIRCLED)))


def circled(text: str) -> str:
    """동그라미 번호를 영문 원고 표기 "(n)"으로. "⑤a" → "(5a)"."""
    text = re.sub(r"⑤([ab])", r"(5\1)", text)
    return _CIRCLED_RE.sub(lambda m: CIRCLED[m.group()], text)


def tr(text: str) -> str:
    """그려진 글자 하나 → 영어. 표에 없으면 원문을 돌려준다(남은 한글은 호출한 쪽이 잡는다)."""
    out = EXACT.get(text)
    if out is None:
        return circled(text)
    return circled(out)
