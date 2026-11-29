r"""초기 정지의 **엄격한 정의**와 R0clip 분석, 개선안·검증 순서 (D423). 순수 규칙이다.

**새 학습도 새 GPU 실행도 하지 않는다** - 기존 기록만 읽는다.

먼저 두 가지를 바로잡는다 `[확실]`:

**① `foot_travel_m`은 누적 경로가 아니다.** `foot_base`는 창이 시작하는 걸음에서
**한 번** 집히고(`f4_stand_dodge_eval.py:475-477`), `foot_travel`은
`max_t max_발 ||발_xy − 발_xy(창 시작)||`이다(`:547-550`). 곧 **창 시작점 대비 최대
변위**이고 천장이 있다. D414 (ㅅ)·D418에서 "천장 없는 누적 경로 길이"라고 적은 것은
틀렸다. 따라서 파일럿 2차의 4.73 m는 **발이 실제로 4.73 m 옮겨간 것**이다 - 몸통
속도 0.162 m/s × 30 s = 4.9 m와 맞는다. 즉 **걸어 나간 것**이고 제자리걸음이 아니다.

**② 정지 창에서 `crossings`는 재지 않는다.** 그 계산은 `base_xy is not None`에
걸려 있고 `base_xy`는 `ref_step`에서만 집힌다. `stand30`은 `ref_segment`를 주지
않으므로 `base_xy`가 끝까지 `None`이고 `crossings`·`last_lateral_m`이 **측정되지
않는다**. D418에서 "순 변위 2 cm 넘김 0/86 → 제자리 행진"이라고 적은 것은 **재지
않은 칸을 0으로 읽은 것**이다 (규칙 5를 내가 어겼다).

**③ 등록된 정지 기준은 한 발 들림을 금지하지 않는다** `[확실]`:
`standing_window_verdict`의 `feet_airborne_zero`는 `feet_airborne`을 보는데, 그 값은
`air_accum += both_air`로 쌓은 **양발 동시 공중** 걸음 수다
(`f4_stand_dodge_eval.py:553-556`). 곧 **교대로 한 발씩 드는 제자리걸음은 통과한다.**
그래서 "발 이동 중앙값이 작다"로 완전 정지를 판정할 수 없다는 지시가 맞다.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f4" / "f4_stand_strict.json"
SEED = 20261119
BASELINE = "R0clip"
#: `[확실]` 정지 창의 물리 걸음 수와 물리 간격 - 비율의 분모다.
STAND_STEPS = 24000
PHYSICS_DT_S = 0.00125
STAND_WINDOW_S = STAND_STEPS * PHYSICS_DT_S

# --------------------------------------------------------------------------- #
# 1. 초기 정지의 엄격한 정의 - 여섯 조건을 **동시에**
# --------------------------------------------------------------------------- #

#: `[확실]` 여섯 조건. `answerable`은 **기존 기록만으로** 판정할 수 있는가다.
#: 문턱은 기존 등록값을 그대로 쓰되, 없던 것은 `None`으로 두고 §5에서 등록한다.
CONDITIONS: tuple[dict[str, Any], ...] = (
    {"id": "S-1", "what": "양발이 바닥에 안정적으로 접촉",
     "metric": "both_contact_share", "threshold": 1.0, "lower_is_better": False,
     "answerable": True,
     "source": "rows.stand30.both_contact_share (양발 동시 접촉 걸음 비율)",
     "note": "접촉은 접촉 센서 법선력 ≥ 1.0 N이다 (`contact_tol_n`)"},
    {"id": "S-2", "what": "불필요한 발 들림·제자리걸음 없음",
     "metric": "foot_lift_free_share", "threshold": 1.0, "lower_is_better": False,
     "answerable": True,
     "source": ("rows.stand30.both_contact_share == 1.0 이면 **어느 발도 떠 있지 "
                "않았다** - `touching.all(dim=1)`이므로 한 발 들림도 걸러진다"),
     "note": ("들림 **횟수·지속시간**은 기록되지 않는다. 비율이 1.0인 환경에서는 "
              "횟수가 0임이 따라오지만, 1.0 미만인 환경의 내부 구조는 `[모름]`이다")},
    {"id": "S-3", "what": "발바닥 접촉 지점의 미끄러짐 최소화",
     "metric": "in_contact_foot_drift_m", "threshold": None,
     "lower_is_better": True, "answerable": True,
     "source": ("양발 접촉 비율이 1.0인 환경의 `foot_travel_m` - 발이 **떠 있지 "
                "않았으므로 그 변위는 전부 접촉 중 이동 = 미끄러짐**이다"),
     "note": ("문턱이 **없다** - 지금까지 미끄러짐을 따로 등록한 적이 없다. §5에서 "
              "등록한다. 미끄러짐·스텝·미세 조정을 걸음 수준에서 가르려면 계측이 "
              "필요하다 (§4)")},
    {"id": "S-4", "what": "몸통의 수평 속도와 각속도가 허용 범위 이내",
     "metric": "base_speed_mean · head_rate_rms", "threshold": "0.03 m/s · 0.148 rad/s",
     "lower_is_better": True, "answerable": True,
     "source": "rows.stand30.base_speed_mean · head_rate_rms (D254 등록 문턱)",
     "note": ("**몸통 각속도는 기록되지 않는다** - 머리 링크의 각속도로 대신 본다. "
              "머리는 몸통 위에 붙어 있어 상한 구실을 하지만 같은 양은 아니다")},
    {"id": "S-5", "what": "자세를 유지하면서 정지 명령에 안정적으로 응답",
     "metric": "standstill_reached_s", "threshold": 2.0, "lower_is_better": True,
     "answerable": True,
     "source": "metrics.정지.standstill_reached_s (네 조건 0.5 s 연속)",
     "note": ("그 네 조건의 `feet_airborne_zero`는 **양발 동시 공중**만 금지하므로 "
              "제자리걸음을 거르지 못한다 - S-2를 따로 두는 까닭이다")},
    {"id": "S-6", "what": "회피 명령이 들어오면 즉시 움직일 수 있음",
     "metric": "first_command_to_2cm_s", "threshold": 0.2, "lower_is_better": True,
     "answerable": True,
     "source": "metrics.초기 이동.first_command_to_2cm_s",
     "note": "정지를 좋게 하려다 이 값이 나빠지면 **성공이 아니다** (§3·§4)"},
)
#: `[확실]` 기존 기록으로는 **가를 수 없는** 것들. §4의 계측 설계가 이것을 메운다.
NOT_ANSWERABLE: tuple[dict[str, str], ...] = (
    {"what": "발별 들림 **횟수와 지속시간**",
     "why": ("`both_contact_share`는 비율 하나뿐이다. 발별 접촉 상태의 시계열이 "
             "저장되지 않는다")},
    {"what": "미끄러짐 · 스텝 · 미세 조정의 **걸음 수준 분해**",
     "why": ("걸음별 발 위치·접촉력이 저장되지 않는다. `samples`에 `foot_xy`가 "
             "모이지만 ① `stand30`은 `sample_quantities`를 켜지 않고 ② 켜도 "
             "`payload`를 쓸 때 `samples` 칸이 **버려진다** "
             "(`f4_stand_dodge_eval.py:659`)")},
    {"what": "관절 위치·속도 **진동**",
     "why": "구간 평가가 관절 각·속도의 시계열이나 진동 지표를 적지 않는다"},
    {"what": "**몸통** 각속도",
     "why": "머리 링크 각속도만 적는다"},
    {"what": "미끄러짐의 **방향**",
     "why": ("몸통 좌표에서 어느 쪽으로 표류하는지 알면 자세 치우침인지 잡음인지 "
             "가를 수 있는데, 변위 크기만 남는다")},
)


def condition_problems(rows: Sequence[Mapping[str, Any]] = CONDITIONS) -> list[str]:
    """정의 표의 흠. 여섯 조건이 모두 있고 출처가 적혀 있어야 한다."""
    problems: list[str] = []
    ids = [r["id"] for r in rows]
    if ids != [f"S-{i}" for i in range(1, 7)]:
        problems.append(f"조건이 S-1..S-6이 아니다: {ids}")
    for row in rows:
        for key in ("what", "metric", "source", "note"):
            if not row.get(key):
                problems.append(f"{row['id']}: '{key}'가 비었다")
    return problems


# --------------------------------------------------------------------------- #
# 2. 미끄러짐·스텝·미세 조정의 분해 - 기존 기록으로 되는 만큼
# --------------------------------------------------------------------------- #

def decompose_foot_motion(both_contact_share: Sequence[float],
                          foot_travel_m: Sequence[float],
                          *, contact_full: float = 1.0) -> dict:
    """발 움직임을 **접촉 중 이동(미끄러짐)**과 **들림 있는 환경**으로 가른다.

    왜 이렇게 가를 수 있는가 `[확실]`: `both_contact_share == 1.0`이면 창 내내
    두 발이 모두 닿아 있었다는 뜻이므로(`touching.all`), 그 환경의 `foot_travel_m`은
    **떠서 옮긴 거리가 아니라 닿은 채 움직인 거리**다. 곧 미끄러짐이다.

    **걸음 수준 분해는 못 한다** - 미끄러짐 안에서 '미세 조정'과 '꾸준한 표류'를
    가르려면 걸음별 발 위치가 필요하다 (§4의 M-2).
    """
    if len(both_contact_share) != len(foot_travel_m):
        raise ValueError("환경 수가 다르다")
    pinned = [i for i, v in enumerate(both_contact_share)
              if float(v) >= contact_full]
    lifted = [i for i in range(len(both_contact_share)) if i not in set(pinned)]
    slip = sorted(float(foot_travel_m[i]) for i in pinned)
    out: dict[str, Any] = {
        "n_envs": len(both_contact_share),
        "n_pinned": len(pinned), "n_lifted": len(lifted),
        "lifted_envs": lifted,
        "pinned_share": round(len(pinned) / len(both_contact_share), 6),
        "slip_median_m": round(st.median(slip), 6) if slip else None,
        "slip_p95_m": round(slip[int(0.95 * len(slip))], 6) if slip else None,
        "slip_max_m": round(max(slip), 6) if slip else None,
        "slip_mean_drift_mm_s": (round(st.median(slip) / STAND_WINDOW_S * 1000.0, 4)
                                 if slip else None),
        "lifted_travel_m": [round(float(foot_travel_m[i]), 6) for i in lifted],
        "step_component": ("[모름] - 들림이 있는 환경에서만 생길 수 있고, 그 환경의 "
                           "들림 횟수·지속시간이 기록되지 않는다"),
        "micro_vs_drift": ("[모름] - 미끄러짐 안에서 미세 조정과 꾸준한 표류를 "
                           "가르려면 걸음별 발 위치가 필요하다 (M-2)"),
    }
    for t in (0.005, 0.015, 0.03):
        out[f"slip_over_{t}_m"] = sum(1 for v in slip if v > t)
    return out


# --------------------------------------------------------------------------- #
# 3. 개선 방법 A~D
# --------------------------------------------------------------------------- #

METHODS: tuple[dict[str, Any], ...] = (
    {"id": "A", "what": "기존 PPO 정책의 **정지 보상 조정**",
     "levers": ("`feet_slide`(현재 −0.1 · 접촉 중 발 속도를 벌한다) · "
                "`stand_still_foot_travel`(−0.5) · `stand_still_feet_air`(−0.25)"),
     "targets": "S-3 미끄러짐",
     "pros": ("미끄러짐을 **직접** 겨누는 유일한 저울이 `feet_slide`이고 이미 있다. "
              "관측·행동 인터페이스를 바꾸지 않아 기준 정책과 같은 자로 비교된다"),
     "cons": ("새 PPO 학습이 든다. 그리고 D413의 교훈이 그대로 걸린다 - **정지 "
              "보상을 세게 올리면 회피를 잃는다**(A1 −0.5가 정지를 52 % 망쳤다). "
              "`feet_slide`를 올리면 발을 땅에 붙이려 다리를 굳혀 **회피 반응이 "
              "느려질** 수 있다"),
     "dodge_risk": "높다 - 발을 고정하는 압력이 회피 첫 움직임을 늦춘다",
     "needs_training": True},
    {"id": "B", "what": "**STAND와 DODGE를 구분한 단계별 보상** 설계",
     "levers": "정지 명령일 때만 켜지는 미끄러짐 벌점 + 회피 명령일 때만 켜지는 도달 보상",
     "targets": "S-3 · S-6 동시",
     "pros": ("A의 가장 큰 위험(정지 압력이 회피를 늦춘다)을 **구조로** 끊는다. "
              "f4의 `stand_still_*` 여섯 항이 이미 '정지 명령에서만 듣는' 게이트를 "
              "쓰므로(D406 ㄱ) 같은 틀을 미끄러짐에 확장하면 된다"),
     "cons": ("게이트 경계에서 보상이 계단처럼 바뀌어 전환 구간(명령이 바뀌는 그 "
              "걸음)이 거칠어질 수 있다 - D409에서 `command_step_gap_legs`로 재던 "
              "그 자리다. 새 PPO 학습이 든다"),
     "dodge_risk": "낮다 - 정지 압력이 회피 구간에 걸리지 않는다",
     "needs_training": True},
    {"id": "C", "what": "**안정 정지용 제어기를 따로 두고** 회피 정책으로 전환",
     "levers": "정지 전용 정책 + 회피 전용 정책 + 전환 규칙",
     "targets": "S-1~S-5",
     "pros": "정지와 회피를 따로 최적화할 수 있다",
     "cons": ("**전환 자체가 지연을 만든다.** D408에서 이미 쟀다 - 두 정책을 섞는 "
              "A안(`a_v5stand_v1dodge`)은 전환 걸음의 관절 목표 불연속이 단일 "
              "정책보다 컸다. 그리고 정책이 둘이면 체크포인트·해시·평가가 두 배가 "
              "되고 기준 정책 동결(D421)과 어긋난다. 새 학습도 든다"),
     "dodge_risk": "매우 높다 - 전환 지연이 회피 첫 움직임에 바로 더해진다",
     "needs_training": True},
    {"id": "D", "what": "**R0clip을 그대로 두고** 초기 자세와 명령 입력만 개선",
     "levers": ("초기 관절 자세(`init_state.joint_pos`)·발 간격·정지 명령의 꼴"
                "(계단 대 유지)·접촉 마찰 설정 확인"),
     "targets": "S-3 미끄러짐 (원인이 자세 치우침이면)",
     "pros": ("**학습이 없다.** 기준 정책을 동결한 D421의 결정과 그대로 맞는다. "
              "값을 바꿔도 가중치가 그대로이므로 회피 성능이 **구성상** 바뀌지 않는다"),
     "cons": ("미끄러짐의 원인이 자세가 아니라 정책의 힘 균형이면 **듣지 않는다**. "
              "지금은 원인을 모른다 - 미끄러짐의 **방향**이 기록되지 않았기 때문이다"),
     "dodge_risk": "없다 - 가중치를 바꾸지 않는다",
     "needs_training": False},
)
#: `[확실]` 권하는 순서. 원인을 모르는 채 학습을 돌리지 않는다.
RECOMMENDATION = {
    "first": "D",
    "why_first": ("미끄러짐의 **원인을 아직 모른다**. 방향이 환경마다 같으면 자세 "
                  "치우침이고 D가 듣는다. 무작위면 정책의 힘 균형이고 A·B가 필요하다. "
                  "D는 **학습이 없고** 기준 정책 동결을 깨지 않으므로 먼저 본다"),
    "then": "B",
    "why_then": ("A의 위험(정지 압력이 회피를 늦춘다)을 구조로 끊는 것이 B다. "
                 "D413에서 정지 보상을 세게 올려 회피를 잃은 전례가 있으므로 "
                 "A를 단독으로 돌리지 않는다"),
    "not_now": ["A 단독", "C"],
    "why_not": ("A 단독은 D413의 실패를 되풀이할 위험이 가장 크다. C는 전환 지연이 "
                "회피 첫 움직임에 바로 더해지고 D408에서 이미 불리하게 나왔으며 "
                "기준 정책 동결과 어긋난다"),
}


def method_problems(rows: Sequence[Mapping[str, Any]] = METHODS) -> list[str]:
    problems: list[str] = []
    ids = [r["id"] for r in rows]
    if ids != ["A", "B", "C", "D"]:
        problems.append(f"방법이 A~D가 아니다: {ids}")
    for row in rows:
        for key in ("levers", "targets", "pros", "cons", "dodge_risk"):
            if not row.get(key):
                problems.append(f"{row['id']}: '{key}'가 비었다")
    if not any(not r["needs_training"] for r in rows):
        problems.append("학습이 없는 방법이 하나도 없다 - 먼저 볼 것이 없어진다")
    return problems


# --------------------------------------------------------------------------- #
# 4. 보태야 하는 계측
# --------------------------------------------------------------------------- #

INSTRUMENTS: tuple[dict[str, Any], ...] = (
    {"id": "M-1", "what": "발별 접촉 상태의 **구간 통계**",
     "records": ("발마다 접촉 비율 · 들림 **횟수** · 들림 구간의 최장·중앙값 지속시간"),
     "how": ("`touching`을 발별로 쌓는다(`touching.all` 대신 `touching[:, i]`). "
             "들림 시작·끝을 세는 것은 포화 연속 구간을 세던 `run_now`/`run_max` "
             "꼴을 그대로 쓰면 된다"),
     "fills": ["S-2"], "gpu": False,
     "note": "코드 변경만. 기존 평가를 한 판 다시 돌려야 값이 생긴다"},
    {"id": "M-2", "what": "걸음별 발 위치·접촉력 **요약**",
     "records": ("접촉 중 발 속도의 평균·p95 · 접촉 중 누적 이동거리 · "
                 "몸통 좌표에서의 **표류 방향**(sin·cos) · 발별 법선력 평균"),
     "how": ("`samples`에 이미 `foot_xy`가 모이지만 ① `stand30`이 "
             "`sample_quantities`를 켜지 않고 ② 쓸 때 `samples` 칸이 버려진다. "
             "**시계열을 저장하지 말고 구간 요약만** 누적한다 - 512환경 × 24,000걸음 "
             "시계열은 파일로 남길 양이 아니다"),
     "fills": ["S-3"], "gpu": False,
     "note": ("미끄러짐을 '꾸준한 표류'와 '미세 조정'으로 가르는 핵심이다. "
              "표류 방향이 환경마다 같으면 자세 치우침이다")},
    {"id": "M-3", "what": "관절 위치·속도 **진동 지표**",
     "records": ("관절별 각속도 RMS · 각속도 부호 변화 횟수(진동 횟수) · "
                 "목표각 변화율 RMS"),
     "how": "구간 평가에 누적기를 보탠다 (`f4_clip_audit`의 꼴과 같다)",
     "fills": ["S-4"], "gpu": False,
     "note": "다리가 굳었는지 떨고 있는지를 가른다 - A·B의 부작용을 보는 눈이다"},
    {"id": "M-4", "what": "**몸통** 각속도",
     "records": "`root_ang_vel_w` 크기의 평균·RMS·최대",
     "how": "머리 각속도와 나란히 한 줄 더 쌓는다",
     "fills": ["S-4"], "gpu": False,
     "note": "지금은 머리 각속도로 대신 보고 있다 - 같은 양이 아니다"},
)


def instrument_problems(rows: Sequence[Mapping[str, Any]] = INSTRUMENTS,
                        conditions: Sequence[Mapping[str, Any]] = CONDITIONS
                        ) -> list[str]:
    problems: list[str] = []
    ids = {r["id"] for r in conditions}
    for row in rows:
        if not row.get("records") or not row.get("how"):
            problems.append(f"{row['id']}: 무엇을 재고 어떻게 재는지 적지 않았다")
        for fill in row["fills"]:
            if fill not in ids:
                problems.append(f"{row['id']}: 모르는 조건 {fill}")
        if row["gpu"]:
            problems.append(f"{row['id']}: 계측 설계에 GPU가 들어 있다")
    covered = {f for r in rows for f in r["fills"]}
    for need in ("S-2", "S-3", "S-4"):
        if need not in covered:
            problems.append(f"{need}를 메우는 계측이 없다")
    return problems


# --------------------------------------------------------------------------- #
# 5. 검증 순서와 사전등록
# --------------------------------------------------------------------------- #

STAGES: tuple[dict[str, Any], ...] = (
    {"stage": 1, "what": "초기 STAND 단독 검증",
     "measures": ["S-1", "S-2", "S-3", "S-4", "S-5"],
     "needs": ["M-1", "M-2", "M-3", "M-4"],
     "gate": ("S-1·S-2는 이미 만족한다(511/512). **S-3의 문턱을 여기서 처음 "
              "등록하고** 미끄러짐의 방향·구조를 가른다. 원인이 자세면 D로 간다"),
     "gpu_hours": 0.07, "training": False},
    {"stage": 2, "what": "STAND → DODGE 전환",
     "measures": ["S-6"], "needs": ["M-3"],
     "gate": ("첫 2 cm 0.08875 s와 0.22 m 0.38375 s가 **나빠지지 않아야** 한다. "
              "나빠지면 그 방법은 성공이 아니다"),
     "gpu_hours": 0.07, "training": False},
    {"stage": 3, "what": "DODGE → STAND 복귀",
     "measures": ["S-1", "S-2", "S-3", "S-5"], "needs": ["M-1", "M-2"],
     "gate": "복귀 1.44 s와 복귀 실패율 0이 유지되어야 한다",
     "gpu_hours": 0.07, "training": False},
    {"stage": 4, "what": "STAND → DODGE → STAND 전체 평가",
     "measures": ["S-1", "S-2", "S-3", "S-4", "S-5", "S-6"],
     "needs": ["M-1", "M-2", "M-3", "M-4"],
     "gate": ("여섯 조건을 **동시에** 본다. 정지만 좋아지고 회피가 나빠진 후보는 "
              "**선정하지 않는다**"),
     "gpu_hours": 0.14, "training": False},
    {"stage": 5, "what": "GF 신경회로 연결",
     "measures": ["S-6"], "needs": [],
     "gate": ("D421의 V2·V3가 먼저다. 4단계를 통과한 정책으로만 간다"),
     "gpu_hours": None, "training": False},
)
#: `[확실]` 1단계에서 **자료를 보기 전에** 정할 것. 미끄러짐 문턱은 지금 정한다.
PREREGISTER_STAGE1: dict[str, Any] = {
    "baseline": "R0clip (D421 기준 정책 · 가중치 동결)",
    "envs": 512, "seed": SEED, "window_s": 30.0,
    "final_seed_forbidden": 20271119,
    "slip_threshold_m": 0.015,
    "slip_threshold_why": (
        "[확실] D254가 등록한 정지 창의 발 변위 문턱 0.015 m을 **같은 값으로** "
        "쓴다. 다만 창이 다르다 - D254는 0.5 s 창, 여기는 30 s 창이다. 30 s 창에서 "
        "0.015 m은 평균 표류 0.5 mm/s이고, R0clip의 지금 값은 **중앙값 0.01927 m · "
        "0.642 mm/s로 이 문턱을 넘는다**(377/511 환경). 곧 이 문턱은 '지금 통과하는 "
        "값'이 아니라 **고쳐야 할 목표**로 등록한다"),
    "slip_decision": "접촉 중 발 변위 중앙값 ≤ 0.015 m **그리고** p95 ≤ 0.030 m",
    "lift_free_share_min": 1.0,
    "lift_free_why": ("R0clip이 511/512에서 이미 1.0이므로 **내리지 않는다**. "
                      "제자리걸음을 새로 만드는 방법은 실패로 본다"),
    "dodge_non_regression": {
        "first_command_to_2cm_s_median": 0.08875,
        "clear_0p22_s_median": 0.38375,
        "margin": 1.10,
        "rule": ("회피 지표가 기준 정책 × 1.10을 넘으면 **그 방법은 성공이 아니다** "
                 "- 정지만 좋아진 정책을 고르지 않는다 (지시서 §4)")},
    "forbidden_claims": (
        "[확실] ① '발 이동 중앙값이 작다'만으로 완전 정지를 판정하지 않는다 - "
        "S-1~S-6을 동시에 본다. ② 기존 GF 회피율과 신규 결과를 **같은 실험 조건이 "
        "아니면** 직접 우월성 비교하지 않는다. ③ 1시드 결과를 일반적 우월성으로 "
        "단정하지 않는다"),
}


def stage_problems(rows: Sequence[Mapping[str, Any]] = STAGES) -> list[str]:
    problems: list[str] = []
    nums = [r["stage"] for r in rows]
    if nums != [1, 2, 3, 4, 5]:
        problems.append(f"단계가 1..5가 아니다: {nums}")
    cond_ids = {r["id"] for r in CONDITIONS}
    inst_ids = {r["id"] for r in INSTRUMENTS}
    for row in rows:
        if not row.get("gate"):
            problems.append(f"{row['stage']}단계: 넘어가는 조건이 없다")
        for m in row["measures"]:
            if m not in cond_ids:
                problems.append(f"{row['stage']}단계: 모르는 조건 {m}")
        for need in row["needs"]:
            if need not in inst_ids:
                problems.append(f"{row['stage']}단계: 모르는 계측 {need}")
        if row["training"]:
            problems.append(f"{row['stage']}단계: 학습이 들어 있다 - 승인 범위를 넘는다")
    # 회피 비퇴화 관문이 2·4단계에 있어야 한다
    for stage in (2, 4):
        row = next(r for r in rows if r["stage"] == stage)
        if "S-6" not in row["measures"]:
            problems.append(f"{stage}단계에 S-6(회피 즉시성)이 없다")
    return problems


# --------------------------------------------------------------------------- #
# 분석 묶기
# --------------------------------------------------------------------------- #

def read_baseline(label: str = BASELINE, seed: int = SEED) -> dict:
    path = REPORTS / f"f4_stand_dodge_{label}_val{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    stand = data["rows"]["stand30"]
    m = data["metrics"]
    n = stand["n_envs"]
    bc, ft = stand["both_contact_share"], stand["foot_travel_m"]
    bs, hr = stand["base_speed_mean"], stand["head_rate_rms"]
    dec = decompose_foot_motion(bc, ft)
    ss = m["정지"]["standstill_reached_s"]
    return {
        "source": str(path.relative_to(PROJECT_ROOT)),
        "n_envs": n, "measured_steps": stand["measured_steps"],
        "window_s": stand["measured_steps"] * PHYSICS_DT_S,
        "both_contact_share": {
            "median": round(st.median(bc), 6), "min": round(min(bc), 6),
            "mean": round(st.mean(bc), 6),
            "n_below_1": sum(1 for v in bc if v < 1.0)},
        "foot_decomposition": dec,
        "base_speed_mean": {
            "median": round(st.median(bs), 6),
            "p95": round(sorted(bs)[int(0.95 * n)], 6), "max": round(max(bs), 6),
            "n_over_0p03": sum(1 for v in bs if v > 0.03)},
        "head_rate_rms": {
            "median": round(st.median(hr), 6),
            "p95": round(sorted(hr)[int(0.95 * n)], 6), "max": round(max(hr), 6),
            "n_over_0p148": sum(1 for v in hr if v > 0.148)},
        "standstill_reached_s": {k: ss[k] for k in
                                 ("median", "p95", "max", "n_fail", "n")},
        "airborne_both_count": stand["airborne_both_count"],
        "airborne_share": round(stand["airborne_both_count"]
                                / (n * stand["measured_steps"]), 9),
        "fell": sum(1 for v in stand["fell"] if v),
        "contact_loss": sum(1 for v in stand["contact_loss"] if v),
        "first_command_to_2cm_s_median":
            m["초기 이동"]["first_command_to_2cm_s"]["median"],
        "clear_0p22_s_median": m["회피"]["clear_0p22_s"]["median"],
    }


def verdict(analysis: Mapping[str, Any],
            conditions: Sequence[Mapping[str, Any]] = CONDITIONS,
            slip_threshold_m: float = 0.015) -> list[dict]:
    """여섯 조건을 하나씩 판정한다. 값이 없으면 `None`으로 남긴다 (규칙 5)."""
    dec = analysis["foot_decomposition"]
    rows = []
    for cond in conditions:
        got = passes = None
        if cond["id"] == "S-1":
            got = f"{dec['n_pinned']}/{dec['n_envs']} 환경이 양발 접촉 100 %"
            passes = dec["n_lifted"] <= 1
        elif cond["id"] == "S-2":
            got = (f"들림 있는 환경 {dec['n_lifted']}/{dec['n_envs']} "
                   f"(= 양발 접촉이 1.0 미만인 환경)")
            passes = dec["n_lifted"] <= 1
        elif cond["id"] == "S-3":
            got = (f"접촉 중 발 변위 중앙값 {dec['slip_median_m']} m "
                   f"({dec['slip_mean_drift_mm_s']} mm/s) · "
                   f"> {slip_threshold_m} m 환경 {dec[f'slip_over_{slip_threshold_m}_m']}"
                   f"/{dec['n_pinned']}")
            # 규칙 5 - 못 잰 값은 '미달'이 아니라 **판정 불가**로 남긴다
            passes = (None if dec["slip_median_m"] is None
                      else dec["slip_median_m"] <= slip_threshold_m)
        elif cond["id"] == "S-4":
            got = (f"몸통 속도 0.03 초과 {analysis['base_speed_mean']['n_over_0p03']}"
                   f"/{analysis['n_envs']} · 머리 각속도 0.148 초과 "
                   f"{analysis['head_rate_rms']['n_over_0p148']}/{analysis['n_envs']}")
            passes = (analysis["base_speed_mean"]["n_over_0p03"] == 0
                      and analysis["head_rate_rms"]["n_over_0p148"] == 0)
        elif cond["id"] == "S-5":
            ss = analysis["standstill_reached_s"]
            got = f"도달 중앙값 {ss['median']} s · 실패 {ss['n_fail']}/{ss['n']}"
            passes = ss["median"] <= cond["threshold"] and ss["n_fail"] <= 1
        elif cond["id"] == "S-6":
            got = f"첫 2 cm {analysis['first_command_to_2cm_s_median']} s"
            passes = (analysis["first_command_to_2cm_s_median"]
                      <= cond["threshold"])
        rows.append({"id": cond["id"], "what": cond["what"], "measured": got,
                     "passes": passes, "answerable": cond["answerable"],
                     "note": cond["note"]})
    return rows


def build() -> dict:
    analysis = read_baseline()
    rows = verdict(analysis, slip_threshold_m=
                   PREREGISTER_STAGE1["slip_threshold_m"])
    return {
        "stage": "f4_stand_strict",
        "registered": "D423 (초기 정지 엄격 검증 - 분석·설계·사전등록만)",
        "baseline": BASELINE,
        "baseline_policy": "r0clip (D421 · 가중치 동결)",
        "corrections": {
            "foot_travel_meaning": (
                "[확실] `foot_travel_m`은 **창 시작점 대비 최대 변위**다 - "
                "`foot_base`가 창 시작 걸음에서 한 번 집히고 "
                "`max_t max_발 ||발_xy − 발_xy(시작)||`을 쌓는다. D414 (ㅅ)·D418의 "
                "'천장 없는 누적 경로 길이'는 **틀렸다**. 따라서 파일럿 2차의 "
                "4.73 m는 발이 실제로 그만큼 옮겨간 것이고(몸통 속도 0.162 m/s × "
                "30 s = 4.9 m와 맞는다) **걸어 나간 것**이다"),
            "crossings_not_measured": (
                "[확실] 정지 창에서 `crossings`·`last_lateral_m`은 **측정되지 "
                "않는다** - `base_xy`가 `ref_step`에서만 집히고 `stand30`은 "
                "`ref_segment`를 주지 않는다. D418의 '순 변위 2 cm 넘김 0/86 → "
                "제자리 행진'은 **재지 않은 칸을 0으로 읽은 것**이다 (규칙 5 위반)"),
            "standstill_allows_single_foot_lift": (
                "[확실] 등록된 정지 기준의 `feet_airborne_zero`는 `air_accum += "
                "both_air`로 쌓은 **양발 동시 공중**만 본다. 교대 한 발 들림(=제자리"
                "걸음)은 **통과한다** - S-2를 따로 두는 까닭이다"),
            "d417_d421_untouched": ("[확실] D417~D421의 수치·판정과 D403 논문, "
                                    "기존 체크포인트는 바꾸지 않았다"),
        },
        "conditions": [dict(c) for c in CONDITIONS],
        "condition_problems": condition_problems(),
        "not_answerable": [dict(r) for r in NOT_ANSWERABLE],
        "analysis": analysis,
        "verdict": rows,
        "satisfied": [r["id"] for r in rows if r["passes"]],
        "unsatisfied": [r["id"] for r in rows if r["passes"] is False],
        "undecided": [r["id"] for r in rows if r["passes"] is None],
        "methods": [dict(m) for m in METHODS],
        "method_problems": method_problems(),
        "recommendation": dict(RECOMMENDATION),
        "instruments": [dict(i) for i in INSTRUMENTS],
        "instrument_problems": instrument_problems(),
        "stages": [dict(s) for s in STAGES],
        "stage_problems": stage_problems(),
        "prereg_stage1": dict(PREREGISTER_STAGE1),
        "cost": {
            "analysis_and_code": 0.0,
            "stage1_to_4_gpu_hours": round(
                sum(s["gpu_hours"] for s in STAGES
                    if s["gpu_hours"] is not None), 3),
            "training_runs": 0,
            "note": ("[추정] 구간 평가 512환경 한 판 125 s = 0.035 h에서 환산했다. "
                     "1~4단계는 **기준 정책을 평가만** 하므로 학습이 없다. 방법 "
                     "A·B를 쓰기로 하면 그때 학습 비용을 따로 보고한다"),
            "approval": "[확실] 이번 단계에서는 **아무것도 돌리지 않았다**",
        },
        "note": ("[확실] 기존 기록만 읽었다 - 새 학습도 새 GPU 실행도 없다. "
                 "계측 보탬(M-1~M-4)은 설계만 했고 코드를 바꾸지 않았다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    a = payload["analysis"]
    dec = a["foot_decomposition"]

    print("바로잡은 것")
    for key, text in payload["corrections"].items():
        if key == "d417_d421_untouched":
            continue
        print(f"  - {text[:110]}…")
    print(f"\nR0clip 초기 정지 ({a['n_envs']}환경 · {a['window_s']:.0f} s 창)")
    print(f"  양발 접촉 100 % 환경 {dec['n_pinned']}/{dec['n_envs']} · "
          f"들림 있는 환경 {dec['n_lifted']} {dec['lifted_envs']}")
    print(f"  **접촉 중 발 변위(미끄러짐)** 중앙값 {dec['slip_median_m']} m · "
          f"p95 {dec['slip_p95_m']} · 최대 {dec['slip_max_m']} · "
          f"표류 {dec['slip_mean_drift_mm_s']} mm/s")
    print(f"    > 5 mm {dec['slip_over_0.005_m']}/{dec['n_pinned']} · "
          f"> 15 mm {dec['slip_over_0.015_m']} · > 30 mm {dec['slip_over_0.03_m']}")
    print(f"  몸통 속도 중앙값 {a['base_speed_mean']['median']} m/s (0.03 초과 "
          f"{a['base_speed_mean']['n_over_0p03']}개) · 머리 각속도 중앙값 "
          f"{a['head_rate_rms']['median']} rad/s (0.148 초과 "
          f"{a['head_rate_rms']['n_over_0p148']}개)")
    print(f"  정지 도달 중앙값 {a['standstill_reached_s']['median']} s · 실패 "
          f"{a['standstill_reached_s']['n_fail']}/{a['standstill_reached_s']['n']} · "
          f"낙상 {a['fell']} · 접촉 손실 {a['contact_loss']}")

    print(f"\n{'조건':5} {'판정':6} 무엇 / 측정")
    for row in payload["verdict"]:
        mark = ("만족" if row["passes"] else
                "**미달**" if row["passes"] is False else "판정 불가")
        print(f"  {row['id']:5} {mark:8} {row['what']}")
        print(f"        {row['measured']}")
    print(f"\n만족 {payload['satisfied']} · 미달 {payload['unsatisfied']} · "
          f"판정 불가 {payload['undecided']}")

    print("\n기존 기록으로 가를 수 없는 것")
    for row in payload["not_answerable"]:
        print(f"  - {row['what']}")
    print("\n보태야 하는 계측 (설계만 · GPU 없음)")
    for row in payload["instruments"]:
        print(f"  {row['id']} {row['what']:34} → {row['fills']}")
    print("\n개선 방법")
    for row in payload["methods"]:
        mark = "학습 필요" if row["needs_training"] else "**학습 없음**"
        print(f"  {row['id']} {row['what'][:40]:42} 회피 위험 {row['dodge_risk'][:12]:14} {mark}")
    rec = payload["recommendation"]
    print(f"  → 먼저 **{rec['first']}**, 그 다음 **{rec['then']}**, "
          f"지금 하지 않음 {rec['not_now']}")
    print("\n검증 순서")
    for row in payload["stages"]:
        gpu = "그때 정한다" if row["gpu_hours"] is None else f"{row['gpu_hours']} h"
        print(f"  {row['stage']}단계 {row['what']:26} {gpu:12} {row['measures']}")
    print(f"\n1~4단계 합 {payload['cost']['stage1_to_4_gpu_hours']} GPU h · 학습 "
          f"{payload['cost']['training_runs']}건 · {payload['cost']['approval']}")

    bad = (payload["condition_problems"] + payload["method_problems"]
           + payload["instrument_problems"] + payload["stage_problems"])
    if bad:
        print("\n설계에 흠이 있다:", bad)
        return 1
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
