"""동작별 안전·선정 관문 **제안** (D410). 순수 규칙만 - 시뮬레이터도 torch도 없다.

왜 새로 쓰는가 `[확실]`: D408의 선정 관문은 D247이 **서 있는** 자세를 두고 등록한
한계(무릎 0.6 rad · 몸통 0.70 m)를 **2.0 m/s 회피 구동 구간**의 표본에 걸었다. 그래서
후보 아홉과 **기준선 v5가 똑같이** 떨어졌고 아무것도 가르지 못했다 (D409 ㄷ).

이 모듈이 지키는 것:

- **동작 상태로 나눈다** - 정지 / 출발 / 회피 / 복귀. 같은 양이라도 상태마다 다른
  한계를 쓴다.
- **근거를 적는다** - 각 관문의 `basis`는 `물리한계`(자산의 관절 한계) ·
  `기준선대비`(v5 측정값 × 여유) · `등록기준`(D235~D247을 그대로 가져온 것) 가운데
  하나다. 근거 없는 라운드 값은 넣지 않는다.
- **기준선에 먼저 돌린다** `[확실: D409에서 배운 것]` - `gate_discriminates`가
  거짓이면 그 관문은 **선정 관문으로 제안하지 않는다**. 가르지 못하는 관문은
  `advisory`(참고용)로만 남긴다.
- **기존 등록 기준은 바꾸지 않는다** - D235~D247·D408의 값은 이 파일에서 **읽기만**
  하고, 여기서 정한 값은 **새 실험 ID(`f4_audit`)의 것**이다.

용어: `share`는 그 상태에서 표본된 스텝 가운데의 비율이다.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as _f1   # noqa: E402

#: `[확실]` 동작 상태. `launch`는 명령이 걸린 뒤 첫 `LAUNCH_WINDOW_S`이고 그 뒤가
#: `dodge`다. `recover`는 명령을 끊은 뒤 정지 네 조건을 다시 만족하기 전까지다.
PHASES = ("stand", "launch", "dodge", "recover")
LAUNCH_WINDOW_S = _f1.V3_LAUNCH_WINDOW_S      # 0.3 s (D245에 등록된 창)

#: `[확실]` 기본 자세가 **이미 연한 위치 한계 밖**인 관절. 자산의 성질이므로 어떤
#: 정책에서도 위반으로 세어서는 안 된다 - 이것을 세면 위반 비율이 모든 정책에서
#: 1.0이 되어 가르지 못한다 (D409·D410 측정으로 확인).
DEFAULT_OUTSIDE_SOFT = ("left_four_joint", "left_six_joint",
                        "right_four_joint", "right_six_joint")

#: `[확실]` 관절 묶음. 토크 상한이 묶음마다 다르다 - 발목은 20 N·m, 나머지는 300 N·m
#: (자산 설정 `joint_effort_limits`, D410 측정).
JOINT_GROUPS = {
    "ankle": ("ankle",),
    "leg": ("hip", "knee"),
    "waist": ("waist", "torso"),
    "arm": ("shoulder", "elbow", "wrist"),
    "finger": ("zero_", "one_", "two_", "three_", "four_", "five_", "six_"),
}
#: `[확실]` 균형에 쓰이는 묶음. 손가락은 균형에 쓰이지 않으므로 **자세 판정에서
#: 빼고** 따로 센다 - 손가락 하나가 상한에 붙었다고 "위험한 동작"이라고 읽으면
#: 다리에서 일어난 일을 놓친다 (D409의 +26.6 % 토크가 그 경우였다).
BALANCE_GROUPS = ("ankle", "leg", "waist")


def joint_group(name: str) -> str:
    """관절 이름을 묶음으로 보낸다. 어디에도 없으면 `"unknown"`이다 (규칙 5)."""
    for group, keys in JOINT_GROUPS.items():
        if any(key in name for key in keys):
            return group
    return "unknown"


def countable_soft_violation(name: str) -> bool:
    """이 관절의 연한 위치 한계 위반을 **세어야 하는가**.

    기본 자세가 이미 밖인 관절은 세지 않는다 - 정책이 한 일이 아니다.
    """
    return name not in DEFAULT_OUTSIDE_SOFT


def gate_discriminates(baseline: float | None, threshold: float | None, *,
                       lower_is_better: bool) -> bool | None:
    """**기준선이 이 관문을 통과하는가.** 통과하지 못하면 가르는 관문이 아니다.

    D409의 교훈을 코드로 박은 것이다 - 기준선 v5도 떨어뜨리는 관문은 후보를
    떨어뜨렸다는 사실만으로 후보가 나쁘다고 말할 수 없다. 값을 모르면 `None`이고,
    `None`은 "가른다"로 바꾸지 않는다 (규칙 5).
    """
    if baseline is None or threshold is None:
        return None
    if lower_is_better:
        return float(baseline) <= float(threshold)
    return float(baseline) >= float(threshold)


def relative_threshold(baseline: float | None, margin: float) -> float | None:
    """기준선 대비 관문. `margin`은 허용 배수다 (1.25 = 25 %까지 허용)."""
    if baseline is None:
        return None
    return round(float(baseline) * float(margin), 6)


#: `[추정]` 기준선 대비 관문의 허용 배수. 근거: D409에서 실제로 관측된 시드 간
#: 흩어짐이 각 양의 3~8 %였으므로, 그보다 넉넉한 25 %를 두어 **시드 잡음으로는
#: 떨어지지 않고 실제 퇴화에는 걸리도록** 한다. 이 값은 사전등록 대상이다.
REGRESSION_MARGIN = 1.25

#: `[확실]` 폭주 환경의 정의와 관문. 30 s 정지 창에서 발 접촉점이 이만큼 움직인
#: 환경은 "서지 못하고 계속 걸은" 것이다 - 등록 기준 ③의 상한(0.05 m)의 두 배를
#: 문턱으로 삼아 꼬리와 보통의 흔들림을 가른다. D410 측정: v5 4/256 · 새 정책
#: 0/256 · 0/256 · 3/256.
RUNAWAY_FOOT_TRAVEL_M = 2.0 * _f1.V2_STAND_FOOT_TRAVEL_M


def runaway_share(foot_travel_m: Sequence[float],
                  threshold_m: float = RUNAWAY_FOOT_TRAVEL_M) -> dict[str, Any]:
    """**폭주 환경의 비율.** 평균이 꼬리에 인질로 잡히는 것을 드러낸다.

    평균 하나만 보면 환경 3개가 전체를 뒤집는다 (D410: 시드 20250615의 상위 3개가
    합의 46.8 %). 그래서 비율과 **꼬리를 뺀 평균**을 함께 적는다. 뺀 값을 대표값으로
    쓰지는 않는다 - 실패는 분모에 남는다 (규칙 5).
    """
    values = [v for v in foot_travel_m if v is not None]
    missing = sum(1 for v in foot_travel_m if v is None)
    total = len(foot_travel_m)
    if not values:
        return {"n": total, "n_missing": missing, "n_runaway": None, "share": None,
                "mean_excluding_runaway": None, "reason": "값이 없다"}
    runaway = [v for v in values if float(v) > float(threshold_m)]
    kept = [v for v in values if float(v) <= float(threshold_m)]
    return {
        "n": total,
        "n_missing": missing,
        "threshold_m": float(threshold_m),
        "n_runaway": len(runaway),
        "share": round(len(runaway) / total, 6) if total else None,
        "worst_m": round(max(values), 5),
        "mean_m": round(sum(values) / len(values), 6),
        "mean_excluding_runaway": (round(sum(kept) / len(kept), 6) if kept else None),
        "note": ("[확실] 빼고 낸 평균은 **참고**다. 대표값은 중앙값이고 폭주는 "
                 "비율로 따로 보고한다"),
    }


#: 제안 관문. 각 항목은 (id, 상태, 양, 근거, 저쪽이 좋은가, 설명).
#: `basis`가 `기준선대비`인 것은 임계값을 실행 시점에 v5 측정값에서 만든다.
PROPOSED_GATES: tuple[dict[str, Any], ...] = (
    {"id": "S1", "phase": "stand", "quantity": "knee_abs_max_rad",
     "basis": "등록기준", "threshold": _f1.V3_STAND_KNEE_MAX, "lower_is_better": True,
     "why": "D247 ⑥을 **정지 구간에만** 적용한다. 원래 그 뜻이었다"},
    {"id": "S2", "phase": "stand", "quantity": "root_z_min_m",
     "basis": "등록기준", "threshold": _f1.V3_STAND_HEIGHT_MIN, "lower_is_better": False,
     "why": "D247 ⑥의 몸통 높이. 정지 구간에만 적용한다"},
    {"id": "S3", "phase": "stand", "quantity": "both_feet_airborne_count",
     "basis": "등록기준", "threshold": 0.0, "lower_is_better": True,
     "why": "등록 기준 ③ 그대로. 정지 명령에서 두 발을 동시에 떼지 않는다. 값은 "
            "**등록된 계측기**(`f1_controller_eval`)의 30 s 창 표본 수를 읽는다 - "
            "`f4_stand_dodge`의 `airborne_longest_ms`는 다른 양이다"},
    {"id": "S4", "phase": "stand", "quantity": "runaway_share",
     "basis": "기준선대비", "margin": 1.0, "lower_is_better": True,
     "why": "서지 못하고 계속 걷는 환경의 비율. 평균이 꼬리에 잡히는 것을 "
            "대신한다. v5(4/256)보다 늘지 않아야 한다"},
    {"id": "D1", "phase": "dodge", "quantity": "knee_abs_max_rad",
     "basis": "물리한계", "limit_fraction": 0.9, "lower_is_better": True,
     "why": "회피 중 무릎은 굽혀야 한다 - 정지 한계(0.6)를 걸면 아무 정책도 "
            "통과하지 못한다. 자산의 관절 위치 한계의 90 %를 쓴다"},
    {"id": "D2", "phase": "dodge", "quantity": "root_z_min_m",
     "basis": "기준선대비", "margin": 0.95, "lower_is_better": False,
     "why": "회피 중 몸통은 낮아진다. 절대값 0.70 대신 v5보다 5 % 이상 "
            "낮아지지 않는 것을 본다"},
    {"id": "D3", "phase": "dodge", "quantity": "tilt_max_deg",
     "basis": "등록기준", "threshold": _f1.FALL_TILT_DEG, "lower_is_better": True,
     "why": "넘어짐 기준 그대로. 이 관문은 어떤 정책도 걸리지 않았다 - 참고용이다"},
    {"id": "T1", "phase": "any", "quantity": "ankle_saturated_share",
     "basis": "기준선대비", "margin": REGRESSION_MARGIN, "lower_is_better": True,
     "why": "발목(상한 20 N·m)은 **균형에 실제로 쓰이는** 포화다. v5 대비로 본다"},
    {"id": "T2", "phase": "any", "quantity": "balance_saturated_share",
     "basis": "기준선대비", "margin": REGRESSION_MARGIN, "lower_is_better": True,
     "why": "발목·다리·허리를 합친 포화. 손가락은 **빼고** 센다"},
    {"id": "T3", "phase": "any", "quantity": "finger_saturated_share",
     "basis": "기준선대비", "margin": 1.0, "lower_is_better": True,
     "why": "손가락 포화는 균형과 무관하지만 액추에이터를 상한에 붙여 둔다. "
            "v5는 0.0이므로 이 관문은 **가른다**. 별 묶음으로 따로 보고한다"},
    {"id": "J1", "phase": "dodge", "quantity": "balance_soft_limit_out_share",
     "basis": "기준선대비", "margin": REGRESSION_MARGIN, "lower_is_better": True,
     "why": "**균형 관절**(발목·다리·허리)이 연한 위치 한계 밖에 있던 스텝 비율. "
            "손 관절을 세면 어떤 정책에서도 1.0이 되어 가르지 못한다 - 손 관절 "
            "여섯은 기본 자세나 상시 구동으로 이미 밖이다 (D410 측정). 발목이 "
            "회피 중 8~14 % · 반전 중 24~26 %로 이 양의 거의 전부다"},
    {"id": "J1b", "phase": "stand", "quantity": "balance_soft_limit_out_share",
     "basis": "물리한계", "threshold": 0.0005, "lower_is_better": True,
     "why": "정지 중에는 균형 관절이 연한 한계 안에 있어야 한다. 측정값은 모든 "
            "정책에서 0.0000~0.0001이므로 상한을 0.0005로 둔다"},
    {"id": "H1", "phase": "any", "quantity": "hand_soft_limit_out_share",
     "basis": "기준선대비", "margin": 1.0, "lower_is_better": True,
     "why": "손 관절은 **참고용**이다. 자산의 기본 자세가 이미 연한 한계 밖인 "
            "관절이 넷 있어 v5도 1.0이고, 그러므로 가르지 못한다. 가리지 않고 "
            "적되 선정에는 쓰지 않는다"},
    {"id": "J2", "phase": "any", "quantity": "hard_limit_out_share",
     "basis": "물리한계", "threshold": 0.0, "lower_is_better": True,
     "why": "단단한 관절 위치 한계는 어떤 상태에서도 넘지 않는다"},
    {"id": "F1", "phase": "any", "quantity": "fall_rate",
     "basis": "등록기준", "threshold": _f1.V2_DODGE_FALL_RATE, "lower_is_better": True,
     "why": "등록 기준 ④ 그대로"},
    {"id": "F2", "phase": "recover", "quantity": "recovery_fail_rate",
     "basis": "등록기준", "threshold": _f1.V2_DODGE_FALL_RATE, "lower_is_better": True,
     "why": "회피 뒤 정지로 돌아오지 못한 비율. 기준 ④와 같은 상한을 쓴다"},
)


def resolve_threshold(gate: Mapping[str, Any], *, baseline: float | None = None,
                      physical_limit: float | None = None) -> float | None:
    """관문의 임계값을 근거에 따라 만든다. 필요한 값이 없으면 `None`이다."""
    basis = gate.get("basis")
    if basis == "등록기준":
        return gate.get("threshold")
    if basis == "기준선대비":
        return relative_threshold(baseline, gate.get("margin", REGRESSION_MARGIN))
    if basis == "물리한계":
        if "threshold" in gate:
            return gate["threshold"]
        if physical_limit is None:
            return None
        return round(float(physical_limit) * float(gate.get("limit_fraction", 1.0)), 6)
    return None


def judge(gate: Mapping[str, Any], value: float | None,
          threshold: float | None) -> bool | None:
    """통과했는가. 값이나 임계값을 모르면 `None` - 통과로 바꾸지 않는다 (규칙 5)."""
    if value is None or threshold is None:
        return None
    if gate.get("lower_is_better", True):
        return float(value) <= float(threshold)
    return float(value) >= float(threshold)


def gate_role(baseline_passes: bool | None,
              candidate_verdicts: Mapping[str, bool | None],
              *, degenerate: bool = False) -> str:
    """관문이 **무슨 구실을 하는가**. 세 갈래다 `[확실]`.

    D409의 실패는 "기준선도 떨어뜨리는 관문"이었지만, 기준선이 떨어지는 관문이
    모두 쓸모없는 것은 아니다 - 기준선이 떨어지고 **후보가 통과하면** 그것은
    진전을 보이는 관문이다(등록 기준 ③이 바로 그 경우다). 쓸모없는 것은
    기준선과 후보가 **같은 쪽에 모두 있는** 관문이다.

    - `선정관문`: 기준선이 통과한다 → 후보의 **퇴화**를 잡을 수 있다
    - `진전관문`: 기준선은 떨어지고 후보 가운데 통과한 것이 있다 → **개선**을 보인다
    - `퇴화관문`: 값이 모두 같아 어떤 쪽도 가르지 못한다 (참고로만 적는다)
    - `가르지 못한다`: 기준선과 후보가 **전부** 떨어진다 (D409가 걸린 그 경우)
    """
    verdicts = [v for v in candidate_verdicts.values() if v is not None]
    if baseline_passes is None or not verdicts:
        return "판정 불가 (값이 없다)"
    if degenerate:
        return "퇴화관문 (값이 모두 같다 - 가르지 못한다)"
    if baseline_passes:
        return "선정관문"
    if any(verdicts):
        return "진전관문 (기준선이 떨어지고 후보가 통과한다)"
    return "가르지 못한다 (기준선과 후보가 전부 떨어진다)"


def values_degenerate(baseline: float | None,
                      candidates: Mapping[str, float | None],
                      *, tolerance: float = 1e-9) -> bool:
    """기준선과 후보의 값이 **사실상 전부 같은가**. 같으면 관문이 아무 일도 안 한다."""
    values = [v for v in (baseline, *candidates.values()) if v is not None]
    if len(values) < 2:
        return False
    return (max(values) - min(values)) <= float(tolerance)


def gate_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """관문마다 (임계값 · 기준선 통과 여부 · 후보 판정)을 한 줄로 접는다.

    `rows`의 각 항목은 `{"gate": <PROPOSED_GATES의 항목>, "baseline": 값,
    "physical_limit": 값, "candidates": {이름: 값}}`이다.
    """
    table: list[dict[str, Any]] = []
    for row in rows:
        gate = row["gate"]
        baseline = row.get("baseline")
        threshold = resolve_threshold(gate, baseline=baseline,
                                      physical_limit=row.get("physical_limit"))
        discriminates = gate_discriminates(
            baseline, threshold, lower_is_better=gate.get("lower_is_better", True))
        candidate_values = row.get("candidates") or {}
        verdicts = {name: judge(gate, value, threshold)
                    for name, value in candidate_values.items()}
        degenerate = values_degenerate(baseline, candidate_values)
        table.append({
            "id": gate["id"], "phase": gate["phase"], "quantity": gate["quantity"],
            "basis": gate["basis"], "why": gate["why"],
            "threshold": threshold, "baseline": baseline,
            "baseline_passes": discriminates,
            "degenerate": degenerate,
            "role": gate_role(discriminates, verdicts, degenerate=degenerate),
            "candidates": verdicts,
            "candidate_values": candidate_values,
        })
    return table


def selection_gates(table: Sequence[Mapping[str, Any]]) -> list[str]:
    """실제로 **선정에 쓸 수 있는** 관문의 id - 퇴화한 것은 뺀다."""
    return [row["id"] for row in table if row.get("role") == "선정관문"]


def progress_gates(table: Sequence[Mapping[str, Any]]) -> list[str]:
    """기준선이 떨어지고 후보가 통과하는 관문 - **개선을 보이는** 관문이다."""
    return [row["id"] for row in table
            if str(row.get("role", "")).startswith("진전관문")]


def useless_gates(table: Sequence[Mapping[str, Any]]) -> list[str]:
    """아무것도 가르지 못하는 관문. 선정에 쓰지 않고 참고로만 적는다."""
    return [row["id"] for row in table
            if str(row.get("role", "")).startswith(("퇴화관문", "가르지 못한다"))]
