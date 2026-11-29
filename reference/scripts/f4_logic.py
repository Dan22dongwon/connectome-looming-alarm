"""Stand-to-Dodge 반사 정책의 **순수 규칙** (D404 · D405 · D406).

여기에는 시뮬레이터도 torch도 들어오지 않는다 - 지표의 정의 · 단계 통과 기준 · GF 입력
구분 · 보상 게이트 규칙만 있고, Isaac 쪽 텐서 구현이 **같은 값을 내는지** 시험이 맞대
본다(`tests/test_f4_logic.py`). `f1_logic`과 같은 방식이다.

지켜야 하는 규칙 두 개를 코드로 박아 둔다:

- **규칙 5**: 실패·결측은 0으로 메우지 않고 **분모에 남긴다** (`distribution`).
- **규칙 6**: 목표 수치는 **목표**로만 적는다 - `RESEARCH_TARGETS`는 판정에 쓰지 않고
  `phase_verdict`는 **측정된 기준선**과만 견준다.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as _f1            # noqa: E402

# --------------------------------------------------------------------------- #
# 1. 정지 판정 - D254의 네 조건을 **그대로** 쓴다
# --------------------------------------------------------------------------- #
#: `[확실]` 창 하나의 길이와 네 문턱. 값은 **`f1_logic`에서 가져온다** - 두 곳에 적어
#: 두면 갈라지고, 갈라지면 과거 측정(`results/f1/f1_settle_length_*.json`)과 견줄 수
#: 없다. 몸통 속도만 0이라고 통과시키지 않는다(지시서 8절).
STANDSTILL = {
    "window_s": _f1.STANDING_WINDOW_S,
    "foot_travel_m": _f1.STANDING_FOOT_TRAVEL_M,
    "base_speed_m_s": _f1.STANDING_BASE_SPEED_M_S,
    "head_rate_rms_rad_s": _f1.STANDING_HEAD_RATE_RAD_S,
    "feet_airborne_count": 0,
}

#: `[확실]` 접지로 보는 접촉력 (N). `f1_settle_length.py`·`f1_controller_eval.py`와 같다.
CONTACT_TOL_N = 1.0

#: `[확실]` 정지 명령으로 보는 명령 크기. 재고 보상 커널의 게이트와 같은 값이고
#: (`cmd_norm > 0.1`, isaaclab_tasks_experimental/core/velocity/mdp/rewards.py:114)
#: `f1_logic`이 같은 상수를 들고 있다.
STAND_COMMAND_THRESHOLD = _f1.STAND_COMMAND_THRESHOLD


def standstill_conditions(foot_travel_m, base_speed_m_s, head_rate_rms,
                          feet_airborne_count) -> dict[str, bool | None]:
    """네 조건을 **따로** 돌려준다. 값이 없으면 그 조건은 `None`이다 (규칙 5)."""
    def _le(value, limit):
        return None if value is None else bool(float(value) <= float(limit))

    return {
        "foot_travel": _le(foot_travel_m, STANDSTILL["foot_travel_m"]),
        "base_speed": _le(base_speed_m_s, STANDSTILL["base_speed_m_s"]),
        "head_rate": _le(head_rate_rms, STANDSTILL["head_rate_rms_rad_s"]),
        "feet_airborne_zero": (None if feet_airborne_count is None
                               else int(feet_airborne_count) == 0),
    }


def standstill_ok(foot_travel_m, base_speed_m_s, head_rate_rms,
                  feet_airborne_count) -> bool | None:
    """네 조건을 **모두** 만족하는가. 하나라도 모르면 `None`(판정 불가)."""
    values = list(standstill_conditions(foot_travel_m, base_speed_m_s, head_rate_rms,
                                        feet_airborne_count).values())
    if any(v is None for v in values):
        return None
    return all(values)


# --------------------------------------------------------------------------- #
# 2. 분포 - 평균만 적지 않는다 (지시서 8절)
# --------------------------------------------------------------------------- #
def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """선형 보간 분위수. numpy 없이 쓴다 (이 모듈은 의존성이 없다)."""
    if not sorted_values:
        raise ValueError("빈 목록의 분위수는 없다")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = float(q) * (len(sorted_values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(sorted_values[int(position)])
    weight = position - low
    return float(sorted_values[low]) * (1.0 - weight) + float(sorted_values[high]) * weight


def distribution(values: Iterable[Any]) -> dict[str, Any]:
    """평균 · 중앙값 · p95 · 최솟값 · 최댓값 + **실패 수와 실패율** (규칙 5).

    `None`과 유한하지 않은 값(NaN·inf)은 **실패**로 세고 분모에 남긴다 - 0으로 메우지
    않는다. 성공이 하나도 없으면 통계는 전부 `None`이고 `fail_rate`는 1.0이다.
    """
    raw = list(values)
    good: list[float] = []
    n_fail = 0
    for v in raw:
        if v is None:
            n_fail += 1
            continue
        number = float(v)
        if not math.isfinite(number):
            n_fail += 1
            continue
        good.append(number)
    good.sort()
    n = len(raw)
    return {
        "n": n,
        "n_ok": len(good),
        "n_fail": n_fail,
        "fail_rate": (None if n == 0 else round(n_fail / n, 6)),
        "mean": (None if not good else sum(good) / len(good)),
        "median": (None if not good else _quantile(good, 0.5)),
        "p95": (None if not good else _quantile(good, 0.95)),
        "min": (None if not good else good[0]),
        "max": (None if not good else good[-1]),
    }


# --------------------------------------------------------------------------- #
# 3. 지시서 8절의 여덟 묶음 - 이름을 코드 한 곳에 둔다
# --------------------------------------------------------------------------- #
#: `[확실]` (묶음, 지표 이름들). 평가 보고는 이 구조를 그대로 따른다.
METRIC_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("정지", ("foot_contact_keep_rate", "foot_travel_m")),
    ("자세", ("base_speed_m_s", "head_rate_rms_rad_s")),
    ("반응", ("alarm_to_first_command_s",)),
    ("초기 이동", ("first_command_to_2cm_s",)),
    ("회피", ("clear_0p22_s", "clear_0p37_s")),
    ("균형", ("fall_rate", "contact_loss_rate", "reversal_fall_rate")),
    ("복귀", ("recovery_to_standstill_s",)),
    ("종합", ("avoid_rate", "false_alarm_travel_m")),
    #: 지시서 6절(정책 안전성 점검). 정지 성능이 좋아져도 **여기가 나빠지면
    #: 최종 성공으로 적지 않는다**.
    ("안전", ("torque_abs_max_nm", "knee_abs_max_rad", "ankle_abs_max_rad",
              "root_z_min_m", "tilt_max_deg", "soft_limit_violation_share",
              "command_step_gap_legs_rad")),
)

#: `[확실]` 회피 도달을 재는 거리 (m, 지시서 6절). 0.22는 주 조건 조준 0.15의 실측
#: 필요 변위이고 0.37은 중앙 조준의 실측 필요 변위다 (`reports/f1_clear_need.json`).
CLEAR_DISTANCES_M = (0.22, 0.37)


def metric_names() -> tuple[str, ...]:
    """여덟 묶음의 지표 이름 전부 (중복 없음)."""
    out: list[str] = []
    for _, names in METRIC_GROUPS:
        for name in names:
            if name not in out:
                out.append(name)
    return tuple(out)


def report_problems(report: Mapping[str, Any]) -> list[str]:
    """평가 보고가 여덟 묶음을 **빠짐없이** 담았는지, 각 칸이 분포인지 본다."""
    problems: list[str] = []
    for group, names in METRIC_GROUPS:
        block = report.get(group)
        if not isinstance(block, Mapping):
            problems.append(f"묶음 {group!r}이 없다")
            continue
        for name in names:
            cell = block.get(name)
            if cell is None:
                problems.append(f"{group}/{name}이 없다")
                continue
            if not isinstance(cell, Mapping):
                problems.append(f"{group}/{name}이 분포가 아니다")
                continue
            for key in ("mean", "median", "p95", "n", "n_fail", "fail_rate"):
                if key not in cell:
                    problems.append(f"{group}/{name}에 {key}가 없다")
    return problems


# --------------------------------------------------------------------------- #
# 4. A안(분리형) - 전환의 **불연속**을 재는 규칙
# --------------------------------------------------------------------------- #
#: `[확실]` 행동 저울과 기준 자세 적용 방식. 재고 설정이 그대로다
#: (`JointPositionActionCfg(scale=0.5, use_default_offset=True)`,
#: velocity_env_cfg.py:155) → 관절 목표[rad] = 기본 자세 + 0.5 × 행동.
ACTION_SCALE = 0.5


def joint_target_gap_rad(delta_action: Sequence[float],
                         scale: float = ACTION_SCALE) -> dict[str, float]:
    """같은 관측에서 두 정책의 행동 차 → **관절 목표각의 불연속**(rad).

    A안의 핵심 질문 "전환할 때 관절 목표가 불연속으로 변하는가"를 수치로 만든다.
    저울을 곱해 **라디안**으로 적는다 - 행동 단위로 적으면 크기를 읽을 수 없다.
    """
    values = [abs(float(v)) * float(scale) for v in delta_action]
    if not values:
        raise ValueError("행동 차가 비었다")
    return {
        "l_inf_rad": max(values),
        "l2_rad": math.sqrt(sum(v * v for v in values)),
        "mean_abs_rad": sum(values) / len(values),
        "n_joints": len(values),
        "scale": float(scale),
    }


#: `[추정]` 한 정책 스텝(50 Hz = 0.02 s) 안에 관절이 PD로 따라갈 수 있다고 보는 목표
#: 변화량의 눈금. **판정선이 아니라 읽기 눈금**이다 - 실제 추종 가능성은 토크 한계와
#: 이득에 달려 있어 이 모듈만으로는 알 수 없다 `[모름]`.
SWITCH_GAP_SCALE_RAD = 0.10


def switch_reading(gap: Mapping[str, float],
                   scale_rad: float = SWITCH_GAP_SCALE_RAD) -> str:
    """불연속의 크기를 말로 적는다. **합격·불합격을 정하지 않는다** (D405 ㄷ)."""
    value = float(gap["l_inf_rad"])
    if value <= 0.25 * float(scale_rad):
        return "작다 - 가중치 교체가 관절 목표를 거의 흔들지 않는다"
    if value <= float(scale_rad):
        return "눈금 안 - 한 스텝 안에서 따라갈 수 있는지는 토크·이득에 달렸다 `[불확실]`"
    return "눈금 밖 - 전환 순간 관절 목표가 크게 튄다"


# --------------------------------------------------------------------------- #
# 5. GF 입력 구분 - 회로에 **없는** 정보를 회로의 능력으로 취급하지 않는다 (D406 ㄷ)
# --------------------------------------------------------------------------- #
#: `[확실]` GF 출력에 **실제로 있는** 것. 20 ms 창의 출력 뉴런 발화 수 벡터
#: (`src/circuit/online.py:91`)와 그것을 적합한 경보 점수·걸쇠
#: (`scripts/f3_closed_loop.py:463-478`).
GF_SIGNALS = ("gf_window_spike_counts", "gf_spike_rate_hz", "alarm_score",
              "alarm_latched")

#: `[확실]` GF 출력에 **없는** 것 - 쓰려면 **별도 추정기 입력**으로 이름을 붙인다.
#: 방위는 적합된 해독기가 내고, 거리·충돌까지 남은 시간은 회로가 내지 않는다.
ESTIMATOR_SIGNALS = ("bearing_deg", "bearing_sin_cos", "time_to_contact_s",
                     "distance_m", "angular_size_deg", "angular_size_rate")

#: `[확실]` 로봇이 자기 몸에서 읽는 것 - 회로와 무관하다.
PROPRIOCEPTION_SIGNALS = ("base_lin_vel", "base_ang_vel", "projected_gravity",
                          "joint_pos", "joint_vel", "last_action",
                          "feet_contact", "base_height", "command")


def classify_input(name: str) -> str:
    """입력 이름 → `"gf"` · `"estimator"` · `"proprioception"` · `"unknown"`.

    모르는 이름을 **아무 쪽으로도 밀어 넣지 않는다** (규칙 2) - `"unknown"`으로 두고
    `input_contract_problems`가 멈추게 한다.
    """
    key = str(name)
    if key in GF_SIGNALS:
        return "gf"
    if key in ESTIMATOR_SIGNALS:
        return "estimator"
    if key in PROPRIOCEPTION_SIGNALS:
        return "proprioception"
    return "unknown"


def input_contract_problems(names: Iterable[str]) -> list[str]:
    """정책 입력 목록이 규칙을 지키는가.

    (ㄱ) 모르는 이름이 있으면 멈춘다. (ㄴ) 추정기 입력이 있으면 **그 사실을 적어야
    한다**는 문장을 돌려준다 - 금지가 아니라 **분리 표기 의무**다(지시서 5절).
    """
    problems: list[str] = []
    seen = list(names)
    for name in seen:
        kind = classify_input(name)
        if kind == "unknown":
            problems.append(f"입력 {name!r}의 출처를 모른다 - GF·추정기·자기수용 중 "
                            "어디인지 적어야 한다")
    estimators = [n for n in seen if classify_input(n) == "estimator"]
    if estimators:
        problems.append("추정기 입력을 쓴다 - 보고에 **GF 출력이 아니라 별도 추정기**라고 "
                        f"적어야 한다: {sorted(estimators)}")
    return problems


#: `[확실]` 비교는 세 단으로만 한다 (D406 ㄷ). 이름과 입력을 함께 못 박는다.
COMPARISON_TIERS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("①", "이진 경보 + 좌우 회피 (지금 쓰는 구조)",
     ("alarm_latched", "bearing_sin_cos")),
    ("②", "GF 경보 + 기존 회피 정책",
     ("alarm_latched", "bearing_sin_cos")),
    ("③", "GF 연속 출력 + 통합 회피 정책",
     ("gf_window_spike_counts", "alarm_score", "bearing_sin_cos")),
)


# --------------------------------------------------------------------------- #
# 6. 보상 게이트 - 정지 항과 민첩성 항이 **같은 상태에서 함께 듣지 않는다** (D406 ㄱ)
# --------------------------------------------------------------------------- #
def gate_standing(command_xy: Sequence[float],
                  threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """정지 명령이면 1.0, 아니면 0.0."""
    magnitude = math.sqrt(sum(float(v) ** 2 for v in command_xy))
    return 1.0 if magnitude < float(threshold) else 0.0


def gate_dodging(command_xy: Sequence[float],
                 threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """회피 명령이면 1.0, 아니면 0.0. `gate_standing`과 **배타적**이다."""
    return 1.0 - gate_standing(command_xy, threshold)


def gates_partition(command_xy: Sequence[float],
                    threshold: float = STAND_COMMAND_THRESHOLD) -> bool:
    """두 게이트의 합이 정확히 1인가 - 어느 상태에서도 둘이 함께 듣지 않는다."""
    total = gate_standing(command_xy, threshold) + gate_dodging(command_xy, threshold)
    return abs(total - 1.0) < 1e-12


def standing_head_rate_penalty(head_ang_vel_rad_s: float,
                               command_xy: Sequence[float],
                               threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """정지 명령일 때 **머리 각속도의 크기**. 명령이 있으면 0이다 (D406 신규).

    카메라 흔들림의 지표를 보상에 직접 넣는 항이다 - 정지 네 조건의 하나가 머리 각속도
    RMS이므로 그 양을 그대로 벌한다. 회피 중에는 0이어서 동작을 늦추지 않는다.
    """
    return abs(float(head_ang_vel_rad_s)) * gate_standing(command_xy, threshold)


def standing_both_feet_contact_reward(contacts: Sequence[bool],
                                      command_xy: Sequence[float],
                                      threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """정지 명령일 때 **두 발이 다 닿아 있으면** 1.0, 아니면 0.0 (D406 신규).

    **양 보상이고 제약이 아니다** - 발을 떼면 0을 받을 뿐 벌점을 받지 않으므로 외란이나
    회피에 필요한 스텝을 막지 않는다 (지시서 4절).
    """
    if not list(contacts):
        raise ValueError("접지 목록이 비었다")
    both = 1.0 if all(bool(c) for c in contacts) else 0.0
    return both * gate_standing(command_xy, threshold)


def dodge_reach_reward(lateral_m: float, command_y: float, already_paid: bool, *,
                       target_m: float = CLEAR_DISTANCES_M[0],
                       threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """명령 방향 변위가 목표에 닿으면 **한 번만** 1.0 (D406 신규).

    (ㄱ) 명령과 **같은 방향**의 변위만 센다 - 반대로 밀려 나간 것을 보상하지 않는다.
    (ㄴ) 에피소드 안에서 한 번만 준다(`already_paid`) - 머물러 있는 것으로 계속 받지
    못하게 한다. (ㄷ) 정지 명령에서는 0이다.
    """
    if already_paid:
        return 0.0
    if abs(float(command_y)) < float(threshold):
        return 0.0
    towards = float(lateral_m) * (1.0 if float(command_y) > 0 else -1.0)
    return 1.0 if towards >= float(target_m) else 0.0


#: `[확실]` B안 보상 항과 저울. **정지 쪽 다섯은 f1 v4에 등록된 값 그대로** 쓰고
#: (D240·D247, 시험이 붙어 있다) 민첩성 쪽만 새로 등록한다(D406). 저울을 바꾸면
#: 파일럿을 다시 돌린다.
REWARD_PLAN: tuple[dict[str, Any], ...] = (
    {"name": "stand_still_foot_travel", "weight": -0.5, "gate": "standing",
     "source": "D240 (f1_rewards_v2.stand_still_foot_travel)"},
    {"name": "stand_still_feet_air", "weight": -0.25, "gate": "standing",
     "source": "D245 ㉮ (f1_rewards_v2.stand_still_feet_air)"},
    {"name": "stand_still_knee_deviation", "weight": -0.5, "gate": "standing",
     "source": "D247 (f1_rewards_v2.stand_still_knee_deviation)"},
    {"name": "stand_still_base_height", "weight": -2.0, "gate": "standing",
     "source": "D247 (f1_rewards_v2.stand_still_base_height)"},
    {"name": "stand_still_head_rate", "weight": -0.2, "gate": "standing",
     "source": "D406 신규 - 머리 각속도 RMS가 카메라 흔들림의 지표다"},
    {"name": "stand_still_both_feet_contact", "weight": 0.1, "gate": "standing",
     "source": "D406 신규 - 양발 접지에 **작은 양 보상**. 절대 제약이 아니다"},
    {"name": "launch_acceleration", "weight": 0.5, "gate": "dodging",
     "source": "D245 ㉰ (f1_rewards_v2.make_launch_acceleration_cls)"},
    {"name": "dodge_reach", "weight": 1.0, "gate": "dodging",
     "source": "D406 신규 - 명령 방향 변위가 목표에 닿으면 한 번 준다"},
)


def reward_plan_problems(plan: Iterable[Mapping[str, Any]] = REWARD_PLAN) -> list[str]:
    """보상 계획이 D406 ㄱ을 지키는가 - 모든 항에 게이트가 있고, 접촉은 제약이 아니다."""
    problems: list[str] = []
    for term in plan:
        name = term.get("name")
        if term.get("gate") not in ("standing", "dodging"):
            problems.append(f"{name!r}에 상태 게이트가 없다 (standing·dodging 중 하나)")
        if term.get("weight") is None:
            problems.append(f"{name!r}에 저울이 없다")
        if term.get("source") in (None, ""):
            problems.append(f"{name!r}에 등록 출처가 없다")
    contact = [t for t in plan if t.get("name") == "stand_still_both_feet_contact"]
    for term in contact:
        if float(term.get("weight", 0.0)) <= 0.0:
            problems.append("양발 접지를 **벌점**으로 걸면 외란·회피에 필요한 스텝을 "
                            "막는다 - 작은 양 보상이어야 한다 (지시서 4절)")
    return problems


# --------------------------------------------------------------------------- #
# 7. 커리큘럼 - 단계마다 보상·종료·통과 기준 (D406 ㄴ)
# --------------------------------------------------------------------------- #
#: `[확실]` 등록 기준 ⑥의 자세 한계 (D247). **바꾸지 않는다** - `f1_logic`의 값이다.
POSTURE_LIMITS = {
    "knee_rad_max": _f1.V3_STAND_KNEE_MAX,
    "root_z_min_m": _f1.V3_STAND_HEIGHT_MIN,
    "tilt_deg_max": _f1.FALL_TILT_DEG,
}


def posture_problems(knee_rad=None, root_z_m=None, tilt_deg=None) -> list[str]:
    """자세가 등록 한계를 넘었는가. 값이 없으면 "확인할 수 없다"로 적는다 (규칙 5)."""
    out: list[str] = []
    if knee_rad is None:
        out.append("무릎 각을 확인할 수 없다")
    elif float(knee_rad) > POSTURE_LIMITS["knee_rad_max"]:
        out.append(f"무릎 {float(knee_rad):.4f} rad > 한계 "
                   f"{POSTURE_LIMITS['knee_rad_max']}")
    if root_z_m is None:
        out.append("몸통 높이를 확인할 수 없다")
    elif float(root_z_m) < POSTURE_LIMITS["root_z_min_m"]:
        out.append(f"몸통 높이 {float(root_z_m):.4f} m < 한계 "
                   f"{POSTURE_LIMITS['root_z_min_m']}")
    if tilt_deg is None:
        out.append("기울기를 확인할 수 없다")
    elif float(tilt_deg) > POSTURE_LIMITS["tilt_deg_max"]:
        out.append(f"기울기 {float(tilt_deg):.2f}° > 한계 "
                   f"{POSTURE_LIMITS['tilt_deg_max']}°")
    return out


#: `[확실]` 연구 **목표**다. 달성치가 아니고 판정에도 쓰지 않는다 (규칙 6, 지시서 6절).
RESEARCH_TARGETS = {
    "clear_0p22_s": 0.35,
    "fall_rate": 0.01,
    "note": "[확실] 지시서 6절이 '검증된 달성치가 아니라 연구 목표'라고 적은 값이다",
}

#: `[확실]` 단계 정의. `pass_rule`은 **측정된 기준선과의 비교**로만 적는다 -
#: 근거 없는 절대 수치를 통과선으로 쓰지 않는다.
PHASES: tuple[dict[str, Any], ...] = (
    {"id": "phase1", "name": "Stable Stand",
     "rewards": ("stand_still_foot_travel", "stand_still_feet_air",
                 "stand_still_knee_deviation", "stand_still_base_height",
                 "stand_still_head_rate", "stand_still_both_feet_contact"),
     "termination": "몸통 접촉 · 기울기 45° · 시간 만료",
     "pass_rule": ("정지 네 조건에 도달한 환경 비율이 v5의 실측 1.0(256/256)과 같고, "
                   "30 s 창 발 이동이 **등록 기준 ③의 0.05 m 아래**다 "
                   "(v5는 0.0708 m로 떨어졌다)")},
    {"id": "phase2", "name": "Stand to Step",
     "rewards": ("launch_acceleration",),
     "termination": "넘어짐 · 반대 방향 이동 · 시간 만료",
     "pass_rule": "정지에서 출발한 **첫 2 cm 시간**이 기준선(v5@2.0) 이하다"},
    {"id": "phase3", "name": "Dodge and Recover",
     "rewards": ("dodge_reach", "launch_acceleration"),
     "termination": "넘어짐 · 시간 만료",
     "pass_rule": ("0.22 m 도달 시간이 기준선 이하이고, 넘어짐이 등록 기준 ④의 0.01 "
                   "이하이며, 회피 뒤 정지 복귀 시간이 **측정된다**(복귀하지 못하면 "
                   "분모에 남는다)")},
    {"id": "phase4", "name": "Reflex Trigger",
     "rewards": ("dodge_reach",),
     "termination": "넘어짐 · 시간 만료",
     "pass_rule": ("경보 → 첫 명령 지연이 한 정책 스텝(0.02 s) 이하이고, 회피율이 "
                   "①이진 경보 기준선 이상이다")},
    {"id": "phase5", "name": "Robustness",
     "rewards": ("전 단계 전부",),
     "termination": "넘어짐 · 시간 만료",
     "pass_rule": ("초기 자세·마찰·질량·센서 잡음·지연을 흔든 뒤에도 phase3 기준이 "
                   "유지되고, 앞 단계 과제를 섞은 평가에서 **퇴화 항목이 없다**")},
)

#: `[확실]` 뒤 단계에서도 **앞 단계 과제를 섞어** 평가한다 (지시서 7절 마지막 문장).
MIXED_EVAL_FROM = "phase2"


def curriculum_problems(phases: Iterable[Mapping[str, Any]] = PHASES) -> list[str]:
    """단계마다 보상·종료·통과 기준이 **다 적혀 있는가**."""
    problems: list[str] = []
    for phase in phases:
        pid = phase.get("id")
        for key in ("name", "rewards", "termination", "pass_rule"):
            if not phase.get(key):
                problems.append(f"{pid}에 {key}가 없다")
    ids = [p.get("id") for p in phases]
    if len(set(ids)) != len(ids):
        problems.append(f"단계 번호가 중복됐다: {ids}")
    return problems


#: `[확실]` **낮을수록 좋은** 지표. 빠뜨리면 개선을 퇴화로 적는다 - 2026-11-18에
#: `coast_after_release_m` · `airborne_longest_ms` · `reversal_clear_0p22_s` ·
#: `standstill_reached_s` 넷이 빠져 A안의 개선이 "퇴화"로 찍혔다. 여기 없는 이름은
#: **높을수록 좋은** 것으로 다뤄지므로, 새 지표를 더할 때 반드시 분류한다.
LOWER_IS_BETTER: tuple[str, ...] = (
    "standstill_reached_s", "foot_travel_m", "base_speed_m_s",
    "head_rate_rms_rad_s", "alarm_to_first_command_s", "first_command_to_2cm_s",
    "clear_0p22_s", "clear_0p37_s", "fall_rate", "contact_loss_rate",
    "reversal_fall_rate", "reversal_clear_0p22_s", "airborne_longest_ms",
    "recovery_to_standstill_s", "false_alarm_travel_m", "coast_after_release_m",
    "torque_abs_max_nm", "torque_abs_mean_nm", "knee_abs_max_rad",
    "ankle_abs_max_rad", "tilt_max_deg", "soft_limit_violation_share",
    "command_step_gap_legs_rad", "command_step_gap_all_rad",
)

#: `[확실]` **높을수록 좋은** 지표. 위와 겹치면 시험이 막는다.
HIGHER_IS_BETTER: tuple[str, ...] = ("foot_contact_keep_rate", "avoid_rate",
                                     "root_z_min_m")


def regression_problems(baseline: Mapping[str, Any], candidate: Mapping[str, Any], *,
                        lower_is_better: Iterable[str] = LOWER_IS_BETTER
                        ) -> list[str]:
    """새 정책이 기준선보다 **나빠진 항목**을 전부 적는다 (지시서 7절·11절 7).

    정지가 좋아졌다고 회피가 나빠지는 것을 넘기지 않기 위한 것이다. 한쪽에 값이 없으면
    "견줄 수 없다"로 적는다 - 좋아진 것으로 세지 않는다 (규칙 5).
    """
    worse: list[str] = []
    lower = set(lower_is_better)
    for key in sorted(set(baseline) | set(candidate)):
        before, after = baseline.get(key), candidate.get(key)
        if before is None or after is None:
            worse.append(f"{key}: 견줄 수 없다 (기준선 {before} · 새 정책 {after})")
            continue
        before, after = float(before), float(after)
        if key in lower:
            if after > before:
                worse.append(f"{key}: {before} → {after} (낮을수록 좋다 - 퇴화)")
        elif after < before:
            worse.append(f"{key}: {before} → {after} (높을수록 좋다 - 퇴화)")
    return worse


# --------------------------------------------------------------------------- #
# 7b. 체크포인트 선택 (D408) - **결과를 보기 전에** 등록한 규칙
# --------------------------------------------------------------------------- #
def candidate_iterations(available: Iterable[int],
                         fractions: Iterable[float]) -> list[int]:
    """저장된 반복 번호 가운데 **그 비율 자리에 가장 가까운** 것들.

    `available`은 `model_<반복>.pt`의 반복 번호다. 이어 학습이면 번호가 출발점에서
    계속 세어지므로 **처음과 끝 사이의 비율**로 고른다. 중복은 하나로 접고 오름차순으로
    돌려준다.
    """
    steps = sorted({int(v) for v in available})
    if not steps:
        raise ValueError("저장된 체크포인트가 없다")
    start, end = steps[0], steps[-1]
    picked: list[int] = []
    for fraction in fractions:
        target = start + float(fraction) * (end - start)
        nearest = min(steps, key=lambda s: (abs(s - target), s))
        if nearest not in picked:
            picked.append(nearest)
    return sorted(picked)


def _cell(metrics: Mapping[str, Any], group: str, name: str) -> Mapping[str, Any] | None:
    block = metrics.get(group)
    if not isinstance(block, Mapping):
        return None
    found = block.get(name)
    return found if isinstance(found, Mapping) else None


def selection_gates_broken(metrics: Mapping[str, Any]) -> list[str]:
    """등록 관문 다섯 중 **깨진 것**을 적는다. 비어 있으면 통과 (D408 ㄹ).

    값을 확인할 수 없으면 **통과로 바꾸지 않고** 깨진 것으로 적는다 (규칙 5).
    """
    broken: list[str] = []

    reach = _cell(metrics, "정지", "standstill_reached_s")
    if reach is None or reach.get("fail_rate") is None:
        broken.append("정지 판정 통과율을 확인할 수 없다")
    elif float(reach["fail_rate"]) > 0.0:
        broken.append(f"정지 도달 실패 {reach['n_fail']}/{reach['n']} "
                      "(관문: 전부 도달)")

    for name in ("fall_rate", "reversal_fall_rate"):
        cell = _cell(metrics, "균형", name)
        if cell is None or cell.get("mean") is None:
            broken.append(f"{name}을 확인할 수 없다")
        elif float(cell["mean"]) > 0.0:
            broken.append(f"{name} {cell['mean']} (관문: 0.0)")

    recovery = _cell(metrics, "복귀", "recovery_to_standstill_s")
    if recovery is None or recovery.get("fail_rate") is None:
        broken.append("복귀 실패율을 확인할 수 없다")
    elif float(recovery["fail_rate"]) > V2_DODGE_FALL_RATE_GATE:
        broken.append(f"복귀 실패율 {recovery['fail_rate']} "
                      f"(관문: ≤ {V2_DODGE_FALL_RATE_GATE})")

    safety = metrics.get("안전")
    if not isinstance(safety, Mapping):
        broken.append("안전 묶음이 없다")
    else:
        problems = safety.get("posture_problems")
        if problems is None:
            broken.append("자세 한계 점검 결과가 없다")
        elif problems:
            broken.extend(f"자세 한계: {line}" for line in problems)
        limit = _cell(metrics, "안전", "soft_limit_violation_share")
        if limit is None or limit.get("max") is None:
            broken.append("연한 관절 한계 위반을 확인할 수 없다")
        elif float(limit["max"]) > 0.0:
            broken.append(f"연한 관절 한계 위반 최대 {limit['max']} (관문: 0.0)")
    return broken


#: `[확실]` 복귀 실패 관문. 등록된 회피 중 넘어짐 상한과 **같은 값**을 쓴다 (D235 ④).
V2_DODGE_FALL_RATE_GATE = _f1.V2_DODGE_FALL_RATE

#: `[확실]` 선택 점수에 들어가는 네 칸 (묶음, 지표, 통계). 전부 **낮을수록 좋다**.
SELECTION_SCORE_SPEC: tuple[tuple[str, str, str], ...] = (
    ("회피", "clear_0p22_s", "median"),
    ("균형", "reversal_clear_0p22_s", "median"),
    ("정지", "foot_travel_m", "p95"),
    ("복귀", "recovery_to_standstill_s", "median"),
)


def selection_score(metrics: Mapping[str, Any], baseline: Mapping[str, Any],
                    spec: Iterable[tuple[str, str, str]] = SELECTION_SCORE_SPEC
                    ) -> dict[str, Any]:
    """네 비율(후보 / 같은 검증 시드의 v5)의 **합**. 한 칸이라도 없으면 `None`이다.

    낮을수록 좋다. 1.0에 가까우면 v5와 같은 수준이고, 4.0이 v5와 완전히 같은 값이다
    (네 칸이므로). 점수를 **합**으로 둔 것은 네 성질에 같은 무게를 주려는 것이다.
    """
    parts: dict[str, Any] = {}
    total = 0.0
    usable = True
    for group, name, statistic in spec:
        here = _cell(metrics, group, name)
        there = _cell(baseline, group, name)
        value = None if here is None else here.get(statistic)
        divisor = None if there is None else there.get(statistic)
        if value is None or divisor is None or float(divisor) == 0.0:
            parts[name] = None
            usable = False
            continue
        ratio = float(value) / float(divisor)
        parts[name] = ratio
        total += ratio
    return {"score": (round(total, 6) if usable else None), "ratios": parts,
            "n_terms": len(list(spec)),
            "note": ("[확실] 네 비율의 합이고 분모는 **같은 검증 시드의 v5**다. 한 칸이라도"
                     " 없으면 점수를 내지 않는다 (규칙 5)")}


def pick_checkpoint(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """관문을 넘은 후보 가운데 점수가 가장 작은 것. 동점이면 **더 이른 반복** (D408 ㄹ).

    넘은 후보가 없으면 `chosen: None`이고 **관문을 낮추지 않는다**.
    """
    entries = list(rows)
    eligible = [r for r in entries
                if not r.get("gates_broken") and r.get("score") is not None]
    chosen = min(eligible, key=lambda r: (float(r["score"]), int(r["iteration"])),
                 default=None)
    return {
        "chosen_iteration": None if chosen is None else int(chosen["iteration"]),
        "chosen_score": None if chosen is None else float(chosen["score"]),
        "n_candidates": len(entries),
        "n_eligible": len(eligible),
        "rejected": [{"iteration": int(r["iteration"]),
                      "gates_broken": list(r.get("gates_broken") or []),
                      "score": r.get("score")}
                     for r in entries if r not in eligible],
        "rule": ("관문 다섯을 모두 넘은 후보 가운데 점수 최소, 동점이면 더 이른 반복. "
                 "넘은 후보가 없으면 **선택 없음**이고 관문을 낮추지 않는다 (D408)"),
    }


def spread(values: Iterable[Any]) -> dict[str, Any]:
    """시드 사이의 **평균과 분산**. 표본이 셋뿐이므로 구간을 내지 않는다 (D408 ㅅ).

    결측은 분모에 남긴다. 분산은 **표본 분산**(n−1)이고 n < 2면 `None`이다.
    """
    raw = list(values)
    good = [float(v) for v in raw
            if v is not None and math.isfinite(float(v))]
    n = len(good)
    mean = (sum(good) / n) if n else None
    if n >= 2:
        variance = sum((v - mean) ** 2 for v in good) / (n - 1)
        sd = math.sqrt(variance)
    else:
        variance = sd = None
    return {
        "n": len(raw), "n_ok": n, "n_missing": len(raw) - n,
        "mean": mean, "variance": variance, "sd": sd,
        "min": (min(good) if good else None), "max": (max(good) if good else None),
        "values": [None if v is None else float(v) for v in raw],
        "note": ("[확실] 시드 셋의 표본 분산이다. 셋으로 구간을 내지 않고, 시드 하나를 "
                 "골라 전체 성공을 주장하지 않는다 (D408 ㅅ)"),
    }


def difference_reading(before, after, *, lower_is_better: bool,
                       spread_sd=None) -> str:
    """두 값의 차를 **말로** 적는다. 작은 차를 유의한 개선으로 단정하지 않는다.

    `spread_sd`(시드 사이 표준편차)를 주면 차를 그것과 견준다 - 차가 흩어짐보다 작으면
    **구분되지 않는다**고 적는다. 통계적 검정이 아니라 **읽기 눈금**이다 `[추정]`.
    """
    if before is None or after is None:
        return "견줄 수 없다 (한쪽 값이 없다)"
    before, after = float(before), float(after)
    delta = after - before
    better = (delta < 0) if lower_is_better else (delta > 0)
    scale = max(abs(before), 1e-12)
    relative = abs(delta) / scale
    if spread_sd is not None and math.isfinite(float(spread_sd)) and float(spread_sd) > 0:
        if abs(delta) <= float(spread_sd):
            return (f"차 {delta:+.5g}는 시드 사이 흩어짐(±{float(spread_sd):.5g})보다 "
                    "작다 - **구분되지 않는다**")
    if relative < 0.02:
        return (f"차 {delta:+.5g} (상대 {relative:.2%}) - **사실상 같다**, 개선으로 "
                "단정하지 않는다")
    return f"차 {delta:+.5g} (상대 {relative:.2%}) - {'좋아졌다' if better else '나빠졌다'}"


# --------------------------------------------------------------------------- #
# 8. 파일럿 상한 (D406 ㄹ)
# --------------------------------------------------------------------------- #
#: `[확실]` 지시서 9절의 초기 상한. 더 작게 시작해도 된다.
PILOT_MAX_ENVS = 1024
PILOT_MAX_ITERATIONS = 1000
#: `[확실]` 본학습 예시 규모 - **별도 승인 전에는 돌리지 않는다**.
FULL_RUN_EXAMPLE = {"num_envs": 4096, "iterations": 5000}


def pilot_problems(num_envs: int, iterations: int) -> list[str]:
    """파일럿 규모가 등록 상한 안인가. 넘으면 **본학습**이므로 승인이 필요하다."""
    problems: list[str] = []
    if int(num_envs) > PILOT_MAX_ENVS:
        problems.append(f"환경 {num_envs}개는 파일럿 상한 {PILOT_MAX_ENVS}를 넘는다 - "
                        "본학습은 별도 승인이 필요하다 (D406 ㄹ)")
    if int(iterations) > PILOT_MAX_ITERATIONS:
        problems.append(f"반복 {iterations}회는 파일럿 상한 {PILOT_MAX_ITERATIONS}를 "
                        "넘는다 - 본학습은 별도 승인이 필요하다 (D406 ㄹ)")
    return problems


def gpu_hours_estimate(num_envs: int, iterations: int, *,
                       reference_s: float = 2549.5,
                       reference_envs: int = 4096,
                       reference_iterations: int = 5000) -> dict[str, Any]:
    """측정된 한 판에서 **선형으로** 늘려 본 비용 추정.

    기준값은 실측이다 `[확실]`: `runs/f1_v5_seed20250615/train.json`의 2549.5 s
    (4096환경 × 5000반복, RTX 5090). 환경 수를 줄이면 GPU가 덜 차서 **선형보다 느리다**
    - 그래서 환경 쪽은 선형 비례를 **하한**으로만 적는다 `[추정]`.
    """
    per_iteration = float(reference_s) / float(reference_iterations)
    env_ratio = float(num_envs) / float(reference_envs)
    lower = per_iteration * float(iterations) * env_ratio
    same_rate = per_iteration * float(iterations)
    return {
        "lower_bound_s": round(lower, 1),
        "upper_bound_s": round(same_rate, 1),
        "lower_bound_h": round(lower / 3600.0, 3),
        "upper_bound_h": round(same_rate / 3600.0, 3),
        "reference": {"seconds": float(reference_s), "num_envs": int(reference_envs),
                      "iterations": int(reference_iterations),
                      "source": "runs/f1_v5_seed20250615/train.json"},
        "note": ("[추정] 하한은 환경 수에 선형 비례, 상한은 반복당 시간이 그대로일 때. "
                 "환경을 줄이면 GPU 점유가 낮아 실제는 둘 사이다"),
    }
