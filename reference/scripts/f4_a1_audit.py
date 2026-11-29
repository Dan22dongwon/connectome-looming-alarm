"""A1 보상의 사후 감사와 자산 추적 (D414 §1·§2·§5). **분석 전용 · 학습 없다.**

왜 다시 보는가 `[확실]`: D413 보고에서 나는 두 가지를 함께 적었다 - "A1은 단단한
한계(`joint_pos_limits`)를 쓴다"와 "A1이 손 목표를 **연한** 범위 안으로 밀어
`joint_deviation_fingers`와 충돌한다". **두 문장은 함께 참일 수 없다.** 여기서
코드와 기록으로 어느 쪽이 맞는지 가리고, 틀린 쪽을 정정한다.

가린 결과 `[확실]`:

1. A1은 **단단한 한계만** 쓴다 (`reward_limits`를 주지 않았으므로
   `limit_source == "joint_pos_limits"`). 연한 한계는 A1에 **한 번도 들어가지
   않는다**. 기본 자세 37칸 전부에서 A1 벌점은 **정확히 0**이다.
2. 그러므로 "연한 범위 때문에 충돌한다"는 D413의 설명은 **틀렸다**.
3. 그런데 충돌 자체는 **실재한다** - 기전이 다르다. 네 관절의 기본각이 단단한
   한계와 **정확히 같아서** A1의 벌점 0 영역이 한쪽만 열린 반직선이고, 정책이
   확률적이라 벽에 평균을 두면 잡음의 절반이 벌점을 받는다. 그래서 평균이
   **범위 중앙 쪽으로** 밀리고, 기본 자세를 요구하는 재고 항과 어긋난다.
   이 글의 `predicted_default_l1`가 그 이탈량을 계산하고, 측정과 5~10 % 안에서
   맞는다 (D414 §1).

설계 규칙 `[확실]`: 한쪽 가장자리에서 두 항의 **기울기**가 맞서므로, A1 저울이
기본 자세 벌점 저울의 **두 배를 넘지 않으면** 이탈량이 0이 된다
(`weight_without_conflict`). `joint_deviation_fingers`가 −0.05이므로 **−0.10**이
그 경계다. −0.5는 그 10배였고, 그것이 파일럿에서 본 이탈의 크기를 그대로 설명한다.

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_a1_audit.py --write
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_reward_plan2 as plan2        # noqa: E402
from scripts import f4_reward_terms as rt           # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f4" / "f4_a1_audit.json"
STD_FILE = REPORTS / "f4" / "f4_policy_std.json"
AUDIT = "reports/f4_safety_audit_{label}_val20261119.json"
CURVES = REPORTS / "f4" / "f4_pilot2_curves.json"

#: `[확실]` 행동 저울. 목표각 = 기본각 + 0.5 × 행동 (`JointPositionActionCfg`).
ACTION_SCALE = 0.5
#: `[확실]` 재고 `joint_deviation_fingers`의 저울. 손 관절 14개의 L1이다.
FINGER_DEVIATION_WEIGHT = 0.05
#: `[확실]` 파일럿이 쓴 A1 저울 (D412 등록).
A1_WEIGHT_PILOT = 0.5
#: `[확실]` 손 관절 이름 조각. `joint_deviation_fingers`가 받는 14개와 같다.
HAND_KEYS = ("_zero_", "_one_", "_two_", "_three_", "_four_", "_five_", "_six_")
#: `[확실]` 지시서 §1이 물은 목표각들. 0.092·1.748은 **연한** 한계 값이고
#: 0.0·1.84는 **단단한** 한계 값이다 - A1이 어느 쪽을 보는지 가리는 탐침이다.
PROBE_TARGETS_RAD = (0.0, 0.05, 0.092, 1.748, 1.84)
#: `[확실]` 기본각이 단단한 한계와 정확히 같은 네 관절.
DEFECTIVE_JOINTS = ("left_four_joint", "left_six_joint",
                    "right_four_joint", "right_six_joint")


# --------------------------------------------------------------------------- #
# 정규분포 (scipy를 쓰지 않는다 - 이 저장소의 `.venv`에 없다)
# --------------------------------------------------------------------------- #

def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def normal_pdf(x: float) -> float:
    return math.exp(-0.5 * float(x) ** 2) / math.sqrt(2.0 * math.pi)


def normal_ppf(p: float, *, tol: float = 1e-12) -> float:
    """역누적분포. 이분법이다 - 외부 묶음 없이 12자리까지 맞는다."""
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"0과 1 사이가 아니다: {p}")
    lo, hi = -40.0, 40.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# A1과 기본 자세 벌점의 **기울기 맞섬** 모형
# --------------------------------------------------------------------------- #

def weight_without_conflict(default_weight: float = FINGER_DEVIATION_WEIGHT
                            ) -> float:
    """기본 자세를 최적점으로 남기는 A1 저울의 상한.

    왜 두 배인가 `[확실]`: 평균을 벽에서 `d` 안쪽에 두면 A1의 기대 벌점은
    `w₁·(s·φ(d/s) − d·Φ(−d/s))`이고 그 `d` 미분은 `−w₁·Φ(−d/s)`다. 기본 자세
    벌점의 미분은 `+w_d`다. 벽(`d = 0`)에서 `Φ(0) = 1/2`이므로 맞섬은
    `w₁/2 = w_d`에서 끊긴다. `w₁ ≤ 2 w_d`면 벽을 떠날 이유가 없다.
    """
    return 2.0 * float(default_weight)


def required_offset_sigmas(a1_weight: float,
                           default_weight: float = FINGER_DEVIATION_WEIGHT
                           ) -> float | None:
    """평형 이탈량을 **목표각 표준편차 단위**로. 충돌이 없으면 0.0이다."""
    a1_weight = float(a1_weight)
    if a1_weight <= 0.0:
        return None                       # A1을 끄면 모형이 말할 것이 없다
    ratio = float(default_weight) / a1_weight
    if ratio >= 1.0:
        return 0.0                        # 기본 자세 항이 완전히 이긴다
    return normal_ppf(1.0 - ratio)


def predicted_deviation(joint: Mapping[str, Any], action_std: float,
                        a1_weight: float = A1_WEIGHT_PILOT,
                        default_weight: float = FINGER_DEVIATION_WEIGHT,
                        scale: float = ACTION_SCALE) -> float:
    """한 관절이 기본각에서 **범위 중앙 쪽으로** 밀리는 양 (rad).

    두 가지로 막힌다 `[확실]`: ① 가까운 벽까지 이미 `near`만큼 여유가 있으면 그만큼
    공짜다. ② 중앙을 지나면 반대 벽이 당기므로 `|중앙 − 기본|`에서 멈춘다. 중앙이
    기본과 같은 관절(`left/right_zero_joint`)은 양쪽이 상쇄되어 **0**이다.
    """
    k = required_offset_sigmas(a1_weight, default_weight)
    if not k:
        return 0.0
    lower = float(joint["hard_lower_rad"])
    upper = float(joint["hard_upper_rad"])
    default = float(joint["default_rad"])
    centre = 0.5 * (lower + upper)
    cap = abs(centre - default)
    if cap == 0.0:
        return 0.0
    near = min(default - lower, upper - default)
    need = k * scale * float(action_std)
    return min(max(0.0, need - near), cap)


def predicted_default_l1(joints: Sequence[Mapping[str, Any]],
                         action_std: Mapping[str, float],
                         a1_weight: float = A1_WEIGHT_PILOT,
                         default_weight: float = FINGER_DEVIATION_WEIGHT,
                         scale: float = ACTION_SCALE) -> float:
    """손 관절들의 예측 L1 이탈 합 (rad). `joint_deviation_fingers`의 원값이다."""
    total = 0.0
    for joint in joints:
        std = action_std.get(joint["name"])
        if std is None:
            continue                      # σ를 모르는 관절은 **더하지 않는다**
        total += predicted_deviation(joint, std, a1_weight, default_weight, scale)
    return total


def a1_probe(joints: Sequence[Mapping[str, Any]],
             targets: Sequence[float] = PROBE_TARGETS_RAD) -> list[dict]:
    """관절마다 목표각별 A1 벌점. 순수 커널(`f4_reward_plan2`)을 그대로 쓴다."""
    rows = []
    for joint in joints:
        rows.append({
            "joint": joint["name"],
            "hard": [joint["hard_lower_rad"], joint["hard_upper_rad"]],
            "soft": [joint["soft_lower_rad"], joint["soft_upper_rad"]],
            "default_rad": joint["default_rad"],
            "penalty_by_target_rad": {
                f"{t:g}": round(plan2.target_outside_limits(
                    t, joint["hard_lower_rad"], joint["hard_upper_rad"]), 6)
                for t in targets},
            "penalty_at_default_rad": round(plan2.target_outside_limits(
                joint["default_rad"], joint["hard_lower_rad"],
                joint["hard_upper_rad"]), 6),
        })
    return rows


# --------------------------------------------------------------------------- #
# 학습 로그와 평가 계기의 **어긋남**
# --------------------------------------------------------------------------- #

#: `[확실]` RSL-RL의 `Episode_Reward/<항>`은 `저울 × (시간·환경 평균 원값)`이다
#: (`reward_manager.py:146`·`:119`). 0~1 사이 항으로 확인한다 - 자세한 셈과
#: **실효 저울·관절 묶음**은 `scripts/f4_reward_terms.py`에 있다.
#:
#: **D414 (ㄷ)의 잘못** `[확실]`: 그때 나는 `dof_torques_l2`의 저울을 바탕 설정의
#: −1e-5, 관절을 37개 전부로 읽었다. G1 설정의 `__post_init__`이 그것을
#: **−1.5e-7 · 엉덩이·무릎·발목 12개**로 덮는다. 바로잡으면 어긋남이 없다.
TORQUE_TERM = "dof_torques_l2"


def logged_raw(term_value: float, weight: float) -> float:
    """로그에 찍힌 항값에서 **원값**을 되돌린다.

    저울을 손으로 넘기는 꼴은 D414에서 틀린 값을 넘겨 잘못된 결론을 낸 자리다.
    새 코드는 `f4_reward_terms.logged_raw(값, 항이름)`을 쓴다 - 거기에는 G1
    덮어쓰기까지 반영된 **실효 저울**이 들어 있다.
    """
    if weight == 0.0:
        raise ValueError("저울이 0이면 원값을 되돌릴 수 없다")
    return float(term_value) / float(weight)


def squared_torque_sum(per_joint: Sequence[Mapping[str, Any]],
                       keys: Sequence[str] | None = None) -> float:
    """Σ(평균|τ|)². 평균의 제곱이므로 **참 Στ²의 하한**이다 (옌센)."""
    total = 0.0
    for row in per_joint:
        if keys is not None and not any(k in row["name"] for k in keys):
            continue
        total += float(row["torque_abs_mean_nm"]) ** 2
    return total


# --------------------------------------------------------------------------- #
# 자산 추적 (지시서 §2)
# --------------------------------------------------------------------------- #

#: `[확실]` 값마다 **어디서 오는가**. 경로는 상류 Isaac Lab 저장소다
#: (`~/isaacsim/IsaacLab`, git-ignored `third_party` 밖의 설치본).
ASSET_PROVENANCE: dict[str, dict[str, Any]] = {
    "hand_default_rad": {
        "source": "isaaclab_assets/robots/unitree.py :: G1_CFG.init_state.joint_pos",
        "value": "left/right_one_joint ±1.0 · left/right_two_joint ±0.52 · 나머지 10개는 **적지 않아** 0.0",
        "confidence": "[확실]",
    },
    "hand_hard_limit": {
        "source": "data/raw/isaac/g1/Robots/Unitree/G1/g1.usd (UsdPhysics.RevoluteJoint lower/upper, 度)",
        "value": "four·six ±105.42424° = ±1.84 rad · zero ±30° · one −57.3~68.8° · two 0~105.42°",
        "confidence": "[확실]",
        "note": "g1_minimal.usd도 **같다** - 37개 회전 관절의 상·하한이 한 자리도 다르지 않다",
    },
    "hand_soft_limit": {
        "source": "G1_CFG.soft_joint_pos_limit_factor = 0.9 (중점 기준 축소)",
        "value": "four·six → [0.092, 1.748] (부호는 좌우 반대)",
        "confidence": "[확실]",
        "note": "기본각 0.0이 이 범위 **밖**이다. 재고 `dof_pos_limits`가 연한 한계를 쓰지만 G1 설정은 그 항을 **발목에만** 걸어서 손은 벌점을 받지 않는다",
    },
    "hand_action_scale": {
        "source": "velocity_env_cfg.py:155 JointPositionActionCfg(joint_names=['.*'], scale=0.5, use_default_offset=True)",
        "value": "37관절 **모두 0.5** - 관절별 구분이 없다",
        "confidence": "[확실]",
    },
    "hand_pd_gain": {
        "source": "G1_CFG.actuators['arms'] (ImplicitActuatorCfg)",
        "value": "stiffness 40 · damping 10 - 어깨·팔꿈치와 **같은 값**",
        "confidence": "[확실]",
    },
    "hand_effort_limit": {
        "source": "G1_CFG.actuators['arms'].joint_effort_limit = 300",
        "value": "300 N·m (손 관절 14개가 팔 묶음에서 **상속**)",
        "confidence": "[확실]",
        "note": "같은 묶음의 `armature`는 손 0.001 · 어깨·팔꿈치 0.01로 **갈라 적었다** - 작성자가 손을 구분할 뜻은 있었고 토크 상한만 묶음 값으로 남았다",
    },
    "out_of_limit_target": {
        "source": "joint_actions.py:169-177 (`cfg.clip`가 None) · 196-198 (`set_joint_position_target`)",
        "value": "목표각은 **자르지 않는다**. RSL-RL의 `clip_actions`도 None이다",
        "confidence": "[확실]",
    },
    "torque_chain": {
        "source": "actuator_pd.py :: ImplicitActuator.compute",
        "value": "τ = stiffness × (목표 − 실제) + damping × (0 − 속도), ±joint_effort_limit로 자른다",
        "confidence": "[확실]",
        "note": "D411 검산: 목표 −10.8408 · 실제 −0.0300 → 40 × 10.8108 = 432.43 → 300으로 잘려 측정 −300.00 N·m, 차 0.00",
    },
}

#: `[불확실]` Unitree 공식·판매 자료에서 읽은 값. 1차 자료(제조사 데이터시트)를
#: 직접 확인하지 못한 항목은 `[모름]`으로 남긴다 (지시서 §2).
UNITREE_REFERENCE: dict[str, dict[str, Any]] = {
    "dex3_1_dof": {
        "value": "손 하나에 7자유도 (직결 6 + 감속 1), 엄지 3 · 검지 2 · 중지 2",
        "source": "unitree.com/Dex3-1 (공식 제품 페이지)",
        "confidence": "[확실]",
        "asset_match": "자산의 zero·one·two(엄지) / three·four / five·six = 7개 ✓",
    },
    "dex3_1_torque_nm": {
        "value": "이상 최대 0.76 N·m (1:108) · 1.498 N·m (1:214) · 실측 0.49 / 1.37 N·m",
        "source": "unitree.com/Dex3-1 (이상값) · 판매사 표 (실측값)",
        "confidence": "[추정] 이상값은 공식, 실측값은 판매사 표이고 어느 관절이 어느 모터인지는 자료에 없다",
        "asset_match": "자산 300 N·m은 공식 이상 최대의 **200~395배**다",
    },
    "dex3_1_range_deg": {
        "value": "검지·중지 joint0 0~90° · joint1 0~100° · 엄지 −60~60 / −35~60 / 0~100°",
        "source": "unitree.com/Dex3-1 · 판매사 표",
        "confidence": "[추정]",
        "asset_match": ("four·six 0~105.42°는 공식 joint1 0~100°에 가깝다. "
                        "three·five(−17.2~105.4°)와 zero(±30°)는 공식 0~90°·±60°와 "
                        "**다르다** - 자산 판이 다르다는 뜻이다"),
    },
    "g1_knee_torque_nm": {
        "value": "최대 90 N·m (표준) · 120 N·m (EDU)",
        "source": "unitree.com G1 제품 페이지 · G1 User Manual",
        "confidence": "[확실]",
        "asset_match": "자산 `legs` 묶음은 300 N·m - 공식 최대의 **2.5~3.3배**다",
    },
    "g1_hip_ankle_torque_nm": {
        "value": "[모름]",
        "source": "공식 자료에서 엉덩이·발목 토크 수치를 찾지 못했다",
        "confidence": "[모름]",
        "asset_match": "자산은 엉덩이·허리 300 N·m · 발목 20 N·m. 어느 쪽도 공식 수치와 대조하지 못했다",
    },
    "g1_dof_variant": {
        "value": "23자유도 = 다리 12 + 허리 yaw 1 + 팔 5×2. 29자유도는 허리 3 + 팔 7×2",
        "source": "Unitree G1 개발자 문서 · 판매사 표 (서로 어긋나는 대목이 있다)",
        "confidence": "[추정]",
        "asset_match": ("자산은 12 + 1 + 10 + 손 14 = 37로 **23자유도 몸체 + Dex3-1 두 손**이다. "
                        "다만 팔 다섯째 관절을 자산은 `elbow_roll`로, 공식 23자유도 표는 "
                        "`wrist yaw`로 부른다 - 이름이 다른 **옛 판**이다"),
    },
}

# --------------------------------------------------------------------------- #
# 근거 등급 (지시서 §4) - 측정된 사실과 모형에서 나온 해석을 가른다
# --------------------------------------------------------------------------- #

#: `[확실]` `grade`는 셋뿐이다. `measured`는 기록에서 바로 읽은 값이고,
#: `code`는 상류 코드를 읽어 확인한 사실이며, `model`은 **가정이 붙은 해석**이다.
GRADES = ("measured", "code", "model")

#: `[확실]` 각 주장의 등급·출처·(모형이면) 가정과 반증 방법.
EVIDENCE: tuple[dict[str, Any], ...] = (
    {"claim": "A1은 단단한 관절 한계만 본다 · 기본 자세에서 벌점이 정확히 0이다",
     "grade": "code", "marker": "[확실]",
     "source": ("scripts/f4_rewards2.py:86-103 · scripts/f4_train.py:208-211 · "
                "순수 커널을 37칸 기본 자세에 돌린 값 0.0")},
    {"claim": "`joint_deviation_fingers` 원값이 P0 1.748 rad에서 A1 조건 "
              "6.12~6.55 rad로 커졌다",
     "grade": "measured", "marker": "[확실]",
     "source": "학습 로그 `Episode_Reward/joint_deviation_fingers` ÷ 저울 0.05"},
    {"claim": "A1 벌점이 줄어드는 동안 손가락 편차 벌점이 커졌고, P0는 "
              "같은 예산에서 움직이지 않았다",
     "grade": "measured", "marker": "[확실]",
     "source": "반복 50~1,000의 두 곡선 (P0 −0.0866 → −0.0874)"},
    {"claim": "A1이 손(1.567→1.07)과 발목(0.700→0.397~0.492)에서만 행동 σ를 줄였다",
     "grade": "measured", "marker": "[확실]",
     "source": "체크포인트 `distribution.std_param` (reports/f4/f4_policy_std.json)"},
    {"claim": "손가락 토크 포화가 0.98 → 0, 손 목표 초과량이 23.98 → 0.006 rad",
     "grade": "measured", "marker": "[확실]",
     "source": ("reports/f4_safety_audit_P*_val20261119.json · **평균 행동 · "
                "관측 잡음 꺼짐**의 동작점이다")},
    {"claim": "폭주 환경이 0 → 8~24/256이고 45개 환경에 몰리며 겹침이 우연보다 크다",
     "grade": "measured", "marker": "[확실]",
     "source": "reports/f4/f4_runaway_audit.json"},
    {"claim": "G1 설정의 어떤 보상 항도 손 관절의 토크·가속·한계를 보지 않는다",
     "grade": "code", "marker": "[확실]",
     "source": ("config/g1/rough_env_cfg.py:53-57·135-139 → "
                "scripts/f4_reward_terms.py")},
    {"claim": "`cfg.clip`은 저울·기본각을 더한 뒤의 rad 단위 목표각을 자르고, "
              "정규식에 걸리지 않은 관절은 (−inf, +inf)로 남아 항등이다",
     "grade": "code", "marker": "[확실]",
     "source": ("envs/mdp/actions/joint_actions.py:77-85·169-177 → "
                "scripts/f4_control_chain.py (시험 29건)")},
    {"claim": "벽에 평균을 둔 확률적 정책이 범위 중앙으로 밀리고, 이탈량은 "
              "`Φ⁻¹(1 − w_d/w₁) · 0.5σ`다",
     "grade": "model", "marker": "[추정]",
     "assumes": ("① 행동 잡음이 등방 가우스이고 σ가 상태와 무관하다 "
                 "② 실제 관절각이 목표 평균을 따라간다 "
                 "③ 관절끼리 독립이다 "
                 "④ 정책이 **이 두 항만의** 한 걸음 기대보상 최적점에 앉는다 "
                 "(가치함수·신뢰구간·다른 22개 항을 무시한다) "
                 "⑤ 벌점이 선형이다"),
     "support": ("다섯 조건에서 예측 5.84~5.97 rad 대 측정 6.12~6.55 rad. "
                 "다만 **한쪽으로 4~11 % 낮은 치우친 오차**이므로 맞춘 것이 아니라 "
                 "하한에 가깝다"),
     "falsifier": ("저울 −0.10으로 돌리면 모형은 이탈 0, 곧 손가락 항 원값이 "
                   "**P0 수준 1.748 rad(항값 −0.087)**로 돌아간다고 **자유 모수 "
                   "없이** 예측한다. −0.5에서 −0.316이었으므로 3.6배 차이고 "
                   "한 조건으로 갈린다 (R2·R5)")},
    {"claim": "A1 저울이 기본자세항 저울의 두 배를 넘지 않으면 이탈이 없다",
     "grade": "model", "marker": "[추정]",
     "assumes": ("잡음이 **대칭이고 0에서 밀도가 양수**이면 되고 가우스까지는 "
                 "필요하지 않다. 벽에서 Φ(0) = ½ 하나만 쓰므로 위 모형보다 "
                 "**가정이 약하다** - 이탈량의 크기보다 경계의 위치가 더 믿을 만하다"),
     "support": "−0.5(경계의 5배)에서 큰 이탈이 실제로 나왔다 (위 항목)",
     "falsifier": "R2·R5가 −0.10에서 이탈을 보이면 이 규칙이 틀린 것이다"},
    {"claim": "A1 → 발목 탐색 축소 → 무거운 환경의 정지 퇴화",
     "grade": "model", "marker": "[추정]",
     "assumes": ("σ 감소가 학습 중 탐색을 줄여 최종 정책을 바꾼다는 인과. "
                 "A1이 손과 발목을 **함께** 조였으므로 둘의 몫을 가를 수 없다"),
     "support": ("폭주 소질 환경이 P0에서 발목을 가장 크게 쓰던 환경이다(z=+6.05)"),
     "falsifier": ("조건 간 단조성이 **없다**(P4 σ 0.397 → 24개 · P5 0.489 → 11개 · "
                   "P2 0.489 → 20개). R2(손만) 대 R3(37개)가 가른다")},
    {"claim": "폭주 소질 환경은 몸통 질량이 무거운 쪽이다",
     "grade": "model", "marker": "[추정]",
     "assumes": "대리 지표 넷(낮은 높이·큰 발목각·큰 무릎각·큰 머리 요동)의 일치",
     "support": "네 지표가 모두 같은 방향이고 |z| = 3.4~6.1이다",
     "falsifier": ("환경별 질량이 **기록되지 않았다**. 다음 계기가 "
                   "`add_base_mass`의 환경별 배수를 적으면 바로 갈린다")},
    {"claim": "손 관절 13.9 g에 300 N·m을 주면 몸통 균형을 흔든다",
     "grade": "model", "marker": "[불확실]",
     "assumes": ("한계에 눌린 관절에서는 모터 토크가 **같은 관절의 한계 구속력**과 "
                 "맞서므로 부모 링크로 가는 알짜 렌치는 거의 0일 수 있다. "
                 "즉 이 주장은 솔버의 한계 처리에 달려 있다"),
     "support": ("A1 조건에서 발목 포화가 0.140 → 0.018~0.080으로 줄었다 - "
                 "교란이 줄어든 것과 **맞는 방향**이지만 다른 설명도 된다"),
     "falsifier": ("R1(D만, 보상 무변경)이 정지를 **좋게** 하면 교란 쪽이고, "
                   "그대로면 교란이 아니었다는 뜻이다")},
)


def evidence_problems(rows: Sequence[Mapping[str, Any]] = EVIDENCE) -> list[str]:
    """근거 표의 흠. 모형 주장이 가정·반증을 적지 않으면 거부한다."""
    problems: list[str] = []
    for row in rows:
        claim = str(row.get("claim", ""))[:40]
        if row.get("grade") not in GRADES:
            problems.append(f"{claim}: 등급을 모른다 ({row.get('grade')})")
        if not row.get("source") and row.get("grade") != "model":
            problems.append(f"{claim}: 출처를 적지 않았다")
        if row.get("grade") == "model":
            for key in ("assumes", "falsifier"):
                if not row.get(key):
                    problems.append(f"{claim}: 모형 주장인데 '{key}'가 비었다")
            if row.get("marker") == "[확실]":
                problems.append(
                    f"{claim}: 모형에서 나온 해석을 `[확실]`로 적을 수 없다")
    return problems


#: `[확실]` 지시서 §5의 네 길. `reuse_v5`는 v5 체크포인트를 **그대로 이어 쓸 수
#: 있는가**이고, `comparable`은 기존 측정값과 **직접 견줄 수 있는가**다.
STRATEGIES: list[dict[str, Any]] = [
    {
        "id": "A",
        "what": "A1 저울을 낮춘다",
        "mechanism": "기울기 맞섬을 기본 자세 쪽으로 돌린다",
        "quantified": ("저울 ≤ 2 × 기본자세항 저울(= −0.10)이면 예측 이탈량이 "
                       "**정확히 0**이다. −0.10에서도 8.6 rad 폭주는 −0.86을 치르는데, "
                       "기본자세항이 손 전체를 중앙으로 옮겨 얻을 수 있는 이득은 "
                       "최대 0.05 × 9.36 = 0.47뿐이다 - 폭주는 여전히 막힌다"),
        "side_effects": ("벌점이 작아져 **얼마나 빨리** 줄어드는지는 보장되지 않는다. "
                         "저울이 작으면 수렴이 느리고 1000반복으로 부족할 수 있다"),
        "reuse_v5": True,
        "comparable": "보상 집합이 P1~P5와 같아 **파일럿과 직접 비교된다**",
        "risk": "[추정] 저울-이탈량 모형은 측정과 5~10 % 안에서 맞았지만 1시드 5조건이 근거다",
    },
    {
        "id": "B",
        "what": "충돌하는 기본 자세 보상을 고친다",
        "mechanism": ("`joint_deviation_fingers`에서 기본각이 한계와 같은 네 관절을 "
                      "빼거나, 그 관절의 기준값을 범위 중앙으로 옮긴다"),
        "quantified": ("네 관절을 빼면 예측 이탈량의 **2.87 rad/5.88 rad = 49 %**가 "
                       "값을 잃는다. 나머지 51 %는 one·two·three·five에서 오므로 "
                       "충돌이 **절반만** 사라진다 - A와 함께 써야 한다"),
        "side_effects": ("재고 보상을 건드리므로 보상 총합이 v5·F4와 다른 저울이 된다 - "
                         "`Episode_Reward` 값으로는 비교할 수 없고 **측정값으로만** 비교된다"),
        "reuse_v5": True,
        "comparable": "측정값은 비교 가능 · 보상 곡선은 비교 불가",
        "risk": "[확실] 손 자세는 과제에 쓰이지 않으므로 성능 부작용은 작을 것이다",
    },
    {
        "id": "C",
        "what": "손 기본각·구동기를 고친 **별도 자산**을 쓴다",
        "mechanism": ("손 묶음을 팔에서 떼어 자기 `joint_effort_limit`(공식 이상 최대 "
                      "1.5 N·m 쪽)과 자기 PD 게인을 주고, 네 관절 기본각을 한계 안으로 옮긴다"),
        "quantified": ("근본 고침이다 - 300 N·m이 사라지면 목표 과주행이 토크로 바뀌지 "
                       "못한다. 공식 수치가 있는 항목은 손(0.49~1.5 N·m)과 무릎(90/120 N·m)뿐이고 "
                       "엉덩이·발목은 `[모름]`이라 **자산 전체를 고칠 근거는 없다**"),
        "side_effects": ("물리가 달라지므로 **다른 로봇**이 된다. v5는 초기화로만 쓸 수 있고 "
                         "D403 논문의 수치·D247 관문 판정과 **직접 비교되지 않는다**. "
                         "손 상한을 1.5 N·m로 내리면 손이 사실상 늘어지므로 질량 분포도 바뀐다"),
        "reuse_v5": "초기화로만",
        "comparable": "기존 측정과 **비교 불가** - 새 기준선을 다시 깔아야 한다",
        "risk": "[확실] 가장 옳은 고침이지만 이번 비교 축을 버린다. 별도 실험 ID로만",
    },
    {
        "id": "D",
        "what": "손 관절의 **정책 출력만** 자른다 (310/37 그대로)",
        "mechanism": ("`JointPositionActionCfg.clip = {'.*_four_joint': (0.0, 1.84), ...}`. "
                      "`JointAction.process_actions`가 **저울·기본각을 더한 뒤**(= rad 단위 "
                      "목표각) 잘라서 `set_joint_position_target`에 넣는다"),
        "quantified": ("목표각이 한계를 벗어날 **수가 없다**. 보상 한 줄도 바꾸지 않으므로 "
                       "기울기 충돌이 **구성상 생기지 않는다**. 설정 한 줄이고 관측 310 · 행동 37은 그대로다"),
        "side_effects": ("자른 구간에서 기울기가 0이라 정책은 한계를 **피우는 법을 배우지 않는다** - "
                         "못 넘을 뿐이다. 그래서 A1의 주 지표(목표 초과량)가 **구성상 0**이 되어 "
                         "지표로 쓸 수 없다. 판정은 실제 관절각·토크로 옮겨야 한다. "
                         "관측의 `last_action` 칸은 자르기 **전** 행동이므로 폭주가 관측에는 남는다"),
        "reuse_v5": True,
        "comparable": "측정값·보상 저울 **모두 비교 가능** (보상을 건드리지 않는다)",
        "risk": "[추정] 가장 확실하게 증상을 없애지만 원인(300 N·m 상한)은 그대로 남는다",
    },
]


def strategy_problems(strategies: Sequence[Mapping[str, Any]]) -> list[str]:
    """제안 표가 지시서 §5의 세 칸(효과·부작용·v5 재사용)을 다 채웠는지."""
    problems: list[str] = []
    seen: set[str] = set()
    for row in strategies:
        sid = row.get("id")
        if sid in seen:
            problems.append(f"같은 id가 두 번 있다: {sid}")
        seen.add(sid)
        for key in ("what", "mechanism", "quantified", "side_effects",
                    "reuse_v5", "comparable"):
            if row.get(key) in (None, ""):
                problems.append(f"{sid}: '{key}'가 비었다")
    for need in ("A", "B", "C", "D"):
        if need not in seen:
            problems.append(f"지시서 §5의 {need}가 없다")
    return problems


# --------------------------------------------------------------------------- #
# 보고 묶기
# --------------------------------------------------------------------------- #

def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def hand_joints(joints: Sequence[Mapping[str, Any]]) -> list[dict]:
    return [dict(j) for j in joints
            if any(k in j["name"] for k in HAND_KEYS)]


def build(arms: Sequence[str] = ("P0", "P1", "P2", "P3", "P4", "P5")) -> dict:
    std_file = load(STD_FILE)
    curves = load(CURVES)
    setups = {a: load(PROJECT_ROOT / AUDIT.format(label=a)) for a in arms}
    joints = sorted(setups[arms[0]]["setup"]["joints"], key=lambda r: r["index"])
    hands = hand_joints(joints)
    names = std_file["joint_names"]

    # ① A1이 쓴 한계와 기본 자세 벌점
    probe = a1_probe([j for j in joints
                      if j["name"] in DEFECTIVE_JOINTS
                      or j["name"] in ("right_one_joint", "left_one_joint")])
    default_total = sum(
        plan2.target_outside_limits(j["default_rad"], j["hard_lower_rad"],
                                    j["hard_upper_rad"]) for j in joints)

    # ② 저울-이탈량 모형 대 측정
    model_rows = []
    for arm in arms:
        if arm == "P0":
            continue
        std = {n: s for n, s in zip(names, std_file["policies"][arm]["std_param"])}
        predicted = predicted_default_l1(hands, std)
        measured_term = curves[arm]["terms_last"]["joint_deviation_fingers"]
        model_rows.append({
            "arm": arm,
            "predicted_l1_rad": round(predicted, 4),
            "predicted_term": round(-FINGER_DEVIATION_WEIGHT * predicted, 4),
            "measured_l1_rad": round(logged_raw(measured_term,
                                                -FINGER_DEVIATION_WEIGHT), 4),
            "measured_term": measured_term,
            "ratio_measured_over_model": round(
                logged_raw(measured_term, -FINGER_DEVIATION_WEIGHT) / predicted, 4)
            if predicted else None,
        })
    baseline_term = curves["P0"]["terms_last"]["joint_deviation_fingers"]

    # ③ 저울을 낮추면
    sweep = []
    std_p1 = {n: s for n, s in zip(names, std_file["policies"]["P1"]["std_param"])}
    for weight in (0.5, 0.3, 0.2, 0.15, 0.11, 0.10, 0.05):
        predicted = predicted_default_l1(hands, std_p1, a1_weight=weight)
        offset = required_offset_sigmas(weight) or 0.0
        sweep.append({
            "a1_weight": -weight,
            "offset_sigmas": round(offset, 4) + 0.0,
            "predicted_l1_rad": round(predicted, 4),
            "predicted_fingers_term": round(-FINGER_DEVIATION_WEIGHT * predicted, 4),
            "penalty_for_8p6rad_runaway": round(-weight * 8.6, 4),
        })

    # ④ 토크 항 - D414 (ㄷ)을 바로잡는다
    torque_rows = []
    for arm in arms:
        stand = setups[arm]["segments"][0]
        per_joint = stand["per_joint"]
        logged = curves[arm]["terms_last"][TORQUE_TERM]
        train = rt.logged_raw(logged, TORQUE_TERM)
        same = sum(float(r["torque_abs_mean_nm"]) ** 2 for r in per_joint
                   if rt.term_sees_joint(TORQUE_TERM, r["name"]))
        torque_rows.append({
            "arm": arm,
            "training_logged": logged,
            "training_sum_tau_squared": round(train, 1),
            "eval_sum_mean_tau_squared_same_joints": round(same, 1),
            "ratio_train_over_eval": round(train / same, 3) if same else None,
            "eval_sum_mean_tau_squared_all": round(
                squared_torque_sum(per_joint), 1),
            "eval_sum_mean_tau_squared_hand": round(
                squared_torque_sum(per_joint, HAND_KEYS), 1),
            "hand_in_term": any(rt.term_sees_joint(TORQUE_TERM, r["name"])
                                for r in per_joint
                                if any(k in r["name"] for k in HAND_KEYS)),
            "eval_hand_saturated_share_max": max(
                r["saturated_step_share"] for r in per_joint
                if any(k in r["name"] for k in HAND_KEYS)),
        })

    return {
        "stage": "f4_a1_audit",
        "registered": "D414 (파일럿 2차 사후 감사 - 분석 전용, 학습 없다)",
        "corrects": {
            "record": "D413 (ㅁ)",
            "wrong": ("'A1은 손 목표를 연한 범위 [0.0920, 1.7480] 안으로 밀고 재고 항은 "
                      "한계 밖인 기본 자세를 요구한다'"),
            "why_wrong": ("A1은 `reward_limits`를 받지 않았으므로 **단단한** 한계만 "
                          "본다. 기본 자세에서 A1 벌점은 정확히 0이고, 연한 한계는 "
                          "A1 계산에 들어가지 않는다"),
            "right": ("충돌은 실재하지만 기전이 다르다 - 네 관절의 기본각이 단단한 "
                      "한계와 **같아서** 벌점 0 영역이 한쪽만 열려 있고, 확률적 정책의 "
                      "평균이 범위 중앙으로 밀린다. 이탈량은 σ와 두 저울의 비로 정해진다"),
        },
        "a1_limit_source": {
            "value": "joint_pos_limits (단단한 한계)",
            "evidence": ("scripts/f4_rewards2.py:86-103 - `reward_limits`를 주면 "
                         "`limit_source`가 바뀌는데 scripts/f4_train.py:208-211의 "
                         "params는 `{'action_term': 'joint_pos'}`뿐이다"),
            "soft_limit_used": False,
            "penalty_at_default_pose_rad": round(default_total, 8),
        },
        "probe": probe,
        "conflict_model": {
            "finger_deviation_weight": -FINGER_DEVIATION_WEIGHT,
            "a1_weight": -A1_WEIGHT_PILOT,
            "weight_ratio": FINGER_DEVIATION_WEIGHT / A1_WEIGHT_PILOT,
            "offset_sigmas": round(required_offset_sigmas(A1_WEIGHT_PILOT), 4),
            "conflict_free_weight": -weight_without_conflict(),
            "baseline_p0_term": baseline_term,
            "baseline_p0_l1_rad": round(logged_raw(baseline_term,
                                                   -FINGER_DEVIATION_WEIGHT), 4),
            "full_centre_l1_rad": round(sum(
                abs(0.5 * (j["hard_lower_rad"] + j["hard_upper_rad"])
                    - j["default_rad"]) for j in hands), 4),
            "per_arm": model_rows,
            "weight_sweep": sweep,
        },
        "torque_term_resolved": {
            "corrects": "D414 (ㄷ)",
            "wrong": ("'학습 로그 `dof_torques_l2`가 평가 계기와 1,000배 다르다 → "
                      "이 연구의 모든 학습에서 토크 벌점이 사실상 작동하지 않았다'"),
            "why_wrong": ("저울과 관절 묶음을 **바탕 설정**에서 읽었다. G1 설정의 "
                          "`__post_init__`이 `dof_torques_l2`를 "
                          "**−1.5e-7 · 엉덩이·무릎·발목 12개**로 덮는다 "
                          "(`config/g1/rough_env_cfg.py:135-139`). 바탕 −1e-5와 "
                          "66.7배 차이고, 내가 견준 평가 쪽 합에는 **손이 들어 "
                          "있었는데** 항은 손을 보지 않는다"),
            "right": ("바로잡으면 어긋남이 **없다**. 학습 Στ² = 3,333이고 같은 12관절의 "
                      "평가 Σ(평균|τ|)² = 961~1,510으로 2.4~3.5배다 - 학습은 제곱의 "
                      "평균, 평가 쪽은 평균의 제곱 합이므로(옌센) 학습이 큰 것이 맞는 "
                      "방향이고 학습의 절반은 걷는 구간이라 더 크다"),
            "checked": {
                "aggregation": ("`f × 저울 × step_dt`를 쌓고 "
                                "`episode_sums / episode_length_s`로 적는다 → "
                                "로그값 = 저울 × 평균 원값. 0~1 항 둘로 확인했다"),
                "joint_selection": ("`dof_torques_l2` 엉덩이·무릎·발목 12 · "
                                    "`dof_acc_l2` 엉덩이·무릎 8 · `dof_pos_limits` "
                                    "발목 4. **손은 어디에도 없다**"),
                "normalisation": "step_dt는 episode_length_s와 상쇄된다 - 흠 없다",
                "scale": "**여기가 원인이다** - 저울 66.7배",
                "clipping": ("보상이 읽는 `actuators.applied_effort`와 감사가 읽는 "
                             "`data.applied_torque`는 **같은 배열**이다 "
                             "(`base_articulation_data.py:81·100`, 별칭이다). "
                             "둘 다 ±`joint_effort_limit`로 잘린 값이다"),
                "timing": ("둘 다 한 걸음의 마지막 `write_data_to_sim` 뒤에 읽는다 - "
                           "차이 없다"),
            },
            "remaining": ("**남는 사실은 더 날카롭다**: G1 설정의 어떤 항도 손 관절의 "
                          "토크·가속·한계를 보지 않는다. 손은 "
                          "`joint_deviation_fingers`(−0.05)와 행동 벡터를 통한 "
                          "`action_rate_l2`(−0.005)에만 들어간다. P0는 손에서 "
                          "Σ(평균τ)² ≈ 2.0×10⁵를 쓰는데 벌점이 **0**이다"),
            "term": TORQUE_TERM,
            "effective_weight": rt.effective_weight(TORQUE_TERM),
            "base_weight": rt.TERMS[TORQUE_TERM]["base_weight"],
            "term_joints": list(rt.term_joints(TORQUE_TERM) or []),
            "hand_coverage": {j: rt.terms_covering(j) for j in
                              ("right_four_joint", "right_six_joint",
                               "left_four_joint", "left_six_joint")},
            "ankle_coverage": rt.terms_covering("left_ankle_pitch_joint"),
            "knee_coverage": rt.terms_covering("left_knee_joint"),
            "joint_axis_free_terms": rt.global_terms(),
            "per_arm": torque_rows,
            "note": ("[확실] 평가와 학습의 동작점은 여전히 다르다 - 학습은 관측 잡음 "
                     "**켜짐**(`enable_corruption=True`)에 표집 행동이고, 평가는 "
                     "`play_mode=True`로 관측 잡음 **꺼짐**에 평균 행동이다. 그러나 "
                     "토크 항의 수치 차이는 그 때문이 아니라 저울·관절 때문이었다"),
        },
        "asset_provenance": ASSET_PROVENANCE,
        "unitree_reference": UNITREE_REFERENCE,
        "strategies": STRATEGIES,
        "strategy_problems": strategy_problems(STRATEGIES),
        "evidence": [dict(row) for row in EVIDENCE],
        "evidence_problems": evidence_problems(),
        "evidence_counts": {g: sum(1 for r in EVIDENCE if r["grade"] == g)
                            for g in GRADES},
        "note": ("[확실] 새 학습도 새 GPU 측정도 없다. 쓴 자료는 기존 체크포인트의 "
                 "모수, 기존 tfevents 로그, 기존 평가·감사 JSON뿐이다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()

    print("① A1이 보는 한계:", payload["a1_limit_source"]["value"],
          "· 연한 한계 사용:", payload["a1_limit_source"]["soft_limit_used"])
    print("   기본 자세 37칸 A1 벌점 =",
          payload["a1_limit_source"]["penalty_at_default_pose_rad"])
    print("\n② 목표각별 A1 벌점")
    for row in payload["probe"]:
        cells = " ".join(f"{v:8.4f}" for v in row["penalty_by_target_rad"].values())
        print(f"   {row['joint']:>18} 단단 [{row['hard'][0]:6.3f},{row['hard'][1]:6.3f}] {cells}")
    print("   (칸 차례: " + " · ".join(f"{t:g}" for t in PROBE_TARGETS_RAD) + " rad)")
    model = payload["conflict_model"]
    print(f"\n③ 충돌 모형 - 이탈량 {model['offset_sigmas']}σ · "
          f"충돌 없는 저울 {model['conflict_free_weight']}")
    print(f"   {'팔':>4} {'모형 L1':>9} {'측정 L1':>9} {'비':>6}")
    for row in model["per_arm"]:
        print(f"   {row['arm']:>4} {row['predicted_l1_rad']:9.3f} "
              f"{row['measured_l1_rad']:9.3f} {row['ratio_measured_over_model']:6.3f}")
    print(f"   P0(A1 없음) 측정 L1 = {model['baseline_p0_l1_rad']} rad · "
          f"완전히 중앙까지 가면 {model['full_centre_l1_rad']} rad")
    print("\n④ 저울 쓸기")
    for row in model["weight_sweep"]:
        print(f"   w={row['a1_weight']:+6.2f} 이탈 {row['offset_sigmas']:6.4f}σ → "
              f"예측 손가락 L1 {row['predicted_l1_rad']:6.3f} rad · "
              f"8.6 rad 폭주 벌점 {row['penalty_for_8p6rad_runaway']:+7.3f}")
    block = payload["torque_term_resolved"]
    print(f"\n⑤ 토크 항 - {block['corrects']}을 바로잡는다 "
          f"(실효 저울 {block['effective_weight']:g} · 바탕 "
          f"{block['base_weight']:g} · 관절 {block['term_joints']})")
    for row in block["per_arm"]:
        print(f"   {row['arm']:>4} 학습 Στ² {row['training_sum_tau_squared']:8.1f} | "
              f"평가 Σ(평균τ)² 같은 관절 "
              f"{row['eval_sum_mean_tau_squared_same_joints']:8.1f} "
              f"(비 {row['ratio_train_over_eval']:4.2f}) | 손 "
              f"{row['eval_sum_mean_tau_squared_hand']:10.1f} (항에 들어가는가: "
              f"{row['hand_in_term']})")
    print("   손을 관절 축으로 보는 항:",
          block["hand_coverage"]["right_four_joint"],
          "| 발목:", block["ankle_coverage"],
          "| 무릎:", block["knee_coverage"])
    print("\n⑥ 근거 등급 (측정·코드 대 모형)")
    for row in payload["evidence"]:
        print(f"   [{row['grade']:8}] {row['marker']} {row['claim'][:62]}")
    print("   세기:", payload["evidence_counts"])
    if payload["strategy_problems"] or payload["evidence_problems"]:
        print("\n표에 빈 칸이 있다:", payload["strategy_problems"],
              payload["evidence_problems"])
        return 1
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
