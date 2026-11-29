r"""`Isaac-Velocity-Rough-G1`의 **실효** 보상 항 등록부 (D415 §3). 순수 자료다.

왜 이 파일이 있는가 `[확실]`: D414 (ㄷ)에서 나는 `dof_torques_l2`의 저울을 **−1e-5**,
관절을 **37개 전부**로 읽고 "학습 로그가 평가 계기와 1,000배 다르다 → 토크 벌점이
작동하지 않았다"고 적었다. **틀렸다.** 그 값은 바탕 설정
(`velocity_env_cfg.py:289`)이고, G1 설정의 `__post_init__`이 그것을 **덮는다**
(`config/g1/rough_env_cfg.py:135-139`):

    self.rewards.dof_torques_l2.weight = -1.5e-7
    self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])

저울이 **66.7배** 작고 관절이 **엉덩이·무릎·발목 12개**뿐이다. 바로잡아 셈하면
학습 Στ² = 3,333이고 같은 12관절의 평가 측정(Σ(평균\|τ\|)² = 961~1,510)과 **2.4~3.5배**
안에서 맞는다 - 학습은 제곱의 평균이고 평가 쪽은 평균의 제곱 합이므로(옌센) 학습이
크게 나오는 것이 **맞는 방향**이고, 학습의 절반은 걷는 구간이라 더 크다. **어긋남은
없었다. 내가 바탕 설정의 값을 읽은 것이 잘못이다.**

살아남는 사실은 더 날카롭다 `[확실]`: **G1 설정의 어떤 보상 항도 손 관절의 토크·
가속·한계를 보지 않는다.** `dof_torques_l2`는 엉덩이·무릎·발목, `dof_acc_l2`는
엉덩이·무릎, `dof_pos_limits`는 발목 피치·롤뿐이다. 손이 들어가는 항은
`joint_deviation_fingers`(−0.05, 기본각 L1)와 행동 벡터를 통한
`action_rate_l2`(−0.005) 둘뿐이다.

쓰는 법: `effective_weight("dof_torques_l2")` · `term_joints(...)` ·
`terms_covering("right_four_joint")` · `logged_raw(로그값, 항 이름)`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

#: `[확실]` 로그 환산. `RewardManager.compute`는 `f × 저울 × step_dt`를 쌓고
#: (`reward_manager.py:146`), 재설정 때 `episode_sums / max_episode_length_s`를
#: 적는다(`:119`). 한 판을 끝까지 돌면 Σ step_dt = episode_length_s이므로
#: **로그값 = 저울 × (시간·환경 평균 원값)**이다. 0~1 사이 항으로 확인했다:
#: `track_lin_vel_xy_exp`(저울 1.0) 로그 0.8500 → 0.8500 ∈ [0,1] ·
#: `track_ang_vel_z_exp`(저울 2.0) 로그 1.4907 → 0.7453 ∈ [0,1] ·
#: `lin_vel_z_l2`(저울 0.0) 로그 0.0. 만약 `× step_dt`가 남는 환산이라면 각각
#: 42.5·37.3이 되어 범위를 벗어난다 - 그래서 이 환산이다.
LOG_IS_WEIGHT_TIMES_MEAN = True
#: `[확실]` 파일럿·본학습이 쓴 한 판 길이와 정책 주기.
EPISODE_LENGTH_S = 20.0
POLICY_DT_S = 0.02

#: `[확실]` 관절 묶음 (정규식 조각이 아니라 이름 조각이다).
ALL = ("*",)
HIP_KNEE = (".*_hip_.*", ".*_knee_joint")
HIP_KNEE_ANKLE = (".*_hip_.*", ".*_knee_joint", ".*_ankle_.*")
ANKLE_PITCH_ROLL = (".*_ankle_pitch_joint", ".*_ankle_roll_joint")
HAND = (".*_five_joint", ".*_three_joint", ".*_six_joint", ".*_four_joint",
        ".*_zero_joint", ".*_one_joint", ".*_two_joint")
SHOULDER_ELBOW = (".*_shoulder_pitch_joint", ".*_shoulder_roll_joint",
                  ".*_shoulder_yaw_joint", ".*_elbow_pitch_joint",
                  ".*_elbow_roll_joint")
HIP_YAW_ROLL = (".*_hip_yaw_joint", ".*_hip_roll_joint")

#: `[확실]` 항 이름 → (실효 저울, 관절 정규식, 출처, 바탕 저울).
#: 바탕은 `isaaclab_tasks/core/velocity/velocity_env_cfg.py`,
#: 덮어쓰기는 `.../config/g1/rough_env_cfg.py`다. 둘이 다른 항에는 둘 다 적는다.
TERMS: dict[str, dict[str, Any]] = {
    "track_lin_vel_xy_exp": {
        "weight": 1.0, "joints": None, "bounded_0_1": True,
        "source": "g1 G1Rewards (저울 1.0)", "base_weight": 1.0},
    "track_ang_vel_z_exp": {
        "weight": 2.0, "joints": None, "bounded_0_1": True,
        "source": "g1 G1Rewards (바탕 0.5 → **2.0**)", "base_weight": 0.5},
    "lin_vel_z_l2": {
        "weight": 0.0, "joints": None,
        "source": "g1 __post_init__ (바탕 −2.0 → **0.0**, 즉 꺼졌다)",
        "base_weight": -2.0},
    "ang_vel_xy_l2": {
        "weight": -0.05, "joints": None, "source": "바탕", "base_weight": -0.05},
    "dof_torques_l2": {
        "weight": -1.5e-7, "joints": HIP_KNEE_ANKLE,
        "source": ("g1 __post_init__ (바탕 −1e-5 · 전 관절 → **−1.5e-7 · "
                   "엉덩이·무릎·발목**)"),
        "base_weight": -1.0e-5},
    "dof_acc_l2": {
        "weight": -1.25e-7, "joints": HIP_KNEE,
        "source": ("g1 __post_init__ (바탕 −2.5e-7 · 전 관절 → **−1.25e-7 · "
                   "엉덩이·무릎**)"),
        "base_weight": -2.5e-7},
    "action_rate_l2": {
        "weight": -0.005, "joints": None,
        "source": "g1 __post_init__ (바탕 −0.01 → **−0.005**)",
        "base_weight": -0.01},
    "flat_orientation_l2": {
        "weight": -1.0, "joints": None,
        "source": "g1 __post_init__ (바탕 0.0 → **−1.0**)", "base_weight": 0.0},
    "dof_pos_limits": {
        "weight": -1.0, "joints": ANKLE_PITCH_ROLL, "uses_soft_limits": True,
        "source": "g1 G1Rewards (바탕 저울 0.0 · 전 관절 → **−1.0 · 발목뿐**)",
        "base_weight": 0.0},
    "termination_penalty": {
        "weight": -200.0, "joints": None, "source": "g1 G1Rewards",
        "base_weight": None},
    "feet_air_time": {
        "weight": 0.25, "joints": None, "source": "g1 G1Rewards",
        "base_weight": None},
    "feet_slide": {
        "weight": -0.1, "joints": None, "source": "g1 G1Rewards",
        "base_weight": None},
    "joint_deviation_hip": {
        "weight": -0.1, "joints": HIP_YAW_ROLL, "source": "g1 G1Rewards",
        "base_weight": None},
    "joint_deviation_arms": {
        "weight": -0.1, "joints": SHOULDER_ELBOW, "source": "g1 G1Rewards",
        "base_weight": None},
    "joint_deviation_fingers": {
        "weight": -0.05, "joints": HAND, "source": "g1 G1Rewards",
        "base_weight": None},
    "joint_deviation_torso": {
        "weight": -0.1, "joints": ("torso_joint",), "source": "g1 G1Rewards",
        "base_weight": None},
}

#: `[확실]` 바탕과 G1이 다른 항 - 바탕만 읽으면 틀린다.
OVERRIDDEN = tuple(
    name for name, row in TERMS.items()
    if row.get("base_weight") is not None
    and abs(row["base_weight"] - row["weight"]) > 0)


def effective_weight(term: str) -> float:
    """G1 설정이 실제로 쓰는 저울."""
    if term not in TERMS:
        raise KeyError(f"등록되지 않은 보상 항이다: {term}")
    return float(TERMS[term]["weight"])


def term_joints(term: str) -> tuple[str, ...] | None:
    """항이 보는 관절 정규식. `None`은 **전 관절**(또는 관절 축이 없는 항)이다."""
    if term not in TERMS:
        raise KeyError(f"등록되지 않은 보상 항이다: {term}")
    joints = TERMS[term]["joints"]
    return None if joints is None else tuple(joints)


def matches(joint: str, patterns: Sequence[str] | None) -> bool:
    """정규식 묶음이 관절 이름을 잡는가. `None`은 전부 잡는다."""
    if patterns is None:
        return True
    return any(re.fullmatch(p, joint) is not None for p in patterns)


def term_sees_joint(term: str, joint: str) -> bool:
    return matches(joint, term_joints(term))


def terms_covering(joint: str) -> list[str]:
    """그 관절을 **관절 축으로** 보는 항. 저울이 0인 항은 세지 않는다(꺼져 있다).

    관절 축이 없는 항(`action_rate_l2`·추종·종료 벌점 등)은 모든 관절에 걸리므로
    여기서 빼고 `global_terms()`로 따로 센다 - 섞으면 "손을 보는 항이 9개"처럼
    뜻 없는 수가 나온다.
    """
    return sorted(name for name, row in TERMS.items()
                  if row["joints"] is not None
                  and effective_weight(name) != 0.0
                  and term_sees_joint(name, joint))


def global_terms() -> list[str]:
    """관절 축이 없는 항 (행동 벡터·몸통 상태 등). 저울이 0인 항은 뺀다."""
    return sorted(name for name, row in TERMS.items()
                  if row["joints"] is None and effective_weight(name) != 0.0)


def joint_coverage(joints: Sequence[str]) -> dict[str, list[str]]:
    return {j: terms_covering(j) for j in joints}


def logged_raw(logged_value: float, term: str) -> float:
    """로그에 찍힌 항값 → **원값**(시간·환경 평균). 저울이 0이면 되돌릴 수 없다."""
    weight = effective_weight(term)
    if weight == 0.0:
        raise ValueError(f"{term}: 저울이 0이므로 원값을 되돌릴 수 없다")
    return float(logged_value) / weight


def weight_problems(terms: Mapping[str, Mapping[str, Any]] = TERMS) -> list[str]:
    """등록부 자체의 흠. 출처를 적지 않은 항과 꼴이 어긋난 항을 잡는다."""
    problems: list[str] = []
    for name, row in terms.items():
        if not row.get("source"):
            problems.append(f"{name}: 출처를 적지 않았다")
        if "weight" not in row:
            problems.append(f"{name}: 저울이 없다")
        joints = row.get("joints")
        if joints is not None and not isinstance(joints, tuple):
            problems.append(f"{name}: 관절 묶음이 tuple이 아니다")
        if row.get("bounded_0_1") and float(row["weight"]) == 0.0:
            problems.append(f"{name}: 0~1 항인데 저울이 0이다 - 확인에 쓸 수 없다")
    return problems


def normalisation_check(logged: Mapping[str, float]) -> list[dict]:
    """0~1 사이 항으로 로그 환산을 확인한다. 범위를 벗어나면 환산이 틀렸다는 뜻."""
    rows = []
    for name, row in TERMS.items():
        if not row.get("bounded_0_1") or name not in logged:
            continue
        raw = logged_raw(logged[name], name)
        rows.append({"term": name, "logged": logged[name],
                     "weight": effective_weight(name), "raw_mean": round(raw, 6),
                     "in_unit_interval": 0.0 <= raw <= 1.0})
    return rows
