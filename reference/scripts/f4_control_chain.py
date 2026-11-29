"""제어 사슬과 손 관절 목표각 제한(D)의 명세 (D415 §1·§2). 순수 규칙이다.

Isaac Lab의 **정확한 경로** `[확실]` (설치본 `~/isaacsim/IsaacLab`):

| 단계 | 어디 | 무엇 |
|---|---|---|
| ① 날 행동 | `envs/mdp/actions/joint_actions.py:171` | `_raw_actions[:] = actions` (정책 출력 그대로, 자르지 않는다) |
| ② 저울 | `:173` | `_processed_actions = _raw_actions * _scale` (저울 0.5) |
| ③ 기본각 더하기 | `:174` | `_processed_actions.add_(_offset)`, `_offset = default_joint_pos` (`use_default_offset=True`, `:167-168`) |
| ④ **제한** | `:176-177` | `if cfg.clip is not None: _processed_actions.clamp_(min=_clip[:,:,0], max=_clip[:,:,1])` |
| ⑤ 목표 전달 | `:171`(`JointPositionAction.apply_actions`) | `set_joint_position_target_index(target=processed_actions, ...)` |
| ⑥ PD 토크 | `actuators/actuator_pd.py :: ImplicitActuator.compute` | `computed = stiffness·(목표−실제) + damping·(0−속도) + ff`, `applied = clip(computed, ±joint_effort_limit)` |

**따라서 `clip`은 날 행동이 아니라 ④단계의 rad 단위 목표각을 자른다** - 저울과
기본각을 **더한 뒤**다. 이것이 D가 듣는 까닭이고, 날 행동을 자르는 것과 다르다.

**제한 묶음이 어떻게 만들어지는가** `[확실]` (`joint_actions.py:77-85`):

    self._clip = torch.tensor([[-inf, inf]]).repeat(num_envs, action_dim, 1)
    index_list, _, value_list = resolve_matching_names_values(cfg.clip, joint_names)
    self._clip[:, index_list] = torch.tensor(value_list)

정규식에 **걸리지 않은 관절은 (−inf, +inf)로 남고**, `clamp_`는 그 칸에서
**항등**이다. 그래서 손 14개만 적으면 다리·발목의 목표각은 **비트까지 그대로**다
(§2). 이 글의 `clip_tensor`가 같은 구성을 재현하고, 시험이 항등을 확인한다.

**발목까지 자르면 안 되는 까닭** `[확실]`: 발목 목표각은 실제로 한계 밖으로 나간다 -
정지 구간 최대 1.03~1.52 rad, 좌 회피 구간 최대 **4.08 rad**(P0 측정). 즉 37관절을
모두 자르면 그것은 항등이 아니라 **발목 거동을 바꾸는 개입**이다. D는 손 14개만 자른다.

**제한 범위는 단단한 한계로 잡는다** `[확실]`: 연한 한계로 잡으면
`left/right_{four,six}_joint`의 **기본각 0.0이 제한 범위 밖**이 되어 제한이 목표를
0.092로 영구히 밀어 버린다 - 보상 충돌을 결정론적으로 되살리는 셈이다.
`clip_problems`가 기본각을 품지 않는 범위를 **거부한다**.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: `[확실]` 관절 모수의 출처. D410 감사가 자산에서 그대로 적은 판이다.
JOINT_SOURCE = PROJECT_ROOT / "reports" / "f4_safety_audit_P0_val20261119.json"

#: `[확실]` 행동 저울 (`velocity_env_cfg.py:155`, 37관절 공통).
ACTION_SCALE = 0.5
#: `[확실]` 손 관절을 고르는 정규식. `joint_deviation_fingers`가 받는 14개와 같다.
HAND_PATTERNS = (".*_five_joint", ".*_three_joint", ".*_six_joint",
                 ".*_four_joint", ".*_zero_joint", ".*_one_joint",
                 ".*_two_joint")
#: `[확실]` 구동기 묶음별 PD 게인과 토크 상한 (`unitree.py :: G1_CFG.actuators`).
ACTUATOR_GROUPS: dict[str, dict[str, Any]] = {
    "legs": {"patterns": (".*_hip_yaw_joint", ".*_hip_roll_joint",
                          ".*_hip_pitch_joint", ".*_knee_joint", "torso_joint"),
             "stiffness": {".*_hip_yaw_joint": 150.0, ".*_hip_roll_joint": 150.0,
                           ".*_hip_pitch_joint": 200.0, ".*_knee_joint": 200.0,
                           "torso_joint": 200.0},
             "damping": 5.0, "effort_limit": 300.0},
    "feet": {"patterns": (".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
             "stiffness": 20.0, "damping": 2.0, "effort_limit": 20.0},
    "arms": {"patterns": (".*_shoulder_pitch_joint", ".*_shoulder_roll_joint",
                          ".*_shoulder_yaw_joint", ".*_elbow_pitch_joint",
                          ".*_elbow_roll_joint") + HAND_PATTERNS,
             "stiffness": 40.0, "damping": 10.0, "effort_limit": 300.0},
}


def load_joints(path: Path = JOINT_SOURCE) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))["setup"]["joints"]
    return sorted((dict(r) for r in rows), key=lambda r: r["index"])


def matches(joint: str, patterns: Sequence[str]) -> bool:
    return any(re.fullmatch(p, joint) is not None for p in patterns)


def actuator_of(joint: str) -> str:
    for name, group in ACTUATOR_GROUPS.items():
        if matches(joint, group["patterns"]):
            return name
    raise KeyError(f"어느 구동기 묶음에도 없는 관절이다: {joint}")


def gains(joint: str) -> tuple[float, float, float]:
    """`(stiffness, damping, effort_limit)`."""
    group = ACTUATOR_GROUPS[actuator_of(joint)]
    stiffness = group["stiffness"]
    if isinstance(stiffness, dict):
        hit = next((v for p, v in stiffness.items()
                    if re.fullmatch(p, joint) is not None), None)
        if hit is None:
            raise KeyError(f"{joint}: 묶음 안에 stiffness가 없다")
        stiffness = hit
    return float(stiffness), float(group["damping"]), float(group["effort_limit"])


# --------------------------------------------------------------------------- #
# ①~⑥ 사슬
# --------------------------------------------------------------------------- #

def scaled_action(raw_action: float, scale: float = ACTION_SCALE) -> float:
    """② 저울만 먹인 값. 기본각은 아직 더하지 않는다."""
    return float(raw_action) * float(scale)


def processed_target(raw_action: float, default_rad: float,
                    scale: float = ACTION_SCALE,
                    clip: tuple[float, float] | None = None) -> float:
    """③+④ PD 제어기가 실제로 받는 목표각 (rad).

    `clip`이 `None`이면 자르지 않는다 - 지금 저장소의 상태다.
    """
    target = scaled_action(raw_action, scale) + float(default_rad)
    if clip is None:
        return target
    low, high = float(clip[0]), float(clip[1])
    if low > high:
        raise ValueError(f"제한 범위가 뒤집혔다: {clip}")
    return min(max(target, low), high)


def pd_torque(target_rad: float, joint_pos_rad: float, joint_vel_rad_s: float,
              stiffness: float, damping: float, effort_limit: float,
              feedforward_nm: float = 0.0) -> dict:
    """⑥ 상한 전후의 토크를 함께 돌려준다 - 어디서 잘렸는지 보이게."""
    computed = (float(stiffness) * (float(target_rad) - float(joint_pos_rad))
                - float(damping) * float(joint_vel_rad_s)
                + float(feedforward_nm))
    applied = max(-float(effort_limit), min(float(effort_limit), computed))
    return {"computed_nm": computed, "applied_nm": applied,
            "saturated": abs(computed) > float(effort_limit),
            "position_error_rad": float(target_rad) - float(joint_pos_rad)}


def chain(joint: Mapping[str, Any], raw_action: float, joint_pos_rad: float,
          joint_vel_rad_s: float = 0.0, *, clip: bool = False,
          scale: float = ACTION_SCALE) -> dict:
    """①→⑥ 한 관절의 사슬 전체. `clip=True`면 단단한 한계로 자른다."""
    stiffness, damping, limit = gains(joint["name"])
    bounds = ((float(joint["hard_lower_rad"]), float(joint["hard_upper_rad"]))
              if clip else None)
    target = processed_target(raw_action, joint["default_rad"], scale, bounds)
    torque = pd_torque(target, joint_pos_rad, joint_vel_rad_s,
                       stiffness, damping, limit)
    return {
        "joint": joint["name"],
        "raw_action": float(raw_action),
        "scaled_action": scaled_action(raw_action, scale),
        "default_rad": float(joint["default_rad"]),
        "target_rad": target,
        "clipped": bounds is not None and target != processed_target(
            raw_action, joint["default_rad"], scale, None),
        "joint_pos_rad": float(joint_pos_rad),
        "stiffness": stiffness, "damping": damping, "effort_limit_nm": limit,
        **torque,
    }


# --------------------------------------------------------------------------- #
# 제한 묶음 - `JointAction.__init__`의 구성을 그대로 재현한다
# --------------------------------------------------------------------------- #

def clip_tensor(joint_names: Sequence[str],
                clip_cfg: Mapping[str, tuple[float, float]]
                ) -> list[tuple[float, float]]:
    """`_clip`을 재현한다: 걸리지 않은 칸은 **(−inf, +inf)로 남는다**."""
    out: list[tuple[float, float]] = [(-math.inf, math.inf)] * len(joint_names)
    for pattern, value in clip_cfg.items():
        hit = [i for i, name in enumerate(joint_names)
               if re.fullmatch(pattern, name) is not None]
        if not hit:
            raise KeyError(f"어느 관절도 잡지 못하는 정규식이다: {pattern}")
        for i in hit:
            out[i] = (float(value[0]), float(value[1]))
    return out


def clamp(values: Sequence[float],
          bounds: Sequence[tuple[float, float]]) -> list[float]:
    """`torch.clamp_`와 **같은 셈**이다. (−inf, +inf) 칸에서는 항등이다.

    비유한 값의 처리 `[확실]` (CPU torch로 확인했다):

    - `+inf` → 상한으로 잘린다 · `-inf` → 하한으로 잘린다.
    - **`NaN`은 살아남는다.** 자르기는 NaN을 걸러 주지 **않는다**. 그래서 정책이
      NaN을 내면 그대로 PD 목표로 들어간다 - A1은 NaN을 고정 벌점으로 바꾸지만
      자르기는 그렇게 하지 못한다. 측정에서 `non_finite_action_share`를 따로
      세고, 0이 아니면 배선 결함으로 다룬다 (D416 §2).
    """
    if len(values) != len(bounds):
        raise ValueError("칸 수가 다르다")
    out: list[float] = []
    for v, (lo, hi) in zip(values, bounds):
        x = float(v)
        if math.isnan(x):
            out.append(x)                 # torch와 같다 - NaN이 전파된다
            continue
        out.append(min(max(x, lo), hi))
    return out


def nonfinite_report(values: Sequence[float]) -> dict:
    """비유한 값을 **세어 남긴다**. 0으로 바꾸지 않는다 (규칙 5)."""
    nan = sum(1 for v in values if math.isnan(float(v)))
    inf = sum(1 for v in values
              if math.isinf(float(v)))
    return {"n": len(values), "nan": nan, "inf": inf,
            "share": round((nan + inf) / len(values), 6) if values else None,
            "clip_catches_inf": True, "clip_catches_nan": False}


def hand_clip_cfg(joints: Sequence[Mapping[str, Any]] | None = None
                  ) -> dict[str, tuple[float, float]]:
    """D가 쓸 `cfg.clip` 사전. 손 14개를 **각자의 단단한 한계**로 자른다."""
    joints = joints if joints is not None else load_joints()
    out: dict[str, tuple[float, float]] = {}
    for joint in joints:
        if not matches(joint["name"], HAND_PATTERNS):
            continue
        out[f"{joint['name']}"] = (float(joint["hard_lower_rad"]),
                                   float(joint["hard_upper_rad"]))
    return out


def clip_problems(clip_cfg: Mapping[str, tuple[float, float]],
                  joints: Sequence[Mapping[str, Any]] | None = None) -> list[str]:
    """제한 사전의 흠을 잡는다.

    규칙 `[확실]`:

    1. 범위가 뒤집히면 안 된다.
    2. **기본각을 품어야 한다** - 품지 않으면 제한이 기본 자세를 영구히 밀어내고
       `joint_deviation_fingers`와 결정론적으로 싸운다 (연한 한계를 쓰면 생긴다).
    3. 단단한 한계보다 **넓으면 안 된다** - 넓으면 아무것도 막지 못한다.
    4. 손이 아닌 관절은 담지 않는다 - D는 손만 다룬다 (§2).
    """
    joints = joints if joints is not None else load_joints()
    by_name = {j["name"]: j for j in joints}
    problems: list[str] = []
    for pattern, (low, high) in clip_cfg.items():
        hit = [n for n in by_name if re.fullmatch(pattern, n) is not None]
        if not hit:
            problems.append(f"{pattern}: 어느 관절도 잡지 못한다")
            continue
        if float(low) > float(high):
            problems.append(f"{pattern}: 범위가 뒤집혔다 ({low}, {high})")
        for name in hit:
            joint = by_name[name]
            if not matches(name, HAND_PATTERNS):
                problems.append(
                    f"{name}: 손 관절이 아니다 - D는 손 14개만 자른다 "
                    f"(발목 목표각은 회피에서 한계 밖 4.08 rad까지 가므로 "
                    f"자르면 거동이 바뀐다)")
            if not (float(low) <= float(joint["default_rad"]) <= float(high)):
                problems.append(
                    f"{name}: 제한 범위 ({low}, {high})가 기본각 "
                    f"{joint['default_rad']}을 품지 않는다 - 연한 한계를 쓰면 "
                    f"생기는 흠이다")
            if (float(low) < float(joint["hard_lower_rad"])
                    or float(high) > float(joint["hard_upper_rad"])):
                problems.append(
                    f"{name}: 제한 범위가 단단한 한계 "
                    f"[{joint['hard_lower_rad']}, {joint['hard_upper_rad']}]보다 넓다")
    return problems


def untouched_joints(joint_names: Sequence[str],
                     clip_cfg: Mapping[str, tuple[float, float]]) -> list[str]:
    """제한이 **건드리지 않는** 관절 이름. (−inf, +inf)로 남는 칸이다."""
    bounds = clip_tensor(joint_names, clip_cfg)
    return [name for name, (lo, hi) in zip(joint_names, bounds)
            if lo == -math.inf and hi == math.inf]


# --------------------------------------------------------------------------- #
# 기록된 사슬 (D411 측정) - 끝에서 끝까지 맞추는 시험 자료
# --------------------------------------------------------------------------- #

#: `[확실]` `right_six_joint`에서 **실측**된 사슬. `docs/f4_safety_audit.md:155-157`.
#: 토크는 `robot.data.applied_torque`로 쟀고 PD 셈과 0.00 N·m 차로 맞는다.
RECORDED_CHAIN: tuple[dict[str, Any], ...] = (
    {"policy": "v5", "joint": "right_six_joint", "raw_action": -9.571,
     "target_rad": -4.7855, "joint_pos_rad": -0.019, "measured_nm": -190.66},
    {"policy": "f4mlast_s20271101", "joint": "right_six_joint",
     "raw_action": -21.682, "target_rad": -10.8408, "joint_pos_rad": -0.030,
     "measured_nm": -300.00},
)
