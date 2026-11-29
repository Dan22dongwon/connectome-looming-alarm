"""PREPARE 동작: 관절 목표 오프셋 (D37 선택지 (a), D39의 후보들).

연구설계 5장의 PREPARE는 "무릎·몸통 목표를 **제한된 속도로** 변경"이다. 여기서는
정책이 내는 관절 목표 위에 **사다리꼴 오프셋**을 얹는다:

    0 ──rise──▔▔hold▔▔──fall── 0

- 후보는 깊이(`knee_rad`)와 속도(`rise_s`)로 구분한다.
- **D39(사전 등록)**: 후보는 먼저 P-2(위협 없이 200회, 종료 0건)로 거르고, 남은 후보를
  P-4 상한 조건에서 비교해 하나를 고정한다. 감지기를 보고 고르지 않는다.

이 파일에는 시뮬레이터가 들어오지 않는다(시험 가능하게 두기 위해서다).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

#: 실행 시작 후 자세가 안정될 때까지 기다리는 시간 (P-1b에서 첫 종료가 1.5초 이후였다)
SETTLE_S = 3.0

#: [추정] 후보 셋. 깊이와 속도만 다르고 나머지는 같다.
CANDIDATES: tuple[dict[str, Any], ...] = (
    {"name": "shallow_slow", "knee_rad": 0.20, "rise_s": 0.40, "hold_s": 0.60, "fall_s": 0.60},
    {"name": "deep_slow", "knee_rad": 0.35, "rise_s": 0.40, "hold_s": 0.60, "fall_s": 0.60},
    {"name": "deep_fast", "knee_rad": 0.35, "rise_s": 0.20, "hold_s": 0.60, "fall_s": 0.60},
)

#: 오프셋을 넣는 관절 (이름 조각). 무릎을 굽혀 무게중심을 낮춘다.
JOINT_PATTERNS: tuple[str, ...] = ("knee",)


def offset_at(candidate: Mapping[str, Any], t_s: float) -> float:
    """PREPARE 시작 후 `t_s`에서의 관절 목표 오프셋 (rad)."""
    rise, hold, fall = (float(candidate["rise_s"]), float(candidate["hold_s"]),
                        float(candidate["fall_s"]))
    depth = float(candidate["knee_rad"])
    t = float(t_s)
    if t <= 0.0:
        return 0.0
    if t < rise:
        return depth * (t / rise)
    if t < rise + hold:
        return depth
    if t < rise + hold + fall:
        return depth * (1.0 - (t - rise - hold) / fall)
    return 0.0


def max_rate_rad_s(candidate: Mapping[str, Any]) -> float:
    """목표 변경 속도의 상한 (제한된 속도로 바꾼다는 조건의 수치)."""
    return float(candidate["knee_rad"]) / float(candidate["rise_s"])


def action_offset(offset_rad: float, scale: float) -> float:
    """관절 오프셋(rad)을 **행동 단위**로.

    `JointPositionActionCfg(scale=0.5, use_default_offset=True)`이므로
    목표 = 기본자세 + scale × 행동이다. 따라서 행동 오프셋 = rad / scale.
    """
    if not scale:
        raise ValueError("행동 scale이 0이면 오프셋을 넣을 수 없다")
    return float(offset_rad) / float(scale)


def schedule(n_envs: int, repetitions: int, period_s: float, step_dt: float) -> dict[str, Any]:
    """PREPARE를 환경에 나눠 반복한다. 모든 환경이 **같은 시각에** 시작한다."""
    if repetitions % n_envs:
        raise ValueError(f"{repetitions}회를 환경 {n_envs}개로 나눌 수 없다")
    per_env = repetitions // n_envs
    start_steps = [int(round((SETTLE_S + i * period_s) / step_dt)) for i in range(per_env)]
    return {"per_env": per_env, "n_prepare": int(repetitions), "period_s": float(period_s),
            "seconds": SETTLE_S + per_env * float(period_s),
            "start_steps": start_steps}


def verdict(n_terminated: int, n_prepare: int) -> dict[str, Any]:
    """P-2 사전 등록 기준: 종료 0건."""
    out = {"n_terminated": int(n_terminated), "n_prepare": int(n_prepare),
           "passed": int(n_terminated) == 0, "upper_95": None}
    if int(n_terminated) == 0 and n_prepare:
        out["upper_95"] = 1 - 0.05 ** (1 / int(n_prepare))
    return out


def joint_ids(joint_names: Sequence[str]) -> list[int]:
    return [i for i, name in enumerate(joint_names)
            if any(part in name for part in JOINT_PATTERNS)]
