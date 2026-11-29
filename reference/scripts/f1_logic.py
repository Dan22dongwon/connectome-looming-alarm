"""F-1(공 피하기 타당성)의 기하·판정 규칙 (사전 등록 `docs/plan_dodge.md` 5절).

시뮬레이터를 불러오지 않는다. 실행은 `scripts/f1_dodge.py`.
"""

from __future__ import annotations

import math
import random
from typing import Any

#: 자극: 농구공 7호 (사용자 지정, FIBA 규격 범위 안)
BALL_MASS_KG = 0.6
BALL_DIAMETER_M = 0.24
BALL_RADIUS_M = BALL_DIAMETER_M / 2

#: 속도 세 단계 (5 m/s만 문헌 뒷받침, 10은 [추정], 15는 [모름])
SPEEDS_M_S: tuple[float, ...] = (5.0, 10.0, 15.0)

#: 방향 (D53) - 물체가 **오는 쪽**의 방위각. 몸체 +x가 앞, +y가 왼쪽
BEARINGS_DEG: tuple[float, ...] = (0.0, 25.0, -25.0)

#: 발사 거리 - 그 거리에서 공의 각크기가 3.44°이고 5°(E0 최소)에 닿는 거리가 2.75 m다
LAUNCH_DISTANCE_M = 4.0

#: 회피 동작을 시작하는 선행 시간
LEADS_S: tuple[float, ...] = (0.2, 0.4, 0.6, 1.0)

#: 주 지표 (D65): **전신** - 어느 링크든 접촉하면 피격. 빈 튜플은 "전부"를 뜻한다.
HIT_BODIES_WHOLE_BODY: tuple[str, ...] = ()

#: 보조 지표 ①: 몸통·머리만 (D64에서 주 지표였던 것, 이제 보조)
HIT_BODIES: tuple[str, ...] = ("pelvis", "torso_link", "logo_link", "head_link")

#: `[탐색]` 팔·손 접촉 (피하면서 팔로 막는 경우를 가른다)
ARM_BODIES: tuple[str, ...] = tuple(
    f"{side}_{part}"
    for side in ("left", "right")
    for part in ("shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link",
                 "elbow_pitch_link", "elbow_roll_link", "palm_link",
                 "one_link", "two_link", "three_link", "four_link", "five_link", "six_link"))

#: 보조 지표 ③: 다리·발만
LEG_BODIES: tuple[str, ...] = tuple(
    f"{side}_{part}"
    for side in ("left", "right")
    for part in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link",
                 "ankle_pitch_link", "ankle_roll_link"))

#: 넘어짐(안전 지표)을 우리가 직접 셀 때 쓰는 규칙 - 환경 기본 정의와 같다
FALL_BODY = "torso_link"
FALL_FORCE_N = 1.0

#: 조준 분포. D64의 원래 값은 U(0.10, 0.40) x U(-0.08, 0.08)였으나, 그 구간에는 몸통
#: 충돌체 위끝(0.32)과 머리 아래끝(0.31) 사이의 **빈 틈**과 몸통 아래쪽 바깥이 들어 있다.
#: 그래서 **충돌체 안쪽으로 좁혔다**(D64가 허용한 "좁히고 기록"). 원래 값도 남긴다.
AIM_HEIGHT_RANGE_M_ORIGINAL = (0.10, 0.40)
AIM_HEIGHT_RANGE_M = (0.05, 0.31)          # 몸통 충돌체(중심 0.147, 높이 0.347) 안쪽
AIM_LATERAL_RANGE_M = (-0.08, 0.08)

#: "동작 없음" 피격률 관문 (D64)
NO_ACTION_HIT_GATE = 0.90

#: 자산 (D64)
ASSET = "g1.usd"

#: 하위 제어기(Rough-G1)가 받는 명령의 한계 (`flat_env_cfg.py`의 학습 범위)
MAX_LIN_VEL = 1.0
MAX_ANG_VEL = 1.0


def momentum(speed_m_s: float) -> float:
    """공의 운동량 (N·s). P-3의 넘어짐 경계 180 N·s와 견주기 위한 값."""
    return BALL_MASS_KG * float(speed_m_s)


def flight_time(speed_m_s: float, distance_m: float = LAUNCH_DISTANCE_M) -> float:
    return float(distance_m) / float(speed_m_s)


def usable_lead(lead_s: float, speed: float, distance_m: float = LAUNCH_DISTANCE_M) -> bool:
    """선행이 비행 시간보다 길면 **공이 출발하기 전**에 움직이기 시작한다.

    그 자체는 가능하지만(정답 정보이므로) 비행보다 **훨씬** 길면 회피가 아니라 미리 비켜서
    있는 것이 된다. 비행 시간의 2배까지만 쓴다.
    """
    return float(lead_s) <= 2.0 * flight_time(speed, distance_m)


def launch_xy(bearing_deg: float, distance_m: float = LAUNCH_DISTANCE_M) -> tuple[float, float]:
    """발사 위치 (로봇 기준 평면 좌표)."""
    angle = math.radians(float(bearing_deg))
    return (float(distance_m) * math.cos(angle), float(distance_m) * math.sin(angle))


def launch_velocity(bearing_deg: float, speed_m_s: float) -> tuple[float, float]:
    """공의 속도 벡터 - 발사 지점에서 로봇을 향한다."""
    angle = math.radians(float(bearing_deg))
    return (-float(speed_m_s) * math.cos(angle), -float(speed_m_s) * math.sin(angle))


def dodge_command(action: str, bearing_deg: float) -> dict[str, float]:
    """회피 동작을 하위 제어기의 **이동 명령**으로 (D60의 구조).

    A: 공이 오는 쪽의 반대로 최대 횡속도. B: 몸통 회전. 'none': 명령 없음.
    """
    if action == "none":
        return {"vx": 0.0, "vy": 0.0, "yaw": 0.0}
    # 정면(0°)은 한쪽을 정해 쓴다 - 좌우가 대칭이라 선택이 결과를 바꾸지 않는다 `[추정]`
    sign = -1.0 if float(bearing_deg) >= 0 else 1.0
    if action == "A":
        return {"vx": 0.0, "vy": sign * MAX_LIN_VEL, "yaw": 0.0}
    if action == "B":
        return {"vx": 0.0, "vy": 0.0, "yaw": sign * MAX_ANG_VEL}
    # D73: 하위 제어기가 **실제로 낼 수 있는** 동작. 학습 명령 범위가
    # lin_vel_x (0, 1) · lin_vel_y **(0, 0)** · ang_vel_z (−1, 1)이라
    # 횡속도(A)는 2초에 0.07 m밖에 못 움직인다(`reports/f1_mobility.json`).
    if action == "C":                       # 전진 (0.8초에 0.52 m)
        return {"vx": MAX_LIN_VEL, "vy": 0.0, "yaw": 0.0}
    if action == "D":                       # 공 반대쪽으로 돌면서 전진
        return {"vx": MAX_LIN_VEL, "vy": 0.0, "yaw": sign * MAX_ANG_VEL}
    raise KeyError(f"모르는 회피 동작: {action!r}")


def _wilson(n_hit: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (float("nan"), float("nan"))
    p = n_hit / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def judge_dodge(without: tuple[int, int], with_dodge: tuple[int, int]) -> dict[str, Any]:
    """사전 등록 합격 기준: **회피율이 '동작 없음'보다 높고 95 % 구간 비중첩**."""
    a_hit, a_n = without
    b_hit, b_n = with_dodge
    avoid_a, avoid_b = 1 - a_hit / a_n, 1 - b_hit / b_n
    # 회피율의 구간 = 피격률 구간을 뒤집은 것
    ci_a = tuple(sorted(1 - x for x in _wilson(a_hit, a_n)))
    ci_b = tuple(sorted(1 - x for x in _wilson(b_hit, b_n)))
    overlap = not (ci_b[0] > ci_a[1] or ci_a[0] > ci_b[1])
    return {
        "n_without": a_n, "n_with": b_n, "hit_without": a_hit, "hit_with": b_hit,
        "avoid_without": avoid_a, "avoid_with": avoid_b,
        "ci95_avoid_without": [round(x, 3) for x in ci_a],
        "ci95_avoid_with": [round(x, 3) for x in ci_b],
        "gain": avoid_b - avoid_a,
        "overlap": overlap,
        "passed": bool(avoid_b > avoid_a and not overlap),
    }


def aim_offsets(n: int, rng) -> tuple[list[float], list[float]]:
    """조준점의 높이·좌우 오프셋을 사전 등록한 분포에서 뽑는다 (D64)."""
    heights = [float(rng.uniform(*AIM_HEIGHT_RANGE_M)) for _ in range(int(n))]
    lateral = [float(rng.uniform(*AIM_LATERAL_RANGE_M)) for _ in range(int(n))]
    return heights, lateral


def gate_passed(hit_rate: float) -> bool:
    """회피율 비교를 진행해도 되는가 (동작 없음 피격률 관문)."""
    return float(hit_rate) >= NO_ACTION_HIT_GATE


#: 피하려면 비켜야 하는 거리 = 몸통 반폭 + 공 반지름 (D73의 기준)
CLEAR_DISTANCE_M = 0.256 / 2 + BALL_RADIUS_M

# --------------------------------------------------------------------------- #
# D236 ④ 필요 회피 거리 실측 - 조준 오프셋을 쓸어 **전신 접촉**으로 경계를 찾는다
# --------------------------------------------------------------------------- #
#: 쓸어 보는 조준 좌우 오프셋 (m). 0.248(몸통 상자 기준)을 가운데 끼고 양쪽으로 벌린다.
CLEAR_NEED_OFFSETS_M = (0.0, 0.10, 0.15, 0.20, 0.25, 0.28, 0.31, 0.34, 0.37, 0.40, 0.45)

#: 필요 변위를 적어 줄 조준 오프셋 (지시 4). 0.10~0.20은 F-3 주 조건의 범위다.
CLEAR_NEED_AIMS_M = (0.0, 0.10, 0.15, 0.20)

#: 경계 판정 기준: 전신 피격률이 이 값 **이하**로 내려가면 "맞지 않는다"로 본다.
CLEAR_NEED_THRESHOLD = 0.05

#: 함께 적는 기준들 (주 기준이 앞). 민감도를 보기 위한 것이고 판정은 주 기준으로 한다.
CLEAR_NEED_THRESHOLDS = (0.05, 0.10, 0.01)


def clearing_offset(curve, threshold: float = CLEAR_NEED_THRESHOLD):
    """전신 피격률이 기준 이하로 **내려가 그대로 머무는** 최소 조준 오프셋.

    `curve`는 `(오프셋, 피격률)`의 모음이고 순서는 상관없다. 한 격자점만 내려갔다
    다시 올라가면 그 점은 경계가 아니다 - 더 큰 오프셋이 전부 기준 이하여야 한다.
    측정값이 없는 점(`None`)은 **'피격 없음'이 아니다**(규칙 5): 그 점이 경계일 수도
    있으므로 더 작은 경계를 주장하지 않고 `None`(판정 불가)을 돌려준다.
    """
    points = sorted(((float(offset), rate) for offset, rate in curve),
                    key=lambda pair: pair[0])
    for index, (offset, rate) in enumerate(points):
        if rate is None:
            return None
        tail = [r for _, r in points[index:]]
        if any(r is None for r in tail):
            continue
        if all(float(r) <= float(threshold) for r in tail):
            return offset
    return None


def required_displacement(curve, aim_m: float,
                          threshold: float = CLEAR_NEED_THRESHOLD):
    """조준 오프셋 `aim_m`에서 맞지 않으려면 몸통 중심이 움직여야 하는 거리.

    조준점은 **발사 순간의 루트 위치 기준**이므로(`f1_dodge.py`) 몸을 d만큼 옮기는 것은
    조준을 d만큼 옮기는 것과 같다. 따라서 필요 변위 = 경계 오프셋 − 조준 오프셋이다.
    경계를 못 찾으면 `None`이고, 조준이 이미 경계 밖이면 0.0이다.
    """
    boundary = clearing_offset(curve, threshold)
    if boundary is None:
        return None
    return max(0.0, float(boundary) - float(aim_m))

def lead_aim_lateral_error(aim_xy, root_arrival_xy, offset_world_xy,
                           yaw_launch: float) -> float:
    """선행 조준이 남긴 좌우 오차. **일부러 넣은 조준 오프셋은 빼고 잰다** (D237 보탬).

    조준점은 `루트(발사 순간) + 몸 기준 오프셋 + 선행 보정`이다. 완벽한 선행 보정이란
    공이 닿는 순간의 루트에 오프셋을 얹은 점을 겨눈 것이므로, 남은 오차는
    `조준점 − (도착 루트 + 오프셋)`이고 그 **몸 기준 좌우 성분**만 센다. 좌우 축은
    발사 순간의 요에서 구한다(오프셋을 그 좌표계에서 넣었다).

    처음 쓴 계산은 `|조준점.y − 루트.y|`여서 오프셋이 섞여 있었다 - 정지 자세에서도
    0이 아니었다. 규칙(격자 간격 0.03 m)은 그대로 두고 재는 양을 고친 것이다.
    """
    err_x = float(aim_xy[0]) - (float(root_arrival_xy[0]) + float(offset_world_xy[0]))
    err_y = float(aim_xy[1]) - (float(root_arrival_xy[1]) + float(offset_world_xy[1]))
    axis_x, axis_y = -math.sin(float(yaw_launch)), math.cos(float(yaw_launch))
    return abs(err_x * axis_x + err_y * axis_y)


# --------------------------------------------------------------------------- #
# 2차 저수준 제어기(v2) - D235의 합격 기준 다섯과 D236의 보탬 (결과 보기 전에 썼다)
# --------------------------------------------------------------------------- #
#: 학습 설정 (D235·D236 ①)
V2_SEEDS: tuple[int, ...] = (20271101, 20240312, 20250615)
V2_LIN_VEL_Y = (-2.0, 2.0)              # 주 설정
V2_EXPLORE_LIN_VEL_Y = (-3.0, 3.0)      # 시드 1개만, `[탐색]`, 선택 대상 아님
V2_REL_STANDING_ENVS = 0.25             # 재고 0.02 → 정지를 배우게 한다
V2_ITERATIONS = 3000

#: 기준 ② - 합격선은 **다시 잰 v1 값**이고 이 값은 목표일 뿐이다 (D236 ②)
V2_CLEAR_TARGET_S = 0.35
#: 기준 ② - 합격선 거리. **④의 실측이 이것을 바꾸지 않는다**(D236 ④) - 1차와 비교
#: 가능해야 하므로 몸통 상자 기준 0.248 m 그대로다.
V2_CLEAR_PASS_DISTANCE_M = CLEAR_DISTANCE_M
#: ⑤ 비우는 시간을 재는 거리 (m, D239). 합격선은 **0.248 하나**이고 나머지는
#: ④의 실측 필요 변위다 - 주 조건 조준 0.15 → **0.22** · 0.10 → 0.27 · 중앙 조준 → 0.37
#: (`reports/f1_clear_need.json`, 정지 자세·기준 0.05). D236 ⑤의 0.40·0.55는 근거 없는
#: 라운드 값이어서 실측값으로 바꿨다. v1·v2를 **같은 거리 집합**으로 잰다.
V2_CLEAR_DISTANCES_M = (0.22, V2_CLEAR_PASS_DISTANCE_M, 0.27, 0.37)


def clear_distances(values=None) -> tuple[float, ...]:
    """비우는 시간을 재는 거리 집합. 인자가 없으면 **등록 집합**(D239)이다.

    측정에 거리를 더 끼울 때 쓴다(D259는 0.17을 더한다). 합격선 거리(0.248)는 반드시
    남아 있어야 하고, 오름차순·중복 없음을 요구한다 - 판정 코드가 순서를 믿는다.
    """
    if values is None:
        return V2_CLEAR_DISTANCES_M
    distances = tuple(round(float(v), 4) for v in values)
    if not distances:
        raise ValueError("거리 집합이 비었다")
    if len(set(distances)) != len(distances):
        raise ValueError(f"거리가 중복됐다: {distances}")
    if distances != tuple(sorted(distances)):
        raise ValueError(f"거리는 오름차순이어야 한다: {distances}")
    if round(float(V2_CLEAR_PASS_DISTANCE_M), 4) not in distances:
        raise ValueError(f"합격선 거리 {V2_CLEAR_PASS_DISTANCE_M}가 집합에 없다: {distances}")
    return distances

#: ⑦ 포화 판정의 허용 증가분 (m/s, D238). 명령을 더 키워도 실현이 이만큼도 늘지
#: 않으면 포화로 본다.
V2_SATURATION_TOL_VY = 0.05

#: 기준 ③ - 정지 중 발 접촉점 이동 상한
V2_STAND_FOOT_TRAVEL_M = 0.05
#: 기준 ④ - 회피 동작 중 넘어짐 상한
V2_DODGE_FALL_RATE = 0.01


#: 정지 중 발 이동 벌점의 저울 (D240, 사용자 결정). 재고 `feet_slide` −0.1의 5배를
#: **정지에서만** 매기고, 추종 보상 +1.0보다 작게 둔다.
V2_STAND_PENALTY_WEIGHT = -0.5


def v2_reward_plan(rewards) -> dict:
    """v2에서 **더하는 보상 항**의 명세 (D240). 기존 항은 건드리지 않는다.

    D235는 새 항 **둘**을 적었지만(정지 중 발 이동 벌점 · 출발 가속 보상) 사전 측정이
    "명령 범위만 넓혀도 0.248 m를 **0.341 s**에 비운다"(목표 0.35 아래)를 보였으므로
    **출발 가속 보상은 넣지 않는다**(사용자 결정 2026-10-28) - 저울이 등록되지 않은 새
    항은 1차와의 비교에 변수만 더한다. 대신 기준 ②는 측정값으로 확인한다.

    `rewards`는 읽기만 한다(기존 저울이 1차 값인지 보고에 적을 수 있게 돌려준다).
    """
    return {
        "stand_still_foot_travel": {
            "weight": V2_STAND_PENALTY_WEIGHT,
            "func": "scripts.f1_rewards_v2.stand_still_foot_travel",
            "gate": f"|cmd| < {STAND_COMMAND_THRESHOLD}",
            "why": ("재고 feet_air_time은 |cmd| > 0.1에서만 발 들기를 보상하므로 정지 중 "
                    "걸음을 벌하지 않는다 - v1은 30초에 발이 2.71 m 벗어난다"),
            "why_not_launch_accel": ("출발 가속 보상은 넣지 않는다 - 명령 ±2.0만으로 "
                                     "0.341 s(목표 0.35 아래)이고, 새 항은 1차와의 비교에 "
                                     "변수를 더한다 (D240, 사용자 결정)"),
        },
        "unchanged_weights": {
            name: float(getattr(rewards, name).weight)
            for name in ("feet_air_time", "feet_slide", "flat_orientation_l2",
                         "track_lin_vel_xy_exp")
            if getattr(rewards, name, None) is not None
        },
    }


#: 정지로 보는 명령 크기 (재고 `feet_air_time`의 게이트와 같은 값, D235에서 확인)
STAND_COMMAND_THRESHOLD = 0.1


def standing_foot_penalty(foot_speeds, contacts, command_xy, *,
                          threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """정지 명령일 때 **접지 중인 발의 이동 속도 합** (D235의 새 벌점 항의 규칙).

    명령 크기가 문턱을 넘으면 **0**이다 - 회피 동작을 늦추는 벌점이 되지 않게 한다.
    공중인 발은 세지 않는다(발 들기 자체는 `feet_air_time`이 본다). 저울은 D240에
    등록하고, 여기서 정하는 것은 **무엇을 세는가**뿐이다.
    """
    command = math.hypot(float(command_xy[0]), float(command_xy[1]))
    if command >= float(threshold):
        return 0.0
    return float(sum(float(speed) for speed, touching in zip(foot_speeds, contacts)
                     if touching))


#: 1차 학습이 쓴 로봇 (D240 보탬). 측정·실험 쪽은 `ASSET`(g1.usd) 그대로다 (D64).
V2_TRAINING_ASSET = "g1_minimal.usd"

#: 1차 학습 설정의 값 (`logs/rsl_rl/g1_rough/2026-10-20_13-34-40/params/env.yaml`).
#: v2는 **등록된 차이만** 두고 나머지는 이 값이어야 한다 - 다르면 학습에 들어가지 않는다.
V2_TRAINING_BASELINE: dict = {
    "lin_vel_x": (0.0, 1.0),
    "ang_vel_z": (-1.0, 1.0),
    "episode_length_s": 20.0,
    "decimation": 4,
    "sim_dt": 0.005,
    "add_base_mass": True,
    "asset": V2_TRAINING_ASSET,
}
#: 등록된 차이 - 관문이 보지 않는 칸 (D235 · D236 ①)
V2_REGISTERED_DIFFS = ("terrain_type", "terrain_generator", "terrain_curriculum",
                       "push_robot", "base_external_force_torque",
                       "rel_standing_envs", "lin_vel_y")


def v2_training_baseline_problems(seen) -> list:
    """1차 학습과 **달라진 칸**을 센다 (등록된 차이는 빼고). 비어 있어야 학습에 들어간다.

    측정용 보조 함수를 학습에 그대로 쓰면 명령 범위가 0이 되는 길이 있었다(연기 시험에서
    `lin_vel_x = (0.0, 0.0)`로 들켰다). 전진 명령 없이 3,000 반복을 돌리면 1.6시간을
    버리므로, 값으로 막는다.
    """
    problems = []
    for key, want in V2_TRAINING_BASELINE.items():
        if key in V2_REGISTERED_DIFFS:
            continue
        got = seen.get(key, "없음")
        if isinstance(want, tuple):
            got = tuple(got) if isinstance(got, (list, tuple)) else got
        if got != want:
            problems.append(f"{key}: 1차는 {want}인데 {got}다")
    return problems


# --------------------------------------------------------------------------- #
# 3차 저수준 제어기(v3) - D245. v2가 미달한 네 원인을 고친다 (D242 · D244)
# --------------------------------------------------------------------------- #
#: 반복 수를 1차와 같은 5,000으로 되돌린다 (3,000은 짧았다, D244)
V3_ITERATIONS = 5000
#: 기준 ⑥ 자세 (사용자 결정). G1 기본 선 자세는 무릎 **0.42 rad** · 높이 **0.74 m**다.
V3_STAND_KNEE_MAX = 0.6
V3_STAND_HEIGHT_MIN = 0.70
#: 몸높이 보상의 목표 (기본 선 높이 그대로)
V3_TARGET_HEIGHT_M = 0.74
#: 새 저울 (D245) - 모두 `[추정]`이고 근거는 D245에 적었다
V3_AIR_PENALTY_WEIGHT = -0.25        # 정지 중 공중인 발 하나당
V3_KNEE_DEVIATION_WEIGHT = -0.5      # 무릎 기본값에서의 편차 (재고 hip은 −0.1)
V3_BASE_HEIGHT_WEIGHT = -10.0        # base_height_l2는 제곱 오차라 저울이 커야 듣는다
V3_LAUNCH_WEIGHT = 0.5               # 출발 0.3 s 동안의 명령 방향 횡속도
#: 출발 가속 보상을 주는 창 (D235의 "명령 전환 뒤 첫 0.3 s")
V3_LAUNCH_WINDOW_S = 0.3


def standing_air_penalty(contacts, command_xy, *,
                         threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """정지 명령일 때 **공중인 발의 수** (D245 ㉮). 명령이 있으면 0이다.

    왜 필요한가 `[확실]`: v2의 벌점은 재고 `feet_slide` 꼴이라 **접지 중** 발 속도만
    셌다 - 그래서 정지 중 발을 끌지 말라고 벌하니 **드는 쪽으로 피했다**(발 이동
    2.71 → 0.84~1.15 m인데 동시 공중은 9.7만 → 98만~275만, D242). 세는 양을 넓힌다.
    """
    command = math.hypot(float(command_xy[0]), float(command_xy[1]))
    if command >= float(threshold):
        return 0.0
    return float(sum(1 for touching in contacts if not touching))


def launch_window_steps(policy_dt: float,
                        window_s: float = V3_LAUNCH_WINDOW_S) -> int:
    """출발 보상 창의 정책 스텝 수 (반올림)."""
    return max(1, int(round(float(window_s) / float(policy_dt))))


def launch_accel_reward(lateral_vel: float, command_y: float, steps_since_change: int,
                        *, window_steps: int,
                        threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """명령 전환 뒤 **첫 창 안에서** 명령 방향 횡속도 (D245 ㉰ · D235의 정의).

    창을 벗어나면 0이고, 명령과 반대 방향이면 0으로 자른다(뒤로 가는 것을 보상하지
    않는다). 정지 명령에서는 0이다 - 정지 벌점과 싸우지 않게 한다.

    왜 되살리는가 `[확실]`: v2는 정상 속도는 빨라졌는데(0.97 → 1.81~2.09 m/s) 0.248 m를
    비우는 시간이 **느려졌고**(0.341 → 0.4278 s) 손실이 **전부 0 → 0.22 m 구간**에서
    났다(구간 속도 0.700 → 0.546 m/s, D244). 그 구간을 직접 보상한다.
    """
    if abs(float(command_y)) < float(threshold):
        return 0.0
    if not 1 <= int(steps_since_change) <= int(window_steps):
        return 0.0
    towards = float(lateral_vel) * (1.0 if float(command_y) > 0 else -1.0)
    return max(0.0, towards)


def v3_reward_plan() -> dict:
    """v3에서 **더하는 보상 항 다섯**의 명세와 저울 (D245). 기존 항은 건드리지 않는다.

    저울은 모두 `[추정]`이다 - 근거를 각 항의 `why`에 적었고, 하나도 통과하지 못하면
    저울을 올리지 않고 그 사실을 보고한다(D235의 방식 그대로).
    """
    return {
        "added": {
            "stand_still_foot_travel": {
                "weight": V2_STAND_PENALTY_WEIGHT,
                "func": "scripts.f1_rewards_v2.stand_still_foot_travel",
                "why": "v2에서 발 이동을 2.71 → 0.84~1.15 m로 줄인 항이다 - 그대로 둔다",
            },
            "stand_still_feet_air": {
                "weight": V3_AIR_PENALTY_WEIGHT,
                "func": "scripts.f1_rewards_v2.stand_still_feet_air",
                "why": ("v2의 구멍을 메운다 - 접지 중 발만 세니 드는 쪽으로 피했다. "
                        "두 발이 뜨면 −0.5로 추종 보상 1.0의 절반이다"),
            },
            "joint_deviation_knee": {
                "weight": V3_KNEE_DEVIATION_WEIGHT,
                "func": "isaaclab.envs.mdp:joint_deviation_l1 (.*_knee_joint)",
                "why": ("무릎을 기본값 0.42 rad로 당기는 항이 **없었다** - 재고 "
                        "`joint_deviation_*`에 엉덩이·팔·몸통은 있고 무릎이 빠져 있다. "
                        "저울은 엉덩이(−0.1)의 5배 - 지금 편차가 0.44~0.68 rad라 "
                        "−0.22~−0.34/스텝이 되어 추종 보상과 같은 자리에 선다"),
            },
            "base_height_l2": {
                "weight": V3_BASE_HEIGHT_WEIGHT,
                "target_height": V3_TARGET_HEIGHT_M,
                "func": "isaaclab.envs.mdp:base_height_l2",
                "why": ("제곱 오차라 저울이 커야 듣는다 - 지금 0.62~0.68 m이므로 오차 "
                        "0.06~0.12 m → 제곱 0.0036~0.0144 → −0.036~−0.144/스텝"),
            },
            "launch_acceleration": {
                "weight": V3_LAUNCH_WEIGHT,
                "window_s": V3_LAUNCH_WINDOW_S,
                "func": "scripts.f1_rewards_v2.launch_acceleration",
                "why": ("v2의 손실이 전부 0 → 0.22 m 구간에서 났다(구간 속도 0.700 → "
                        "0.546 m/s). 창 안에서 최대 2 m/s × 0.5 = 1.0으로 추종 보상과 "
                        "같은 크기이고, 창(0.3 s) 밖에서는 0이다"),
            },
        },
        "unchanged": ("feet_air_time", "feet_slide", "flat_orientation_l2",
                      "track_lin_vel_xy_exp", "track_ang_vel_z_exp"),
        "iterations": V3_ITERATIONS,
        "registered": "D245 (학습 전 커밋)",
    }


def v3_verdict(measurements: dict, baseline_clear_s: float) -> dict:
    """v2의 다섯 기준에 **자세 하나를 덧붙인다** (D245).

    v2의 판정 함수를 그대로 쓰고 결과를 덮지 않는다 - D242의 판정은 다시 쓰지 않는다.
    자세는 **정지 중** 무릎 각과 몸통 높이로 본다(기준은 사용자 결정).
    """
    out = v2_verdict(measurements, baseline_clear_s)
    posture = measurements.get("posture_standing") or {}
    knee, height = posture.get("knee_rad"), posture.get("root_z_m")
    out["criteria"]["⑥ 자세"] = _all_true([
        None if knee is None else float(knee) <= V3_STAND_KNEE_MAX,
        None if height is None else float(height) >= V3_STAND_HEIGHT_MIN,
    ])
    out["passed"] = _all_true(out["criteria"].values()) is True
    out["posture_thresholds"] = {"knee_rad_max": V3_STAND_KNEE_MAX,
                                 "root_z_min_m": V3_STAND_HEIGHT_MIN,
                                 "nominal": "G1 기본 선 자세 무릎 0.42 rad · 높이 0.74 m"}
    return out


# --------------------------------------------------------------------------- #
# 4차 저수준 제어기(v4) - D247. v3가 멈춘 원인 **하나**를 고친다 (D246)
# --------------------------------------------------------------------------- #
#: G1 기본 선 자세의 무릎 (`isaaclab_assets/robots/unitree.py`)
NOMINAL_KNEE_RAD = 0.42
#: v4 저울. 무릎은 그대로, 몸높이는 **게이트가 생겼으니 −10.0 → −2.0**으로 내린다
V4_KNEE_DEVIATION_WEIGHT = -0.5
V4_BASE_HEIGHT_WEIGHT = -2.0
V4_ITERATIONS = V3_ITERATIONS


def standing_knee_penalty(knee_angles, command_xy, *,
                          nominal: float = NOMINAL_KNEE_RAD,
                          threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """정지 명령일 때 무릎이 **기본값에서 벗어난 양** (D247). 명령이 있으면 0이다.

    v3는 이 벌점을 **게이트 없이** 걸었다 - 걸으면 무릎이 굽으므로 움직일수록 손해였고
    정책이 서 있기를 골랐다(실현 횡속도 0.000~0.002 m/s, D246). "정지 중에만 바로
    서라"로 바꾼다.
    """
    command = math.hypot(float(command_xy[0]), float(command_xy[1]))
    if command >= float(threshold):
        return 0.0
    return float(sum(abs(float(angle) - float(nominal)) for angle in knee_angles))


def standing_height_penalty(root_z: float, command_xy, *,
                            target: float = V3_TARGET_HEIGHT_M,
                            threshold: float = STAND_COMMAND_THRESHOLD) -> float:
    """정지 명령일 때 몸통 높이의 **제곱 오차** (D247). 명령이 있으면 0이다.

    걸음은 몸통을 상하로 흔든다 - 게이트가 없으면 그 진동이 그대로 벌점이 되어 걷기와
    정면으로 싸운다(v3에서 저울 −10.0이 그 역할을 했다).
    """
    command = math.hypot(float(command_xy[0]), float(command_xy[1]))
    if command >= float(threshold):
        return 0.0
    return float((float(root_z) - float(target)) ** 2)


def v4_reward_plan() -> dict:
    """v4에서 더하는 다섯 항 - **자세 둘에 정지 게이트를 걸었다** (D247).

    기준 ①~⑥은 **바꾸지 않는다**(`v3_verdict` 그대로) - 고친 것은 보상의 게이트와
    몸높이 저울뿐이다.
    """
    gate = f"|cmd| < {STAND_COMMAND_THRESHOLD}"
    return {
        "added": {
            "stand_still_foot_travel": {
                "weight": V2_STAND_PENALTY_WEIGHT, "gate": gate,
                "func": "scripts.f1_rewards_v2.stand_still_foot_travel",
                "why": "v2·v3와 같다 (발 끌기)",
            },
            "stand_still_feet_air": {
                "weight": V3_AIR_PENALTY_WEIGHT, "gate": gate,
                "func": "scripts.f1_rewards_v2.stand_still_feet_air",
                "why": "v3와 같다 (발 들기). 정지 모드를 0까지 내린 항이다",
            },
            "stand_still_knee_deviation": {
                "weight": V4_KNEE_DEVIATION_WEIGHT, "gate": gate,
                "func": "scripts.f1_rewards_v2.stand_still_knee_deviation",
                "why": ("v3의 `joint_deviation_knee`에 **게이트를 걸었다** - 저울은 "
                        "그대로 두고 켜지는 때만 좁힌다"),
            },
            "stand_still_base_height": {
                "weight": V4_BASE_HEIGHT_WEIGHT, "gate": gate,
                "target_height": V3_TARGET_HEIGHT_M,
                "func": "scripts.f1_rewards_v2.stand_still_base_height",
                "why": ("v3의 `base_height_l2`에 게이트를 걸고 저울을 −10.0 → −2.0으로 "
                        "내렸다 - 정지 중에는 오차가 작으므로(0.06~0.11 m) −2.0에서도 "
                        "−0.007~−0.024/스텝이 되고, 걸음의 상하 진동은 더 이상 벌하지 "
                        "않는다"),
            },
            "launch_acceleration": {
                "weight": V3_LAUNCH_WEIGHT,
                "gate": f"명령 전환 뒤 창 {V3_LAUNCH_WINDOW_S} s · 정지 명령에서는 0",
                "func": "scripts.f1_rewards_v2.launch_acceleration",
                "why": "v3와 같다 (출발 구간)",
            },
        },
        "unchanged": ("feet_air_time", "feet_slide", "flat_orientation_l2",
                      "track_lin_vel_xy_exp", "track_ang_vel_z_exp"),
        "iterations": V4_ITERATIONS,
        "criteria": "D245의 기준 ①~⑥ 그대로 (v3_verdict)",
        "registered": "D247 (학습 전 커밋)",
    }


#: v5 (D249) - 명령 재표집 주기. 재고 10초에서는 20초 에피소드에 명령이 **두 번만**
#: 바뀌어 0.2초 안의 급전환을 학습에서 거의 겪지 않는다. 1~3초면 7~20번 바뀐다.
V5_RESAMPLING_S = (1.0, 3.0)


def v5_reward_plan() -> dict:
    """v5는 **보상을 바꾸지 않는다** - 바꾸는 것은 명령 분포뿐이다 (D249).

    보상 저울을 또 움직이면 "급전환이 분포에 없었다"와 "저울이 달라졌다"를 가를 수
    없다. v4의 다섯 항을 그대로 쓰고 재표집 주기만 줄인다.
    """
    plan = v4_reward_plan()
    plan["resampling_time_range"] = V5_RESAMPLING_S
    plan["registered"] = "D249 (학습 전 커밋)"
    plan["why"] = ("v4가 좌→우 **급전환**에서 넘어졌다(0.0781~0.6289) - 학습 중 명령이 "
                   "10초마다 바뀌어 급전환을 거의 겪지 않았다. 분포에 넣는다")
    return plan


def apply_v2_training_cfg(env_cfg, *, lin_vel_y=V2_LIN_VEL_Y,
                          rel_standing_envs: float = V2_REL_STANDING_ENVS,
                          resampling_s=None) -> dict:
    """v2 학습 설정 중 **등록으로 확정된 부분**을 설정에 적용한다 (D235 · D236 ①).

    학습 환경을 실험 환경과 같게 만든다: **평지** · 지형 생성기 없음 · 지형 커리큘럼
    없음 · **높이 스캐너는 유지**(`G1FlatEnvCfg`를 쓰면 관측이 310 → 123으로 바뀐다,
    D43). 밀기는 기준·보상에서 빼고(공으로 넘어진 것이 7,488 중 2건), 횡 명령 범위를
    넓히고, 정지 명령을 받는 환경을 2 % → 25 %로 올린다.

    **건드리지 않는 것** `[확실]`: `flat_orientation_l2`·몸높이 항 등 자세 보상은 1차
    값 그대로다 - 바꾸면 1차와의 비교에 변수가 하나 더 든다. 보상 항 **추가**(정지 중
    발 이동 벌점 · 출발 가속 보상)는 저울이 등록되기 전까지 여기서 하지 않는다.

    돌려주는 것은 **적용한 값의 기록**이다(보고에 그대로 적는다).
    """
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    if getattr(env_cfg, "curriculum", None) is not None:
        env_cfg.curriculum.terrain_levels = None
    env_cfg.events.push_robot = None
    env_cfg.events.base_external_force_torque = None
    command = env_cfg.commands.base_velocity
    command.rel_standing_envs = float(rel_standing_envs)
    command.ranges.lin_vel_y = tuple(float(v) for v in lin_vel_y)
    if resampling_s is not None:
        command.resampling_time_range = tuple(float(v) for v in resampling_s)
    # 재고 설정에는 항상 있는 칸이지만, 없는 설정(시험의 가짜 묶음)도 그냥 지나간다
    window = getattr(command, "resampling_time_range", None)
    return {
        "resampling_time_range": (None if window is None
                                  else tuple(float(v) for v in window)),
        "terrain_type": "plane",
        "terrain_generator": None,
        "terrain_curriculum": None,
        "height_scanner_kept": getattr(env_cfg.scene, "height_scanner", None) is not None,
        "push_robot": None,
        "base_external_force_torque": None,
        "rel_standing_envs": float(rel_standing_envs),
        "lin_vel_y": tuple(float(v) for v in lin_vel_y),
        "lin_vel_x": tuple(command.ranges.lin_vel_x),
        "iterations": V2_ITERATIONS,
        "registered": "D235 · D236 ①",
        "note": "자세 보상은 1차 값 그대로 (바꾸면 비교에 변수가 하나 더 든다)",
    }


def clear_time_from_series(lateral_m, dt_s: float, distance_m: float):
    """거리를 처음 넘은 시각 (s). 못 넘으면 `None` - 0도, 창 길이도 아니다 (규칙 5).

    `lateral_m`은 **명령이 들어간 스텝부터의 몸체 y축 방향 변위**다(D236 ③) - 전후
    성분을 섞지 않는다. 첫 칸이 명령 스텝이므로 그 시각은 0이다.
    """
    for i, value in enumerate(lateral_m):
        if value is None:
            continue
        if float(value) >= float(distance_m):
            return i * float(dt_s)
    return None


def deployed_clear_time(rows, command: float, *,
                        distance: float = None, side: str = "left") -> dict:
    """**배포 명령**에서의 비우는 시간 묶음을 고른다 (D241).

    D235의 기준 ②는 명령을 적지 않았다. 배포되는 설정은 그 제어기의 등록된 최대 명령
    (v1 = 1.0 · v2 = 2.0, ⑦의 고수준 행동 매핑)이므로 거기서 판정하고, 같은 명령끼리의
    비교는 진단으로 따로 적는다. 출발 조건은 **정지 출발**(`sweep_`)이다 - 걷던 중 출발은
    보조다(D236 ③).

    없는 명령을 가장 가까운 값으로 바꿔치지 않는다 - `None`과 사유를 돌려준다(규칙 5).
    """
    key = f"{round(float(distance if distance is not None else V2_CLEAR_PASS_DISTANCE_M), 4)}"
    want = f"sweep_{command}_{side}"
    for row in rows:
        if row.get("stage") == want:
            found = (row.get("clear_time_s") or {}).get(key)
            if found is not None:
                return dict(found, stage=want, command=float(command))
            return {"mean": None, "ci95": None, "usable_for_verdict": False,
                    "reason": f"{want}에 거리 {key} 칸이 없다"}
    return {"mean": None, "ci95": None, "usable_for_verdict": False,
            "reason": f"명령 {command}의 정지 출발 줄({want})이 없다 - 재지 않았다"}


def env_bootstrap_mean(values, *, iters: int = 10_000, seed: int = 20271101) -> dict:
    """환경을 군집으로 재표집한 평균의 95 % 구간 (D236 ②).

    거리를 못 넘은 환경(`None`)은 **분모에 남기고**(규칙 5) 평균은 넘은 환경으로만
    낸다 - 그러면 평균이 빨라 보이므로 그런 묶음은 `usable_for_verdict=False`로
    표시해 **기준 ② 판정에 쓰지 않는다**. 숫자 자체는 그대로 적는다.
    """
    entries = list(values)
    usable = [float(v) for v in entries if v is not None]
    n_missing = len(entries) - len(usable)
    if not usable:
        return {"n_envs": len(entries), "n_missing": n_missing, "mean": None,
                "ci95": None, "usable_for_verdict": False, "cluster": "환경",
                "reason": "거리를 넘은 환경이 없다 - 0으로 메우지 않는다"}
    rng = random.Random(seed)
    draws = []
    for _ in range(int(iters)):
        pick = [usable[rng.randrange(len(usable))] for _ in usable]
        draws.append(sum(pick) / len(pick))
    draws.sort()
    mean = sum(usable) / len(usable)
    # 중앙값도 함께 적는다 (D259). **판정은 평균과 그 95 % 구간으로 한다**(D236 ②) -
    # 1차·v1~v5가 전부 평균이라 여기서 기준을 바꾸면 나란히 볼 수 없다.
    ordered = sorted(usable)
    middle = len(ordered) // 2
    median = (ordered[middle] if len(ordered) % 2
              else 0.5 * (ordered[middle - 1] + ordered[middle]))
    return {"n_envs": len(entries), "n_missing": n_missing,
            "mean": mean, "median": median, "n_cleared": len(usable),
            "ci95": [draws[int(0.025 * (len(draws) - 1))],
                     draws[int(0.975 * (len(draws) - 1))]],
            "usable_for_verdict": n_missing == 0,
            "cluster": "환경", "iters": int(iters), "bootstrap_seed": int(seed),
            "reason": (None if n_missing == 0
                       else f"{n_missing}개 환경이 거리를 넘지 못했다 - 판정에 쓰지 않는다")}


def saturation_command(points, tol: float = V2_SATURATION_TOL_VY):
    """실현 횡속도가 더 늘지 않는 **최소 명령값** (D236 ⑦). 포화가 없으면 `None`.

    `points`는 (명령, 실현) 쌍이다. 어떤 명령값보다 큰 명령들의 실현이 그 명령의
    실현을 `tol`(m/s)보다 더 넘지 못하면 그 명령값을 포화로 본다 - 포화 뒤에 명령을
    더 키우면 추종 오차만 커진다 `[추정]`. 끝까지 늘면 `None`이고 등록된 ±2.0을
    그대로 쓴다.
    """
    pairs = sorted(((float(c), float(v)) for c, v in points), key=lambda p: p[0])
    for i, (command, realised) in enumerate(pairs):
        later = [v for _, v in pairs[i + 1:]]
        if later and max(later) - realised <= float(tol):
            return command
    return None


def _all_true(flags) -> bool | None:
    """하나라도 없으면 `None`(판정 불가), 하나라도 거짓이면 거짓 (규칙 5)."""
    values = list(flags)
    if any(v is None for v in values):
        return None
    return all(bool(v) for v in values)


def v2_verdict(measurements: dict, baseline_clear_s: float) -> dict:
    """v2 체크포인트가 D235의 다섯 기준을 통과했는가.

    `baseline_clear_s`는 **같은 정의로 다시 잰 v1의 비우는 시간**이다(D236 ③) - 1차
    보고의 0.429 s를 상수로 박지 않는다. ⑤(실현 최대 횡속도)는 **기준이 아니라
    측정값**이므로 판정에 들어가지 않는다.
    """
    t05 = measurements.get("t05_terminations") or {}
    clear = measurements.get("clear_time_s") or {}
    stand = measurements.get("standing") or {}
    falls = measurements.get("dodge_falls") or {}

    ci = list(clear.get("ci95") or [None, None])
    # 거리를 못 넘은 환경이 있으면 통과 시간 평균이 빨라 보인다 - 판정 불가다 (규칙 5, D238)
    clear_pass = (None if ci[1] is None or baseline_clear_s is None
                  or clear.get("usable_for_verdict") is False
                  else float(ci[1]) < float(baseline_clear_s))
    criteria = {
        "① T05": (None if not t05 or any(v is None for v in t05.values())
                  else all(int(v) == 0 for v in t05.values())),
        "② 비우는 시간": clear_pass,
        "③ 정지 모드": _all_true([
            None if stand.get("both_feet_airborne_count") is None
            else int(stand["both_feet_airborne_count"]) == 0,
            None if stand.get("foot_travel_m") is None
            else float(stand["foot_travel_m"]) <= V2_STAND_FOOT_TRAVEL_M,
            None if stand.get("head_shake_rms") is None
            or stand.get("head_shake_rms_v1") is None
            else float(stand["head_shake_rms"]) < float(stand["head_shake_rms_v1"]),
        ]),
        "④ 회피 중 균형": _all_true([
            None if falls.get(move) is None
            else float(falls[move]) <= V2_DODGE_FALL_RATE
            for move in ("burst_start", "burst_stop", "reversal")]),
    }
    mean = clear.get("mean")
    return {
        "criteria": criteria,
        "passed": _all_true(criteria.values()) is True,
        "baseline_clear_s": (None if baseline_clear_s is None else float(baseline_clear_s)),
        "target_met": (None if mean is None else float(mean) <= V2_CLEAR_TARGET_S),
        "target_clear_s": V2_CLEAR_TARGET_S,
        "max_lateral_vy": measurements.get("max_lateral_vy"),
        "thresholds": {"foot_travel_m": V2_STAND_FOOT_TRAVEL_M,
                       "dodge_fall_rate": V2_DODGE_FALL_RATE},
        "note": "⑤ 실현 최대 횡속도는 측정값으로만 적는다 (기준 아님, D235)",
    }


def pick_v2_seed(rows) -> dict:
    """합격한 시드 가운데 비우는 시간이 가장 짧은 것. 전부 보고한다 (D235).

    `exploratory`가 참인 시드(±3.0, D236 ①)는 **선택 대상이 아니다** - 값은 적지만
    제어기로 쓰지 않는다. 합격한 시드가 없으면 v1을 그대로 쓴다.
    """
    entries = list(rows)
    candidates = [r for r in entries
                  if r.get("passed") is True and not r.get("exploratory")]
    chosen = min(candidates, key=lambda r: float(r["clear_time_s"]["mean"]),
                 default=None)
    return {
        "chosen_seed": None if chosen is None else chosen["seed"],
        "reported_seeds": [r["seed"] for r in entries],
        "fallback_to_v1": chosen is None,
        "note": "합격한 시드가 없으면 기준을 낮추지 않고 v1을 쓴다 (D235)",
    }


#: [확실] `g1.usd`의 피격 충돌체 (몸체 좌표, D35의 USD 측정).
#: 고정 관절로 묶여 있어 네 링크가 모두 루트와 같은 원점을 보고하므로, 충돌체 위치는
#: **그 공통 좌표계 안의 오프셋**으로 다룬다.
HIT_COLLIDERS = (
    {"name": "torso_link", "centre_z": 0.147, "size": (0.170, 0.256, 0.347)},
    {"name": "head_link", "centre_z": 0.409, "size": (0.135, 0.189, 0.202)},
)


def inside_hit_collider(dz: float, dy: float) -> bool:
    """몸체 좌표의 오프셋이 몸통·머리 충돌체 **안**인가 (조준 분포 점검용)."""
    for box in HIT_COLLIDERS:
        half_y, half_z = box["size"][1] / 2, box["size"][2] / 2
        if (abs(float(dz) - box["centre_z"]) <= half_z) and (abs(float(dy)) <= half_y):
            return True
    return False


def rotate(quat_xyzw, vec) -> tuple[float, float, float]:
    """쿼터니언 회전. 순서는 **(x, y, z, w)** - 시뮬레이터와 같게 맞춘다.

    [확실] 이 Isaac Lab 판에서 `root_quat_w`는 `(x, y, z, w)`이고
    (`assets/rigid_object/base_rigid_object_data.py:442` "Root link orientation (x, y, z, w)")
    `quat_apply`도 같은 순서를 받는다(`utils/math.py:627`). 앞서 이 함수를 `(w, x, y, z)`로
    쓴 것은 **틀렸다** - 실행 중 대조에서 0.358 m 차이로 잡혔다.
    """
    x, y, z, w = (float(v) for v in quat_xyzw)
    vx, vy, vz = (float(v) for v in vec)
    # v' = v + 2w(q x v) + 2 q x (q x v)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


def aim_point(root_pos, root_quat, dz: float, dy: float, root_vel, flight_s: float):
    """조준점 = 루트 + **회전된** 국소 오프셋 + 속도 × 비행시간 (결함 4·6·7 대비).

    네 피격 링크가 같은 원점을 보고하므로 바디 위치로 겨눌 수 없고, 정책이 몸통을 앞으로
    숙이므로 세계 z축으로 더할 수도 없다.
    """
    offset = rotate(root_quat, (0.0, float(dy), float(dz)))
    return tuple(float(root_pos[i]) + offset[i] + float(root_vel[i]) * float(flight_s)
                 for i in range(3))


def box_gap(local_point, box) -> float:
    """몸체 좌표의 점에서 충돌체 박스 **표면**까지의 거리. 박스 안이면 0.

    [확실] 네 피격 링크가 같은 원점을 보고하므로(D35), 접근거리를 바디 원점까지 재면
    조준점 높이(0.05~0.31 m)만큼의 가짜 간격이 적힌다. 기준은 박스여야 한다.
    """
    import math

    half = [s / 2 for s in box["size"]]
    centre = (0.0, 0.0, float(box["centre_z"]))
    out = [max(abs(float(local_point[i]) - centre[i]) - half[i], 0.0) for i in range(3)]
    return math.sqrt(sum(v * v for v in out))


def hit_collider_gap(local_point) -> float:
    """몸통·머리 충돌체 중 **가장 가까운** 것까지의 거리 (안이면 0)."""
    return min(box_gap(local_point, box) for box in HIT_COLLIDERS)


def segment_collider_gap(p0_local, p1_local, iters: int = 80) -> float:
    """선분(한 스텝 사이의 공 궤적)과 피격 충돌체 사이의 최단 거리.

    거리 함수는 선분 매개변수 s에 대해 볼록하므로 삼분 탐색으로 최소를 찾는다.
    공은 한 스텝(0.02 s)에 0.3 m까지 지나가므로 점 거리로는 통과를 놓친다.
    """
    def at(s: float) -> float:
        point = [float(p0_local[i]) + s * (float(p1_local[i]) - float(p0_local[i]))
                 for i in range(3)]
        return hit_collider_gap(point)

    lo, hi = 0.0, 1.0
    for _ in range(int(iters)):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if at(a) <= at(b):
            hi = b
        else:
            lo = a
    return min(at(lo), at(hi), at(0.0), at(1.0))


def to_body_frame(root_pos, root_quat, world_point) -> tuple[float, float, float]:
    """세계 좌표의 점을 루트(몸체) 좌표로 되돌린다. `aim_point`의 역변환이다."""
    x, y, z, w = (float(v) for v in root_quat)
    delta = [float(world_point[i]) - float(root_pos[i]) for i in range(3)]
    return rotate((-x, -y, -z, w), delta)


def hit_body_ids(sensor_names, bodies) -> list[int]:
    """접촉 센서의 바디 이름에서 지표에 쓸 인덱스. **빈 튜플은 전신(전부)**을 뜻한다."""
    names = list(sensor_names)
    if not tuple(bodies):
        return list(range(len(names)))
    return [i for i, name in enumerate(names) if name in set(bodies)]


#: F-1 실행의 물리 스텝 (D71). 0.005 s에서는 빠른 공의 접촉이 성립하지 않았다.
PHYSICS_DT_S = 0.00125


def contact_sampling_ok(sample_dt: float, physics_dt: float) -> bool:
    """접촉을 충분히 자주 읽는가.

    [확실] 공의 충격은 **한 물리 스텝만** 지속될 수 있다(튕겨 나간다). Newton은 한 정책
    스텝 안에서 `decimation x 솔버 서브스텝`을 모두 돌린 **뒤에** 센서를 갱신하므로
    (`newton_manager.step` 문서), 정책 스텝마다 읽으면 서브스텝 안의 접촉을 놓친다.
    """
    return float(sample_dt) <= float(physics_dt) + 1e-12


def physics_steps_per_decision(policy_dt: float, physics_dt: float) -> int:
    """정책 한 번의 판단이 몇 물리 스텝을 덮는가 (= 원래 decimation)."""
    ratio = float(policy_dt) / float(physics_dt)
    steps = int(round(ratio))
    if abs(ratio - steps) > 1e-9 or steps < 1:
        raise ValueError(f"정책 스텝이 물리 스텝의 정수배가 아니다: {policy_dt} / {physics_dt}")
    return steps


def hit_from_ball_forces(force_norms, body_ids, threshold: float = 1.0) -> list[bool]:
    """**공과의** 접촉력만 보고 환경별 피격을 판정한다.

    [확실] `net_forces_w`는 바디에 걸린 **모든** 접촉의 합이라, 서 있기만 해도 발에
    100~400 N(땅)이 잡힌다. 전신 정의(D65)에는 공을 상대로 거른 행렬을 써야 한다.
    """
    ids = list(body_ids)
    out = []
    for row in force_norms:
        out.append(any(float(row[i]) > float(threshold) for i in ids))
    return out


def aim_point_now(root_pos, root_quat, dz: float, dy: float):
    """조준점 = 루트 + **회전된** 국소 오프셋. 선행(속도) 보정 없음 (D69).

    [확실] 선 자세의 순간 속도는 진동하므로 속도 x 비행시간은 조준을 **더** 흔든다:
    0.4 s 동안 루트는 평균 0.018 m 움직이는데, 선행 보정을 더하면 조준 오차가
    0.018 → 0.021 m로 커졌다(`reports/f1_geometry.json`).
    """
    offset = rotate(root_quat, (0.0, float(dy), float(dz)))
    return tuple(float(root_pos[i]) + offset[i] for i in range(3))


#: 공이 땅에 닿았다고 보는 여유 (접촉 오프셋·침투를 감안)
GROUND_MARGIN_M = 0.02


def ball_on_ground(z: float, radius: float = BALL_RADIUS_M,
                   margin: float = GROUND_MARGIN_M) -> bool:
    """공 중심 높이가 바닥에 닿은 높이인가."""
    return float(z) <= float(radius) + float(margin)


def flight_window(ball_heights, radius: float = BALL_RADIUS_M) -> list[bool]:
    """스텝마다 "아직 비행 중인가". **첫 착지 이후는 전부 False** (D73).

    공이 떨어져 굴러와 발에 닿는 것은 투구에 맞은 것이 아니다. 피격은 이 창 안에서만 센다.
    """
    out, landed = [], False
    for z in ball_heights:
        if ball_on_ground(z, radius):
            landed = True
        out.append(not landed)
    return out


#: 기울기로 넘어짐을 보는 기준 (D58의 진단에서 쓴 값과 같다)
FALL_TILT_DEG = 45.0


def pass_zone(local_point) -> str:
    """피한 에피소드에서 공이 몸통·머리 충돌체를 **어느 쪽으로** 지나갔나.

    몸체 좌표에서 두 박스의 합집합 밖으로 **가장 크게 벗어난 축**의 이름을 돌려준다.
    위로 지나갔다면 "포물선 밑으로 들어가 피한 것"이라는 뜻이므로 조준 방식을 봐야 한다.
    """
    x, y, z = (float(v) for v in local_point)
    top = max(b["centre_z"] + b["size"][2] / 2 for b in HIT_COLLIDERS)
    bottom = min(b["centre_z"] - b["size"][2] / 2 for b in HIT_COLLIDERS)
    half_y = max(b["size"][1] / 2 for b in HIT_COLLIDERS)
    half_x = max(b["size"][0] / 2 for b in HIT_COLLIDERS)
    excess = {
        "위": z - top,
        "아래": bottom - z,
        "옆": abs(y) - half_y,
        "앞": x - half_x,
        "뒤": -half_x - x,
    }
    name, value = max(excess.items(), key=lambda kv: kv[1])
    return name if value > 0 else "충돌체 안"


def fell_by_contact(net_force_n: float, ball_force_n: float = 0.0,
                    exclude_ball: bool = False, threshold: float = FALL_FORCE_N) -> bool:
    """몸통 접촉으로 넘어짐을 판정한다.

    환경 기본 규칙(`exclude_ball=False`)은 **접촉 상대를 가리지 않으므로 공에 맞은 것도
    넘어짐으로 센다**. `exclude_ball=True`는 공 이외의 접촉(지면 등)만 센다 (D78).
    """
    net, ball = float(net_force_n), float(ball_force_n)
    if net <= float(threshold):
        return False
    if exclude_ball:
        return (net - ball) > float(threshold)
    return True


def fell_by_tilt(tilt_deg: float, limit: float = FALL_TILT_DEG) -> bool:
    """기울기 기준 넘어짐 (접촉과 무관)."""
    return float(tilt_deg) > float(limit)


#: [확실] 지면의 Newton 셰이프 라벨 (모델 `shape_label`에서 확인). **바디가 아니라
#: 셰이프**이므로 접촉 필터는 `filter_shape_prim_expr`로 걸어야 한다.
GROUND_SHAPE = "/World/ground/terrain/GroundPlane/CollisionPlane"

#: 전진 방향으로 비켜야 하는 거리 = 몸통 반두께 + 공 반지름
CLEAR_FORWARD_M = 0.170 / 2 + BALL_RADIUS_M

#: 재학습 합격 기준 (D79, 실행 전 커밋). 근거는 decisions.md의 D79 줄에 있다.
RETRAIN_CLEAR_S = 0.6               # 이 시간 안에 CLEAR_DISTANCE_M 만큼 비켜나야 한다
RETRAIN_CLEAR_FRACTION = 0.90       # 그 비율의 환경에서
RETRAIN_STEADY_VY = 0.6             # 정상상태 실현 횡속도 (명령 1.0 m/s)
RETRAIN_ASYMMETRY = 0.25            # 좌우 차이 상한 (큰 쪽 기준)
RETRAIN_FORWARD_0P8_M = 0.45        # 전진 성능 보전 (현재 0.522 m)
RETRAIN_FALL_RATE = 0.05            # 횡걸음 중 넘어짐 상한 `[추정]`


def retrain_verdict(measurements: dict) -> dict:
    """재학습 체크포인트가 D79의 네 기준을 통과했는가.

    `measurements`는 측정 스크립트가 채운다:
      t05_terminations {dt: 종료 수} · cleared_fraction {left, right} ·
      steady_vy {left, right} · forward_0p8_m · fall_rate_lateral
    """
    t05 = all(int(v) == 0 for v in measurements["t05_terminations"].values())
    cleared = measurements["cleared_fraction"]
    steady = {k: abs(float(v)) for k, v in measurements["steady_vy"].items()}
    biggest = max(steady.values()) or 1.0
    tracking = (
        min(float(cleared["left"]), float(cleared["right"])) >= RETRAIN_CLEAR_FRACTION
        and min(steady.values()) >= RETRAIN_STEADY_VY
        and (max(steady.values()) - min(steady.values())) / biggest <= RETRAIN_ASYMMETRY
    )
    forward = float(measurements["forward_0p8_m"]) >= RETRAIN_FORWARD_0P8_M
    falls = float(measurements["fall_rate_lateral"]) <= RETRAIN_FALL_RATE
    criteria = {"T05": t05, "횡속도 추종": tracking, "전진 성능 보전": forward,
                "횡걸음 중 넘어짐": falls}
    return {"criteria": criteria, "passed": all(criteria.values()),
            "thresholds": {"clear_m": CLEAR_DISTANCE_M, "clear_s": RETRAIN_CLEAR_S,
                           "fraction": RETRAIN_CLEAR_FRACTION,
                           "steady_vy": RETRAIN_STEADY_VY,
                           "asymmetry": RETRAIN_ASYMMETRY,
                           "forward_0p8_m": RETRAIN_FORWARD_0P8_M,
                           "fall_rate": RETRAIN_FALL_RATE}}


#: 전신 경계 상자를 만들 때 바디 원점에 더하는 여유 `[추정]`.
#: 바디 원점은 점이고 실제 충돌체는 그보다 바깥으로 나오므로 그만큼을 더한다.
BODY_BOX_INFLATE_M = 0.08


def generic_box_gap(point, centre, half) -> float:
    """임의의 축 정렬 박스 표면까지의 거리 (안이면 0)."""
    import math

    out = [max(abs(float(point[i]) - float(centre[i])) - float(half[i]), 0.0) for i in range(3)]
    return math.sqrt(sum(v * v for v in out))


def segment_generic_box_gap(p0, p1, centre, half, iters: int = 80) -> float:
    """선분과 임의의 축 정렬 박스 사이의 최단 거리 (삼분 탐색, 거리는 볼록)."""
    def at(s: float) -> float:
        point = [float(p0[i]) + s * (float(p1[i]) - float(p0[i])) for i in range(3)]
        return generic_box_gap(point, centre, half)

    lo, hi = 0.0, 1.0
    for _ in range(int(iters)):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if at(a) <= at(b):
            hi = b
        else:
            lo = a
    return min(at(lo), at(hi), at(0.0), at(1.0))


def body_box(local_points, inflate: float = BODY_BOX_INFLATE_M):
    """바디 원점들을 감싸는 축 정렬 상자 (몸체 좌표). 여유를 각 축에 더한다."""
    points = [tuple(float(v) for v in p) for p in local_points]
    if not points:
        raise ValueError("바디 위치가 비어 있다 - 전신 상자를 만들 수 없다")
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    centre = tuple((lo[i] + hi[i]) / 2 for i in range(3))
    half = tuple((hi[i] - lo[i]) / 2 + float(inflate) for i in range(3))
    return centre, half


def geometric_hit(p0, p1, local_points, inflate: float = BODY_BOX_INFLATE_M,
                  radius: float = BALL_RADIUS_M) -> bool:
    """공 궤적 선분이 전신 상자에 **공 반지름 안쪽까지** 접근했나 (접촉 센서 없이)."""
    centre, half = body_box(local_points, inflate)
    return segment_generic_box_gap(p0, p1, centre, half) <= float(radius)


def hit_agreement(contact, geometric) -> dict:
    """접촉 판정과 기하 판정의 일치 표 (P1)."""
    both = sum(1 for c, g in zip(contact, geometric) if c and g)
    c_only = sum(1 for c, g in zip(contact, geometric) if c and not g)
    g_only = sum(1 for c, g in zip(contact, geometric) if g and not c)
    neither = sum(1 for c, g in zip(contact, geometric) if not c and not g)
    n = both + c_only + g_only + neither
    return {"both": both, "contact_only": c_only, "geometric_only": g_only,
            "neither": neither, "n": n,
            "agreement": round((both + neither) / n, 4) if n else None}


#: 네 상부 링크의 **정확한 박스** (몸체 좌표, USD 측정). 네 링크가 루트와 같은 원점을
#: 보고하므로(D35) 하나의 좌표계에서 다룬다. 몸통·머리는 HIT_COLLIDERS와 같은 값이다.
BODY_COLLIDERS = (
    {"name": "pelvis", "centre_z": -0.0724, "size": (0.1163, 0.1364, 0.1593)},
    {"name": "torso_link", "centre_z": 0.147, "size": (0.170, 0.256, 0.347)},
    {"name": "logo_link", "centre_z": 0.2331, "size": (0.1691, 0.1469, 0.0961)},
    {"name": "head_link", "centre_z": 0.409, "size": (0.135, 0.189, 0.202)},
)

_LINK_SPHERES: dict | None = None


def link_spheres() -> dict:
    """링크별 구 근사 표 (`configs/g1_link_spheres.json`, `scripts/f3_link_geometry.py` 산출)."""
    global _LINK_SPHERES
    if _LINK_SPHERES is None:
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "configs" / "g1_link_spheres.json"
        _LINK_SPHERES = json.loads(path.read_text(encoding="utf-8"))["spheres"]
    return _LINK_SPHERES


def point_segment_distance(point, a, b) -> float:
    """점과 선분 사이의 거리 (순수 구현)."""
    import math

    ab = [float(b[i]) - float(a[i]) for i in range(3)]
    ap = [float(point[i]) - float(a[i]) for i in range(3)]
    denom = sum(v * v for v in ab)
    s = 0.0 if denom <= 1e-12 else max(0.0, min(1.0, sum(ap[i] * ab[i] for i in range(3)) / denom))
    closest = [float(a[i]) + s * ab[i] for i in range(3)]
    return math.dist(closest, [float(v) for v in point])


def geometric_hit_v2(p0, p1, root_pos, root_quat, body_poses,
                     radius: float = BALL_RADIUS_M) -> bool:
    """기하 피격 판정 (정밀판, P1 선택지 ②).

    상부 네 링크는 **정확한 박스**로, 나머지 링크는 **링크별 구**로 본다. 구 중심은
    링크 원점 + 회전된 오프셋이다. 전신 AABB보다 좁아 과다 계수가 줄어든다.
    """
    local0 = to_body_frame(root_pos, root_quat, p0)
    local1 = to_body_frame(root_pos, root_quat, p1)
    for box in BODY_COLLIDERS:
        centre = (0.0, 0.0, box["centre_z"])
        half = tuple(v / 2 for v in box["size"])
        if segment_generic_box_gap(local0, local1, centre, half) <= float(radius):
            return True
    table = link_spheres()
    for name, (pos, quat) in body_poses.items():
        sphere = table.get(name)
        if sphere is None:
            continue
        offset = rotate(quat, sphere["offset_m"])
        centre = [float(pos[i]) + offset[i] for i in range(3)]
        if point_segment_distance(centre, p0, p1) <= sphere["radius_m"] + float(radius):
            return True
    return False


def geometric_hit_v3(p0, p1, root_pos, root_quat, body_poses,
                     radius: float = BALL_RADIUS_M) -> bool:
    """기하 피격 판정 (박스판, P1 선택지 ② 2차).

    상부 네 링크는 정확한 박스로, 나머지 링크는 **링크 좌표계의 방향 박스**로 본다.
    구는 납작하거나 긴 충돌체(발판 0.203 x 0.066 x 0.019 m 등)를 크게 부풀려 과다 계수하고
    양 끝을 놓쳤다. 비용을 줄이기 위해 **구로 먼저 걸러낸 뒤** 박스를 본다(구는 상한이다).
    """
    local0 = to_body_frame(root_pos, root_quat, p0)
    local1 = to_body_frame(root_pos, root_quat, p1)
    for box in BODY_COLLIDERS:
        centre = (0.0, 0.0, box["centre_z"])
        half = tuple(v / 2 for v in box["size"])
        if segment_generic_box_gap(local0, local1, centre, half) <= float(radius):
            return True
    table = link_spheres()
    for name, (pos, quat) in body_poses.items():
        entry = table.get(name)
        if entry is None:
            continue
        # 1단계: 구로 걸러낸다 (구는 박스를 포함한다)
        offset_w = rotate(quat, entry["offset_m"])
        centre_w = [float(pos[i]) + offset_w[i] for i in range(3)]
        if point_segment_distance(centre_w, p0, p1) > entry["radius_m"] + float(radius):
            continue
        # 2단계: 링크 좌표계의 방향 박스로 정확히 본다
        link0 = to_body_frame(pos, quat, p0)
        link1 = to_body_frame(pos, quat, p1)
        half = tuple(v / 2 for v in entry["collider_size_m"])
        if segment_generic_box_gap(link0, link1, entry["offset_m"], half) <= float(radius):
            return True
    return False


def compose_quat(a, b) -> tuple[float, float, float, float]:
    """쿼터니언 합성 a ⊗ b, 순서는 (x, y, z, w). 회전은 a 다음 b가 **a의 좌표계**에서 적용된다."""
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def pitch_correction_quat(deg: float) -> tuple[float, float, float, float]:
    """전방축(+X)을 **위로** `deg`만큼 드는 회전 (x, y, z, w) (D52·D87의 고정 보정).

    +Y 둘레 회전은 +X를 아래로 내리므로 각도의 **부호를 뒤집어** 쓴다.
    """
    import math

    half = math.radians(-float(deg)) / 2
    return (0.0, math.sin(half), 0.0, math.cos(half))


def launch_offset_world(bearing_deg: float, yaw_rad: float,
                        distance_m: float = LAUNCH_DISTANCE_M) -> tuple[float, float]:
    """발사 위치 오프셋을 **로봇 머리 방향 기준**으로 돌린 세계 좌표 (D103).

    리셋이 요를 ±π로 무작위화하므로, 세계 좌표로 바로 배치하면 상대 방위가 무작위가 된다.
    """
    import math

    lx, ly = launch_xy(bearing_deg, distance_m)
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return (lx * c - ly * s, lx * s + ly * c)


def launch_velocity_world(bearing_deg: float, speed_m_s: float,
                          yaw_rad: float) -> tuple[float, float]:
    """발사 속도도 같은 회전을 받는다 (공이 로봇을 향해 날아오게)."""
    import math

    vx, vy = launch_velocity(bearing_deg, speed_m_s)
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return (vx * c - vy * s, vx * s + vy * c)


def yaw_from_quat(quat_xyzw) -> float:
    """쿼터니언에서 요(라디안). 전방축(+X)을 돌려 수평 성분의 방위를 읽는다."""
    import math

    fwd = rotate(quat_xyzw, (1.0, 0.0, 0.0))
    return math.atan2(fwd[1], fwd[0])


# --------------------------------------------------------------------------- #
# 정지 판정과 안정화 구간 L (D254 등록 · D255 수치 승인)
# --------------------------------------------------------------------------- #
#: 판정 창 (s). 이 길이 동안 네 조건이 **동시에** 만족되면 정지다.
STANDING_WINDOW_S = 0.5
#: (ii) 창 안 발 접촉점 최대 변위 (m)
STANDING_FOOT_TRAVEL_M = 0.015
#: (iii) 창 안 몸통 수평 속도 **평균** (m/s) - 조준 오프셋 0.15 m의 1/10을 창으로 나눈 값
STANDING_BASE_SPEED_M_S = 0.03
#: (iv) 창 안 머리 각속도 **RMS** (rad/s) - 최초 검출 각크기 1.7°의 1/10 / 프레임 0.02 s
STANDING_HEAD_RATE_RAD_S = 0.148
#: L의 상한. 넘으면 **등록대로 멈추고 보고한다** (D254 · D256의 우발 계획)
SETTLE_LIMIT_S = 2.0


def standing_window_verdict(window, *, dt_s: float | None = None,
                            window_s: float = STANDING_WINDOW_S) -> dict:
    """창 하나의 정지 판정. 어느 조건이 깼는지까지 돌려준다.

    `window`는 스텝별 표본(dict)의 목록이다. `dt_s`를 주면 창이 **꽉 찼는지**까지
    검사한다 - 모자란 창으로 판정하면 조용한 구간을 짧게 세어 L이 작아 보인다.
    """
    rows = list(window)
    if not rows:
        raise ValueError("빈 창은 판정하지 않는다")
    if dt_s is not None:
        want = standing_window_steps(dt_s, window_s)
        if len(rows) != want:
            raise ValueError(f"창이 덜 찼다: 표본 {len(rows)}개, 필요 {want}개")
    airborne = max(int(row["feet_airborne"]) for row in rows)
    travel = standing_foot_travel(rows)
    speed = sum(float(row["base_speed_m_s"]) for row in rows) / len(rows)
    rms = (sum(float(row["head_ang_vel_rad_s"]) ** 2 for row in rows) / len(rows)) ** 0.5
    conditions = {
        "feet_airborne_zero": airborne == 0,
        "foot_travel": travel <= STANDING_FOOT_TRAVEL_M,
        "base_speed": speed <= STANDING_BASE_SPEED_M_S,
        "head_rate": rms <= STANDING_HEAD_RATE_RAD_S,
    }
    return {"standing": all(conditions.values()), "conditions": conditions,
            "feet_airborne_max": airborne, "foot_travel_max_m": travel,
            "base_speed_mean_m_s": speed, "head_rate_rms": rms,
            "n_steps": len(rows)}


def standing_foot_travel(window) -> float:
    """창 **안에서의** 발 접촉점 최대 변위 (m) - D254 (ii).

    표본이 발 위치(`foot_xy`, 발마다 [x, y])를 담고 있으면 **창의 첫 표본을 기준으로**
    재고(그래야 "창 안"의 변위다), 미리 계산된 `foot_travel_m`만 있으면 그것의 최댓값을
    쓴다(합성 시험·과거 기록용).
    """
    rows = list(window)
    first = rows[0]
    if "foot_xy" in first:
        base = [list(map(float, foot)) for foot in first["foot_xy"]]
        worst = 0.0
        for row in rows:
            for (bx, by), foot in zip(base, row["foot_xy"]):
                dx, dy = float(foot[0]) - bx, float(foot[1]) - by
                worst = max(worst, (dx * dx + dy * dy) ** 0.5)
        return worst
    return max(float(row["foot_travel_m"]) for row in rows)


def standing_window_steps(dt_s: float, window_s: float = STANDING_WINDOW_S) -> int:
    """창 하나에 들어가는 스텝 수."""
    steps = int(round(float(window_s) / float(dt_s)))
    if steps < 1:
        raise ValueError(f"창({window_s} s)이 스텝({dt_s} s)보다 짧다")
    return steps


def first_standing_time(samples, dt_s: float,
                        window_s: float = STANDING_WINDOW_S) -> float | None:
    """리셋 직후부터 네 조건이 **연속으로 만족되기 시작하는 시각** (s).

    돌려주는 값은 **창이 다 찬 시각**이다(창의 끝). 끝까지 그런 창이 없으면 `None`이고,
    0으로 메우지 않는다(규칙 5).
    """
    rows = list(samples)
    steps = standing_window_steps(dt_s, window_s)
    if len(rows) < steps:
        raise ValueError(f"표본이 창보다 짧다 ({len(rows)} < {steps})")
    for end in range(steps, len(rows) + 1):
        if standing_window_verdict(rows[end - steps:end])["standing"]:
            return end * float(dt_s)
    return None


def standing_window_verdict_series(samples, dt_s: float,
                                   window_s: float = STANDING_WINDOW_S) -> dict:
    """창별 판정을 모아 **조건별 만족 비율**까지 낸다 (D256 우발 계획 (a)·(c))."""
    rows = list(samples)
    steps = standing_window_steps(dt_s, window_s)
    windows = [standing_window_verdict(rows[end - steps:end])
               for end in range(steps, len(rows) + 1)]
    if not windows:
        raise ValueError("판정할 창이 없다")
    keys = ("feet_airborne_zero", "foot_travel", "base_speed", "head_rate")
    return {
        "n_windows": len(windows),
        "share_all_four": sum(w["standing"] for w in windows) / len(windows),
        "share_per_condition": {key: sum(w["conditions"][key] for w in windows)
                                / len(windows) for key in keys},
        "first_standing_s": next((end * float(dt_s)
                                  for end, w in enumerate(windows, start=steps)
                                  if w["standing"]), None),
    }


def percentile(values, fraction: float) -> float:
    """오름차순 백분위 (선형 보간 없이 **보수적으로 위쪽** 표본을 고른다)."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("빈 목록의 백분위는 없다")
    import math as _math
    index = min(len(ordered) - 1,
                max(0, _math.ceil(float(fraction) * len(ordered)) - 1))
    return ordered[index]


def settle_length_s(per_controller_p95) -> float:
    """L = **제어기별 95 분위수 중 큰 쪽을 0.1초 단위로 올림** (D254 등록 규칙).

    정지가 되지 않는 제어기(`None`)는 숨기지 않고 **막는다** - 그 사실 자체가 보고
    대상이다(규칙 5).
    """
    import math as _math
    values = list(per_controller_p95)
    if not values:
        raise ValueError("제어기별 95 분위수가 비었다")
    if any(value is None for value in values):
        raise ValueError("정지가 되지 않은 제어기가 있다 - L로 덮지 않고 보고한다")
    return _math.ceil(max(float(v) for v in values) / 0.1 - 1e-9) * 0.1


def settle_over_limit(length_s: float, limit_s: float = SETTLE_LIMIT_S) -> bool:
    """L이 등록 상한을 넘었는가 (넘으면 호출 쪽이 **멈추고 보고한다**)."""
    return float(length_s) > float(limit_s)
