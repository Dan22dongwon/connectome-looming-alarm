"""F-3 환경의 순수 로직 (시뮬레이터 없이 검사할 수 있는 부분).

확정값은 D99(보상·공 없는 비율)·D86(주 속도)·D102(물리 스텝)·D103(방향 기준)에서 온다.
상위 판단층은 **경보 + 방향**만 받고 공의 상태는 받지 않는다(D60).
"""

from __future__ import annotations

import math
from typing import Any

#: 물리 스텝 (D102: 학습도 접촉 판정을 쓰므로 F-1과 같은 값)
PHYSICS_DT_S = 0.00125
#: 제어 주기 (하위 제어기의 학습 주기)
POLICY_DT_S = 0.02

#: 학습 주 조건 (D86)
TRAIN_SPEED_M_S = 10.0
#: 방향은 카메라 시야 안 연속 분포 (D53의 계산된 한계, D90 1-2)
VIEW_LIMIT_DEG = 30.8
#: 평가용 고정 방향 (로봇 기준, D103)
EVAL_BEARINGS_DEG = (-25.0, 0.0, 25.0)

#: 환경 간격: 이웃 로봇이 머리 카메라 시야를 지배하지 않을 만큼 벌린다.
#: 기본 2.5 m에서는 이웃 G1이 각크기 19~20°로 잡혀 인코더가 그것을 물체로 봤다.
#: 높이 1.3 m 로봇이 1° 아래로 보이려면 74 m 이상 필요하다.
ENV_SPACING_M = 100.0

SETTLE_S = 1.0
LAUNCH_WINDOW_S = 1.0        # 발사 시각을 이 구간에서 균일하게 뽑는다
OBSERVE_S = 0.6

#: 보상 (D99)
AVOID_REWARD = 1.0
FALL_PENALTY = 1.0
MOVE_PENALTY = 0.002
NULL_EPISODE_RATIO = 0.5

#: 기본 관측 = 경보(1) + 방향(2) + 선속도(3) + 각속도(3) + 투영중력(3) + 직전 행동(3)
BASE_OBS_DIM = 15
#: 감지기 신호 한 묶음의 차원 (경보 + 방향 2)
SIGNAL_DIM = 3
#: 감지기 신호를 얼마나 쌓아 줄지 `[추정]` (D135). 실제 감지기의 경보는 몇 프레임만
#: 켜지므로 현재 프레임만 주면 상위층이 "방금 경보가 있었다"를 알 수 없다. 0.2 s =
#: 10 정책 스텝이고, **모든 입력에 똑같이** 적용한다(①⑤도 같은 관측을 받는다).
SIGNAL_HISTORY_S = 0.2
#: 관측 = 기본 + 과거 신호 (현재 묶음은 기본에 이미 들어 있다)
OBS_DIM = BASE_OBS_DIM + SIGNAL_DIM * (int(round(SIGNAL_HISTORY_S / POLICY_DT_S)) - 1)
ACTION_DIM = 3
#: 상위층 행동 공간 (D144). `discrete3`은 사람 규칙과 **같은 행동 공간**이다:
#: {정지, 좌 최대, 우 최대}. 연속 행동에서는 잡음이 작아지면 "큰 횡명령을 13스텝 연속"이
#: 사실상 나오지 않아 회피가 발견되지 않는다(16절 계산).
ACTION_MODES = ("continuous", "discrete3")
#: 스칼라 출력을 세 행동으로 가르는 문턱 `[추정]` (±1/3: 세 구간이 비슷한 폭)
DISCRETE3_THRESHOLD = 1.0 / 3.0


def action_dim_for(mode: str = "continuous") -> int:
    """행동 공간의 차원. `discrete3`은 스칼라 하나다."""
    if mode not in ACTION_MODES:
        raise KeyError(f"모르는 행동 공간: {mode!r}")
    return 1 if mode == "discrete3" else 3


def discrete3_command(raw: float,
                      command: float | None = None) -> tuple[float, float, float]:
    """스칼라 출력 → {정지, 좌 최대, 우 최대} 명령.

    `+` 쪽이 로봇 기준 **왼쪽**(+y)이다. 세 행동 모두 전진·요는 0이다 - 사람 규칙과
    같은 공간으로 두어 "언제·어느 쪽"만 묻는다. "최대"의 크기는 `command`이고 기본은
    1차가 쓴 값이다.
    """
    value = float(raw)
    size = float(DEFAULT_DODGE_COMMAND_M_S if command is None else command)
    if value > DISCRETE3_THRESHOLD:
        return (0.0, size, 0.0)
    if value < -DISCRETE3_THRESHOLD:
        return (0.0, -size, 0.0)
    return (0.0, 0.0, 0.0)


# --------------------------------------------------------------------------- #
# 밀집 보상 (D149): **potential-based shaping** - 최적 정책이 바뀌지 않는 형태
# --------------------------------------------------------------------------- #
#: Φ의 배율과 상한 `[추정]`. Φ = 배율 × min(몸통 ↔ 공 조준점 수평 거리, 상한)이고
#: 비행 중에만 켠다. 상한 0.5 m는 필요 간격 0.248 m(D84)의 두 배로, 그 이상 도망가는
#: 것에는 값을 주지 않는다.
POTENTIAL_SCALE = 1.0
POTENTIAL_CAP_M = 0.5
#: shaping에 쓰는 할인율 - PPO 설정과 같은 값이어야 정책 불변이 보장된다
SHAPING_GAMMA = 0.99


def potential(distance_m: float, active: bool = True,
              scale: float = POTENTIAL_SCALE, cap_m: float = POTENTIAL_CAP_M) -> float:
    """Φ(s). 비행 중이 아니면 0이다 (상태만의 함수여야 한다)."""
    if not active:
        return 0.0
    return float(scale) * min(float(distance_m), float(cap_m))


def shaping_reward(previous_phi: float, next_phi: float,
                   gamma: float = SHAPING_GAMMA) -> float:
    """γΦ(s′) − Φ(s). 한 에피소드 합은 γ^T Φ_T − Φ_0이므로 최적 정책이 바뀌지 않는다
    (Ng et al. 1999). 공 위치는 **보상 계산에만** 쓰고 관측에는 넣지 않는다 (규칙 3)."""
    return float(gamma) * float(next_phi) - float(previous_phi)


#: 좌/우 선택에만 섞는 ε-탐색 (D147). 정지 선택은 건드리지 않는다.
EPSILON_SIDE_START = 0.3
#: 전체 학습의 이 비율까지 선형 감쇠한 뒤 0 `[추정]`
EPSILON_SIDE_DECAY_FRACTION = 0.6


def epsilon_side(iteration: int, total_iterations: int,
                 start: float = EPSILON_SIDE_START,
                 decay_fraction: float = EPSILON_SIDE_DECAY_FRACTION) -> float:
    """iteration에서의 ε (선형 감쇠, 그 뒤 0). 평가는 ε = 0으로 한다."""
    total = max(1, int(total_iterations))
    end_at = max(1.0, float(decay_fraction) * total)
    if iteration >= end_at:
        return 0.0
    return float(start) * (1.0 - float(iteration) / end_at)


#: 하위 제어기의 학습 명령 범위 (D84 재학습 뒤)
VX_RANGE = (0.0, 1.0)
VY_RANGE = (-1.0, 1.0)
YAW_RANGE = (-1.0, 1.0)

#: 회피 명령(최고 횡속도 명령)의 **기본값** - 1차가 쓴 값이다. 실제 값은 제어기별로
#: `configs/F3_connectome.yaml`의 `extensions.control_detail.dodge_command_m_s`에서
#: 오고, 미확정(TBD) 제어기는 조용히 이 값으로 떨어지지 않고 **막힌다**(규칙 2).
DEFAULT_DODGE_COMMAND_M_S = 1.0
_CONFIG_PATH = "configs/F3_connectome.yaml"


def _control_detail(config: Any = None) -> dict[str, Any]:
    """`extensions.control_detail` 블록. config를 주면 파일을 읽지 않는다."""
    if config is None:
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from src import manifest as mf

        config = mf.load_config(root / _CONFIG_PATH)
    return dict(((config.get("extensions") or {}).get("control_detail") or {}))


def configured_controller(config: Any = None) -> str:
    """설정이 가리키는 하위 제어기의 이름 (1차는 v1)."""
    name = _control_detail(config).get("low_level_controller")
    if not name:
        raise KeyError(f"{_CONFIG_PATH}: control_detail.low_level_controller가 없다")
    return str(name)


def dodge_command_m_s(controller: str, config: Any = None) -> float:
    """그 제어기의 회피 명령 (m/s). 미확정이면 막는다 - 기본값으로 떨어지지 않는다."""
    from src import manifest as mf

    commands = _control_detail(config).get("dodge_command_m_s") or {}
    if controller not in commands:
        raise KeyError(f"{_CONFIG_PATH}: dodge_command_m_s에 {controller!r}가 없다 "
                       f"(있는 것: {sorted(commands)})")
    value = commands[controller]
    if isinstance(value, str):
        raise mf.TBDValueError(
            [f"{_CONFIG_PATH}:extensions.control_detail.dodge_command_m_s.{controller}"],
            context=f"= {value!r} - 값을 정하기 전에는 그 제어기로 돌리지 않는다")
    return float(value)


def vy_range_for(command: float | None = None) -> tuple[float, float]:
    """회피 명령 크기에서 좌우 대칭 범위를 만든다."""
    size = abs(float(DEFAULT_DODGE_COMMAND_M_S if command is None else command))
    return (-size, size)


#: 관측 → 명령 반영까지의 지연 (관측 1스텝 + 하위 제어기 응답 시작) `[추정]`
RESPONSE_LAG_S = 0.04
#: 새 제어기가 횡방향 여유 0.248 m를 비우는 데 걸린 시간 (D84 실측)
LATERAL_CLEAR_S = 0.43
#: 발사 거리 (D104: 4 m에서는 감지기가 반응할 시간이 없어 6 m로 늘렸다)
LAUNCH_DISTANCE_M = 6.0


def flight_time(speed_m_s: float = TRAIN_SPEED_M_S,
                distance_m: float = LAUNCH_DISTANCE_M) -> float:
    return float(distance_m) / float(speed_m_s)


def reactive_budget_s(speed_m_s: float = TRAIN_SPEED_M_S,
                      distance_m: float = LAUNCH_DISTANCE_M) -> float:
    """경보가 **발사 순간**에 올 때 실제로 쓸 수 있는 시간.

    감지기는 공이 날아오기 시작한 뒤에야 볼 수 있으므로(발사 전 공은 치워져 있다)
    반응에 쓸 수 있는 시간은 비행 시간에서 응답 지연을 뺀 값이다.
    """
    return flight_time(speed_m_s, distance_m) - RESPONSE_LAG_S


def reactive_feasible(speed_m_s: float = TRAIN_SPEED_M_S,
                      distance_m: float = LAUNCH_DISTANCE_M) -> bool:
    """그 시간에 횡방향으로 비켜설 수 있나."""
    return reactive_budget_s(speed_m_s, distance_m) >= LATERAL_CLEAR_S


def flight_steps(speed_m_s: float = TRAIN_SPEED_M_S,
                 distance_m: float = LAUNCH_DISTANCE_M) -> int:
    return int(round(flight_time(speed_m_s, distance_m) / POLICY_DT_S))


def episode_timing(config: Any = None) -> dict[str, Any]:
    """안정화 구간과 발사 창 (s). 설정에 있으면 **2차 값**, 없으면 1차 상수다.

    1차 상수(1.0 · 1.0)는 **그대로 둔다** - 1차 결과를 다시 재지 않기 위해서다(D263 충3).
    """
    detail = _control_detail(config) if config is not None else _control_detail()
    settle = detail.get("settle_length_s")
    window = detail.get("launch_window_s")
    if settle is None or window is None:
        return {"settle_s": SETTLE_S, "launch_window_s": LAUNCH_WINDOW_S,
                "source": "1차 상수"}
    return {"settle_s": float(settle), "launch_window_s": float(window),
            "source": "설정"}


def episode_steps(speed_m_s: float = TRAIN_SPEED_M_S,
                  distance_m: float = LAUNCH_DISTANCE_M,
                  settle_s: float | None = None,
                  window_s: float | None = None) -> int:
    """에피소드 길이: 가장 늦은 발사 + 비행 + 관찰까지 담는다."""
    settle = SETTLE_S if settle_s is None else float(settle_s)
    window = LAUNCH_WINDOW_S if window_s is None else float(window_s)
    return (int(round((settle + window) / POLICY_DT_S))
            + flight_steps(speed_m_s, distance_m)
            + int(round(OBSERVE_S / POLICY_DT_S)))


#: 조준점의 좌우 오프셋 크기 (지시 3). 몸 중심에서 이만큼 벗어난 쪽으로 공이 온다 `[추정]`
AIM_LATERAL_RANGE_M = (0.10, 0.20)


def sample_aim_lateral(rng) -> float:
    """조준점 좌우 오프셋 (부호 포함). 방향 정보가 쓸모 있는지 보기 위한 것이다."""
    magnitude = float(rng.uniform(*AIM_LATERAL_RANGE_M))
    return magnitude if rng.random() < 0.5 else -magnitude


# --------------------------------------------------------------------------- #
# 투수 선행 조준 (D131) - D69에서 뺐던 설계를 **평균 속도로** 다시 넣는다
# --------------------------------------------------------------------------- #
#: 선행 예측에 쓰는 속도 평균 창 `[추정]`. D69가 실패한 이유는 **순간 속도**의 진동이
#: 예측에 잡음을 더한 것이었다. 명령으로 실제 이동하는 F-3 로봇에서는 최근 구간의
#: 평균이 다음 0.6 s 변위를 더 잘 말해 준다는 가정이고, 이 값 자체는 추정이다.
LEAD_WINDOW_S = 0.3
#: 투수 정확도 (조준점 좌우 가우시안 표준편차, m). **D133 확정값**(사용자 승인
#: 2026-10-21): 0.05 m. 근거는 `docs/f3_dn_graph.md` 12절 - 이 값에서 상시 이동 꼼수는
#: 닫힌 채로(0.000) 반응 상한이 0.929로 남고, 맞을 쪽 부호가 뒤집히는 던지기가 4.6 %
#: 이하다(σ=0.10이면 31.7 %로 방향 과제가 망가진다).
AIM_NOISE_SIGMA_M = 0.05
#: 지그재그 고정 정책의 한 주기 `[추정]`
ZIGZAG_PERIOD_S = 0.4


def lead_window_steps(policy_dt_s: float = POLICY_DT_S) -> int:
    """평균 창을 정책 스텝 수로."""
    return int(round(LEAD_WINDOW_S / float(policy_dt_s)))


def mean_velocity(history) -> tuple[float, float]:
    """채워진 항목만 평균한다. 창이 덜 찬 초반에 0을 섞으면 선행이 줄어든다."""
    filled = [h for h in history if h is not None]
    if not filled:
        return (0.0, 0.0)
    n = float(len(filled))
    return (sum(float(h[0]) for h in filled) / n,
            sum(float(h[1]) for h in filled) / n)


def lead_aim_offset(mean_vx: float, mean_vy: float,
                    flight_s: float) -> tuple[float, float]:
    """비행 시간 뒤 로봇이 있을 곳까지의 변위 (세계 좌표 xy)."""
    return (float(mean_vx) * float(flight_s), float(mean_vy) * float(flight_s))


def aim_noise(rng, sigma_m: float = AIM_NOISE_SIGMA_M) -> float:
    """투수 정확도: 조준점 좌우 오차 한 값. sigma가 0이면 정확히 0이다."""
    sigma = float(sigma_m)
    if sigma <= 0.0:
        return 0.0
    return float(rng.normal(0.0, sigma))


#: 고정 정책 네 가지 (D131). 학습 없이 과제 난이도를 보는 데 쓴다.
FIXED_POLICIES = ("still", "lateral", "zigzag", "on_alarm")


def fixed_policy_command(policy: str, step: int, alarm: float,
                         dir_y: float) -> tuple[float, float, float]:
    """고정 정책의 (vx, vy, yaw). `dir_y`는 방향 신호의 sin 성분(방위 부호)이다."""
    if policy == "still":
        return (0.0, 0.0, 0.0)
    if policy == "lateral":
        return (0.0, 1.0, 0.0)
    if policy == "zigzag":
        half = max(1, int(round(ZIGZAG_PERIOD_S / POLICY_DT_S / 2)))
        sign = 1.0 if (int(step) // half) % 2 == 0 else -1.0
        return (0.0, sign, 0.0)
    if policy == "on_alarm":
        if float(alarm) <= 0.0:
            return (0.0, 0.0, 0.0)
        # 일치 결합(D111)에서 맞을 쪽 = 방위 쪽이므로 반대쪽으로 간다.
        # 정면(방위 0)은 어느 쪽이든 되므로 한쪽을 정해 둔다.
        side = 1.0 if float(dir_y) > 0 else (-1.0 if float(dir_y) < 0 else 0.0)
        return (0.0, -side if side != 0.0 else 1.0, 0.0)
    raise KeyError(f"모르는 고정 정책: {policy!r}")


#: 방위(공이 오는 쪽)와 맞을 쪽(조준 오프셋 부호)의 관계 (D110).
#: "independent" = 둘을 독립으로 뽑는다(지금까지의 구현). "coincide" = 맞을 쪽을 방위와
#: 같게 둔다(초파리 탈출과 같은 구조: 자극이 오는 쪽이 곧 피해야 할 쪽).
COUPLING_MODES = ("independent", "coincide")
#: 주 과제는 **일치**(D111). 독립은 "방향 정보가 입력에 없는 한계 조건"으로 함께 보고한다.
MAIN_COUPLING = "coincide"
LIMIT_COUPLING = "independent"
#: 정면 근처 띠 (D112): 이 안에서는 맞을 쪽을 화면으로 알 수 없다.
#: 학습 분포에는 **포함**하고, 주 결과는 |방위| >= 이 값으로 집계하며 정면은 따로 보고한다.
FRONTAL_BEARING_DEG = 5.0


def couple_offset_to_bearing(offset_m: float, bearing_deg: float,
                             coupling: str = "coincide") -> float:
    """일치 모드에서 조준 오프셋의 **부호를 방위에 맞춘다**. 크기는 그대로 둔다."""
    if coupling not in COUPLING_MODES:
        raise KeyError(f"모르는 결합 모드: {coupling!r}")
    if coupling == "independent" or abs(float(bearing_deg)) < FRONTAL_BEARING_DEG:
        # D112: 정면 근처는 맞을 쪽을 화면으로 알 수 없으므로 뽑힌 부호를 그대로 둔다
        return float(offset_m)
    sign = 1.0 if float(bearing_deg) > 0 else -1.0
    return sign * abs(float(offset_m))


def side_of(offset_m: float) -> float:
    """공이 오는 쪽 (+1 = 로봇 기준 왼쪽/+y)."""
    return 1.0 if float(offset_m) >= 0 else -1.0


def side_command(policy: str, side: float, rng=None) -> tuple[float, float, float]:
    """방향 정보를 쓰는 네 가지 고정 정책 (지시 3)."""
    if policy == "away":
        return (0.0, -float(side), 0.0)
    if policy == "same":
        return (0.0, float(side), 0.0)
    if policy == "forward":
        return (1.0, 0.0, 0.0)
    if policy == "random":
        pick = 1.0 if (rng is None or rng.random() < 0.5) else -1.0
        return (0.0, pick, 0.0)
    if policy == "still":
        return (0.0, 0.0, 0.0)
    raise KeyError(f"모르는 정책: {policy!r}")


def sample_bearing(rng) -> float:
    """학습용 방향: 시야 한계 안 **연속 분포** (D90 1-2)."""
    return float(rng.uniform(-VIEW_LIMIT_DEG, VIEW_LIMIT_DEG))


def episode_plan(rng, n_envs: int, null_ratio: float = NULL_EPISODE_RATIO,
                 speed_m_s: float = TRAIN_SPEED_M_S,
                 distance_m: float = LAUNCH_DISTANCE_M,
                 settle_s: float | None = None,
                 window_s: float | None = None) -> dict[str, list]:
    """환경별 에피소드 계획: 공 유무 · 발사 스텝 · 방향 (1차 방식, 난수 흐름 순서대로)."""
    settle = int(round((SETTLE_S if settle_s is None else float(settle_s)) / POLICY_DT_S))
    window = int(round((LAUNCH_WINDOW_S if window_s is None else float(window_s))
                       / POLICY_DT_S))
    has_ball, launch_step, bearing = [], [], []
    for _ in range(int(n_envs)):
        ball = bool(rng.random() >= float(null_ratio))
        has_ball.append(ball)
        launch_step.append(settle + int(rng.integers(0, window + 1)) if ball else -1)
        bearing.append(sample_bearing(rng) if ball else 0.0)
    return {"has_ball": has_ball, "launch_step": launch_step, "bearing_deg": bearing,
            "episode_steps": episode_steps(speed_m_s, distance_m, settle_s, window_s)}


def episode_rng(seed: int, env_index: int, episode_index: int):
    """`(시드, 환경 번호, 에피소드 번호)`만으로 정해지는 난수 (D263 충4).

    1차는 시드 하나의 흐름을 **리셋 순서대로** 썼다 - D142의 조기 종료 때문에 감지기마다
    리셋 시점이 달라지면 같은 (환경, 에피소드)가 다른 공을 받는다. 계수 기반으로 바꾸면
    **같은 공은 어디서 돌려도 같다**.
    """
    import numpy as np

    return np.random.default_rng([int(seed), int(env_index), int(episode_index)])


def episode_plan_for(seed: int, env_index: int, episode_index: int, *,
                     null_ratio: float = NULL_EPISODE_RATIO,
                     speed_m_s: float = TRAIN_SPEED_M_S,
                     distance_m: float = LAUNCH_DISTANCE_M,
                     settle_s: float | None = None,
                     window_s: float | None = None,
                     rng=None) -> dict[str, Any]:
    """에피소드 **하나**의 계획. 호출 순서와 무관하다 (짝 비교의 전제, D263).

    `rng`를 주면 그것을 쓴다 - 한 에피소드의 조준·방위까지 **같은 흐름**에서 뽑으려면
    호출 쪽이 흐름을 만들어 넘긴다.
    """
    rng = episode_rng(seed, env_index, episode_index) if rng is None else rng
    settle = int(round((SETTLE_S if settle_s is None else float(settle_s)) / POLICY_DT_S))
    window = int(round((LAUNCH_WINDOW_S if window_s is None else float(window_s))
                       / POLICY_DT_S))
    ball = bool(rng.random() >= float(null_ratio))
    return {"has_ball": ball,
            "launch_step": (settle + int(rng.integers(0, window + 1)) if ball else -1),
            "bearing_deg": (sample_bearing(rng) if ball else 0.0),
            "episode_steps": episode_steps(speed_m_s, distance_m, settle_s, window_s)}


#: 보상 배선 점검용 모드 (D137 S1). `move_only`는 회피·낙상 항을 끄고 **이동 벌점만**
#: 남긴다 - 정책이 정지에 수렴하지 않으면 배선·회계·행동 변환 중 하나가 깨진 것이다.
REWARD_MODES = ("default", "move_only")
#: 결과가 정해진 뒤 몇 스텝 더 두고 끝낼지 `[추정]` (D142). 공이 착지·통과하면 피격
#: 여부가 확정되므로 그 자리에서 보상을 주고 에피소드를 끊는다. 공 없는 에피소드는
#: **같은 명목 시각**(발사 예정 + 비행 + 여유)에 끊어 길이 분포를 맞춘다.
POST_OUTCOME_MARGIN_STEPS = 2


def episode_done(*, launched, hit, grounded, has_ball, step, launch_step, flight_steps,
                 max_steps, margin: int = POST_OUTCOME_MARGIN_STEPS):
    """에피소드 종료 조건 (D142). 불 배열(torch/numpy)에 그대로 쓴다.

    - 공 있는 에피소드: 발사된 뒤 **맞았거나 공이 착지/통과**하면 결과가 정해졌다
    - 공 없는 에피소드: 같은 명목 시각(발사 예정 + 비행 + 여유)에 끊는다
    - 둘 다 아니면 최대 길이에서 끊는다 (받침)
    """
    settled = launched & (hit | grounded)
    nominal = launch_step + int(flight_steps) + int(margin)
    null_done = (~has_ball) & (step >= nominal)
    return settled | null_done | (step >= int(max_steps))


#: 보상 **지급 시점** (D140). `terminal`은 지금까지의 방식(에피소드 끝에 한꺼번에),
#: `per_step`은 **스텝마다 생기는 비용을 그 스텝에 지급**한다. 총액은 같다.
REWARD_TIMINGS = ("terminal", "per_step")


def move_cost(command_l1: float) -> float:
    """한 스텝의 이동 비용 (부호 포함). `per_step` 지급에 쓴다."""
    return -MOVE_PENALTY * float(command_l1)


def outcome_reward(has_ball: bool, hit: bool, fell: bool, mode: str = "default") -> float:
    """이동 비용을 뺀 **결과 항**(회피·낙상)만. `per_step`에서 종단에 더한다."""
    if mode not in REWARD_MODES:
        raise KeyError(f"모르는 보상 모드: {mode!r}")
    if mode == "move_only":
        return 0.0
    total = 0.0
    if bool(has_ball) and not bool(hit):
        total += AVOID_REWARD
    if bool(fell):
        total -= FALL_PENALTY
    return total


def reward(has_ball: bool, hit: bool, fell: bool, command_l1_sum: float,
           mode: str = "default") -> float:
    """에피소드 보상 (D99). `command_l1_sum`은 스텝마다 더한 ‖(vx, vy, yaw)‖₁이다."""
    if mode not in REWARD_MODES:
        raise KeyError(f"모르는 보상 모드: {mode!r}")
    total = -MOVE_PENALTY * float(command_l1_sum)
    if mode == "move_only":
        return total
    if bool(has_ball) and not bool(hit):
        total += AVOID_REWARD
    if bool(fell):
        total -= FALL_PENALTY
    return total


def scale_action(raw, command: float | None = None) -> tuple[float, float, float]:
    """상위층 출력(−1~1)을 하위 제어기의 **학습 범위 안으로** 자른다.

    횡 성분의 상한은 그 제어기의 회피 명령(`command`)이고, 전진·요는 D84 범위 그대로다.
    """
    def clip(value, lo, hi):
        return float(min(max(float(value), lo), hi))

    return (clip(raw[0], *VX_RANGE), clip(raw[1], *vy_range_for(command)),
            clip(raw[2], *YAW_RANGE))


def signal_history_steps(policy_dt_s: float = POLICY_DT_S) -> int:
    """신호 이력 길이 (정책 스텝 수, 현재 묶음 포함)."""
    return int(round(SIGNAL_HISTORY_S / float(policy_dt_s)))


def observation(alarm: float, direction, lin_vel, ang_vel, gravity,
                last_action, signal_history=None) -> tuple[float, ...]:
    """관측 벡터 (순서를 고정한다). 공의 상태는 들어가지 않는다 (D60).

    `signal_history`는 **과거** 신호 묶음을 오래된 것부터 늘어놓은 것이다
    (현재 묶음은 앞의 alarm·direction이다). 주지 않으면 0으로 채운다 (D135).
    """
    out = [float(alarm), float(direction[0]), float(direction[1])]
    for triple in (lin_vel, ang_vel, gravity, last_action):
        out.extend(float(v) for v in triple)
    n_past = signal_history_steps() - 1
    past = list(signal_history or [])
    for i in range(n_past):
        vec = past[i] if i < len(past) else (0.0,) * SIGNAL_DIM
        out.extend(float(v) for v in vec)
    return tuple(out)


def direction_unit(bearing_deg: float) -> tuple[float, float]:
    """방향 신호를 단위 벡터로 (각도 자체를 주면 ±180°에서 불연속이 생긴다)."""
    rad = math.radians(float(bearing_deg))
    return (math.cos(rad), math.sin(rad))


def split_by_bearing(rows, limit_deg: float = FRONTAL_BEARING_DEG) -> dict[str, list]:
    """집계를 **주 결과(|방위| >= limit)**와 **정면 부분집합**으로 나눈다 (D112)."""
    main, frontal = [], []
    for row in rows:
        (main if abs(float(row["bearing_deg"])) >= float(limit_deg) else frontal).append(row)
    return {"main": main, "frontal": frontal}


def settings_dump() -> dict[str, Any]:
    """실행 기록에 남길 설정 요약."""
    try:                                     # 설정을 못 읽어도 요약은 나와야 한다
        detail = _control_detail()
        dodge = {"configured_controller": detail.get("low_level_controller"),
                 "per_controller": detail.get("dodge_command_m_s")}
    except Exception as exc:                 # noqa: BLE001 - 기록에 사유를 적는다
        dodge = {"error": f"{type(exc).__name__}: {exc}"}
    return {"dodge_command_m_s": dodge,
            "physics_dt_s": PHYSICS_DT_S, "policy_dt_s": POLICY_DT_S,
            "train_speed_m_s": TRAIN_SPEED_M_S, "view_limit_deg": VIEW_LIMIT_DEG,
            "eval_bearings_deg": list(EVAL_BEARINGS_DEG),
            "settle_s": SETTLE_S, "launch_window_s": LAUNCH_WINDOW_S,
            "observe_s": OBSERVE_S, "episode_steps": episode_steps(),
            "null_episode_ratio": NULL_EPISODE_RATIO,
            "coupling": MAIN_COUPLING, "limit_coupling": LIMIT_COUPLING,
            "lead_window_s": LEAD_WINDOW_S, "aim_noise_sigma_m": AIM_NOISE_SIGMA_M,
            "zigzag_period_s": ZIGZAG_PERIOD_S,
            "frontal_bearing_deg": FRONTAL_BEARING_DEG,
            "reward": {"avoid": AVOID_REWARD, "fall": -FALL_PENALTY,
                       "move_per_step": -MOVE_PENALTY},
            "obs_dim": OBS_DIM, "base_obs_dim": BASE_OBS_DIM,
            "signal_history_s": SIGNAL_HISTORY_S,
            "signal_history_steps": signal_history_steps(),
            "action_dim": ACTION_DIM,
            "decisions": ["D86", "D90", "D99", "D102", "D103", "D120", "D131"]}
