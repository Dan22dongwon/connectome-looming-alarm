r"""D438 - GF 폐루프 제어 계층 L3(위험 방향) · L4(회피 명령) - 순수 함수, CPU만.

다섯 층(`docs/f4_baseline_policy.md` §GF 통합, `docs/multi_robot_design.md` §2):

    L1 GF 회로 → L2 경보(`alarm_latched`, `alarm_score`) → **L3 방향** → **L4 명령** → L5 R0clip

- L5(운동 정책)는 **바꾸지 않는다** `[확실]`: 관측 310 · 행동 37 · R0clip SHA f7d9a189… · pose1 · 킥 OFF.
  GF 신호는 정책 관측에 들어가지 않는다 — L4가 내는 `(vx, vy, yaw)` 속도 명령 **하나**만 L5에 닿는다.
- 방향 규칙은 기존 실험과 같다 `[확실]` (`f3_logic.fixed_command("on_alarm")`, `f3_imitate.rule_targets`):
  공이 오는 쪽(방위 부호)의 **반대쪽**으로 피하고, 방위 0이면 왼쪽(+1).
- 명령 모양은 D430의 검증된 시간표와 같다: 경보 → (0, ±2.0, 0)을 1.5 s → (0, 0, 0)으로 해제.

여기의 숫자(지연·해제 시간)는 **설정값**이고 성능 결과가 아니다. 성능은 GPU 폐루프(별도 승인)에서만 잰다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

POLICY_DT_S = 0.02                  # [확실] L5 정책 주기 (D430)
VY_MAX_M_S = 2.0                    # [확실] D430에서 검증된 회피 명령 크기 (R0clip)
DRIVE_S = 1.5                       # [확실] D430 DODGE 길이
CLEAR_0P22_S = {"left": 0.365, "right": 0.37125}   # [확실] D430 P 중앙값 (명령 계단 → 0.22 m)
COAST_AFTER_RELEASE_M = {"left": 0.46, "right": 0.55}  # [확실] D430 P 해제 뒤 관성 이동 중앙값
ALARM_LATENCY_GRID_S = (0.0, 0.22, 0.44)   # D438 표 재현용. D439: 0.22·0.44는 선행값이라 지연으로 쓰면 중복


# ----------------------------------------------------------------- L3 ---------- #
def camera_to_base_azimuth_deg(cam_azimuth_deg: float, torso_yaw_rad: float) -> float:
    """머리 카메라 방위 → **몸통 기준(base, 속도 명령 좌표)** 방위.

    카메라는 `head_link`에 붙고(D96, 매 스텝 머리 자세로 다시 놓는다) 머리는 `torso_link`에 고정,
    `torso_link`는 골반(base)에 대해 `torso_joint`(허리 요)로 돈다. 그래서 수평 방위는
    `base 방위 = 카메라 방위 + torso_joint 각` (요축 회전만 더한다; 피치 보정은 방위를 바꾸지 않는다).
    작은 몸통 기울기(± 수 도)가 방위에 주는 영향은 무시한다 `[추정]`.
    """
    return float(cam_azimuth_deg) + math.degrees(float(torso_yaw_rad))


def side_from_sin(bearing_sin: float, deadband: float = 0.0) -> float:
    """방위 sin → 쪽 (+1 왼쪽 · −1 오른쪽 · 0 판단 없음)."""
    if bearing_sin > deadband:
        return 1.0
    if bearing_sin < -deadband:
        return -1.0
    return 0.0


def dodge_side(ball_side: float) -> float:
    """[확실] 기존 규칙과 같다: 공이 오는 쪽의 반대 · 정면(0)이면 왼쪽(+1)."""
    if ball_side > 0:
        return -1.0
    if ball_side < 0:
        return 1.0
    return 1.0


# ----------------------------------------------------------------- L4 ---------- #
@dataclass(frozen=True)
class DodgeIntent:
    """L4가 로봇에 독립적으로 내는 회피 의도 (`docs/multi_robot_design.md` §5)."""
    t_s: float
    direction_left: float          # +1 왼쪽 · −1 오른쪽 (몸 좌표)
    urgency: float                 # 0~1 (지금은 경보 점수를 자른 값, 명령 크기에는 쓰지 않는다)


@dataclass
class CommanderConfig:
    vy_max_m_s: float = VY_MAX_M_S
    drive_s: float = DRIVE_S
    extra_latency_s: float = 0.0   # 평가용 인위 지연 (경보 → 첫 명령)
    rearm_low_s: float = 0.5       # 해제 뒤 경보가 이만큼 꺼져 있어야 다시 받는다
    dt_s: float = POLICY_DT_S

    def problems(self) -> list[str]:
        out = []
        if not 0 < self.vy_max_m_s <= VY_MAX_M_S + 1e-9:
            out.append(f"vy_max {self.vy_max_m_s}가 검증 범위(0, {VY_MAX_M_S}] 밖이다 (D430)")
        if abs(self.drive_s - DRIVE_S) > 1e-9:
            out.append(f"drive_s {self.drive_s} ≠ D430의 {DRIVE_S} - 검증되지 않은 시간표")
        if self.extra_latency_s < 0:
            out.append("extra_latency_s < 0")
        return out


@dataclass
class DodgeCommander:
    """L4 상태 기계: IDLE → (경보) → PENDING(지연) → DODGE(1.5 s) → RELEASED → (경보 꺼짐 rearm) → IDLE.

    - **한 번 정한 쪽은 DODGE 동안 바꾸지 않는다**(쪽 뒤집힘은 세기만 한다). 급전환은 D405 `reversal`
      단계로 따로 쟀고 R0clip의 기준 동작이 아니다.
    - DODGE·RELEASED 중에 경보가 **새로 켜지면** 중복으로 세고 명령을 새로 내지 않는다.
    - 출력은 언제나 (0, vy, 0)이고 |vy| ≤ vy_max다.
    """
    cfg: CommanderConfig = field(default_factory=CommanderConfig)
    state: str = "IDLE"
    t_alarm: float | None = None
    t_cmd: float | None = None
    t_release: float | None = None
    side: float = 0.0
    low_since: float | None = None
    prev_alarm: bool = False
    events: list = field(default_factory=list)
    counters: dict = field(default_factory=lambda: {"dodges": 0, "duplicate_alarm_onsets": 0,
                                                    "side_flips_ignored": 0,
                                                    "rearms": 0})

    def __post_init__(self):
        bad = self.cfg.problems()
        if bad:
            raise ValueError("; ".join(bad))

    def step(self, t_s: float, alarm_latched: bool, ball_side: float,
             alarm_score: float | None = None) -> tuple[float, float, float]:
        t = float(t_s)
        onset = bool(alarm_latched) and not self.prev_alarm
        self.prev_alarm = bool(alarm_latched)
        if self.state == "IDLE":
            if alarm_latched:
                self.state, self.t_alarm = "PENDING", t
                self.side = dodge_side(ball_side)
                self.events.append(("alarm", t, self.side))
        elif self.state in ("DODGE", "RELEASED", "PENDING"):
            if onset:
                # L2 경보는 래치라 켜져 있는 동안은 같은 경보다 - **새로 켜진 것**만 중복으로 센다
                self.counters["duplicate_alarm_onsets"] += 1
            if self.state != "RELEASED" and ball_side != 0 and dodge_side(ball_side) != self.side:
                self.counters["side_flips_ignored"] += 1
        if self.state == "PENDING" and t - self.t_alarm >= self.cfg.extra_latency_s - 1e-9:
            self.state, self.t_cmd = "DODGE", t
            self.counters["dodges"] += 1
            self.events.append(("command", t, self.side))
        if self.state == "DODGE" and t - self.t_cmd >= self.cfg.drive_s - 1e-9:
            self.state, self.t_release, self.low_since = "RELEASED", t, None
            self.events.append(("release", t, self.side))
        if self.state == "RELEASED":
            if alarm_latched:
                self.low_since = None
            else:
                self.low_since = t if self.low_since is None else self.low_since
                if t - self.low_since >= self.cfg.rearm_low_s - 1e-9:
                    self.state = "IDLE"
                    self.counters["rearms"] += 1
                    self.events.append(("rearm", t, 0.0))
        if self.state == "DODGE":
            return (0.0, float(self.side) * self.cfg.vy_max_m_s, 0.0)
        return (0.0, 0.0, 0.0)

    def intent(self) -> DodgeIntent | None:
        if self.state != "DODGE":
            return None
        return DodgeIntent(t_s=float(self.t_cmd), direction_left=float(self.side), urgency=1.0)


def replay(steps: Sequence[Mapping], cfg: CommanderConfig | None = None,
           dt_s: float = POLICY_DT_S) -> dict:
    """기록된 단계열(`latched`, `direction`=ball sin 쪽, 선택 `score`)을 L4에 그대로 흘린다."""
    cmd = DodgeCommander(cfg or CommanderConfig())
    out = []
    for i, s in enumerate(steps):
        t = (int(s.get("step", i + 1))) * dt_s
        ball_side = side_from_sin(float(s.get("direction") or 0.0))
        out.append(cmd.step(t, bool(s.get("latched")), ball_side, s.get("score")))
    return {"commands": out, "events": cmd.events, "counters": dict(cmd.counters)}


# ------------------------------------------------- 오프라인 평가 (설계 검증용) -------- #
def margin_s(remaining_s: float, extra_latency_s: float, clear_s: float,
             l4_delay_s: float = POLICY_DT_S) -> float:
    """경보 순간 남은 시간 − (추가 지연 + L4 한 스텝 + 0.22 m 도달 시간). 0 이상이면 '시간상 가능'.

    D439 정정 `[확실]`: 기록의 `remaining_s`는 이미 명령이 작동하기 시작하는 순간부터 잰 값이라
    `l4_delay_s`를 빼면 중복이고(D439는 `l4_delay_s=0.0`으로 부른다), `ALARM_LATENCY_GRID_S`의 0.22·0.44는
    논문의 **경보 선행** 중앙값이지 추가 지연이 아니다. D438 기록을 재현하도록 기본값은 그대로 둔다.
    """
    return float(remaining_s) - float(extra_latency_s) - float(l4_delay_s) - float(clear_s)


def offline_eval(rows: Iterable[Mapping], *, detectors: Sequence[str] | None = None,
                 latencies: Sequence[float] = ALARM_LATENCY_GRID_S) -> dict:
    """기록된 폐루프 에피소드(`f3_closed_loop_records*.json`)로 **설계**를 점검한다.

    `[확실]` 이 기록은 **이전 제어기(v1/v5)·이전 카메라 보정(+8.2°/−3.4°)·사람 규칙 정책**에서 나왔다.
    그래서 결과는 "L4 논리와 평가 지표가 돌아가는가"와 "경보 선행 시간이 R0clip 회피 시간에 비해
    어느 정도인가"의 **설계 점검**이며 R0clip + pose1 폐루프 성능이 아니다.
    """
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(str(r["detector"]), []).append(r)
    out = {}
    for det, rs in sorted(by.items()):
        if detectors and det not in detectors:
            continue
        ball = [r for r in rs if r.get("has_ball")]
        noball = [r for r in rs if not r.get("has_ball")]
        alarmed = [r for r in ball if r.get("alarmed")]
        rem = [float(r["remaining_s"]) for r in alarmed if r.get("remaining_s") is not None]
        row = {"episodes_ball": len(ball), "episodes_no_ball": len(noball),
               "alarm_rate": (len(alarmed) / len(ball)) if ball else None,
               "false_alarm_rate": (sum(1 for r in noball if r.get("alarmed")) / len(noball)
                                    if noball else None),
               "direction_correct_rate": (sum(1 for r in alarmed if r.get("direction_correct"))
                                          / len(alarmed) if alarmed else None),
               "side_flip_episode_rate": (sum(1 for r in alarmed if int(r.get("side_flips") or 0) > 0)
                                          / len(alarmed) if alarmed else None),
               "remaining_s_missing": len(alarmed) - len(rem),
               "remaining_s_quantiles": _q(rem),
               "time_feasible": {}}
        for lat in latencies:
            for side, clear in CLEAR_0P22_S.items():
                ok = sum(1 for v in rem if margin_s(v, lat, clear) >= 0.0)
                # 분모는 **공이 있는 모든 에피소드** - 경보 없음·남은 시간 없음은 실패로 센다 (규칙 5)
                row["time_feasible"][f"lat{lat:.2f}_{side}"] = {
                    "feasible": ok, "of_ball_episodes": len(ball),
                    "share": (ok / len(ball)) if ball else None}
        out[det] = row
    return out


def _q(values: Sequence[float]) -> dict | None:
    v = sorted(values)
    if not v:
        return None

    def q(p):
        k = (len(v) - 1) * p
        lo, hi = math.floor(k), math.ceil(k)
        return v[lo] + (v[hi] - v[lo]) * (k - lo)
    return {"n": len(v), "p05": q(0.05), "p25": q(0.25), "median": q(0.5), "p75": q(0.75),
            "p95": q(0.95)}


def braking_note() -> dict:
    """해제 뒤 제동 거리 (D430 P 실측) - 장애물·벽과의 여유 설계에 쓴다."""
    return {"coast_after_release_m": dict(COAST_AFTER_RELEASE_M),
            "lateral_at_release_m": {"left": 2.30, "right": 2.31},
            "source": "D430 P 중앙값 `[확실]` (시간표 명령, GF 지연 없음)",
            "requirement": "회피 방향으로 해제 위치 + 0.6 m(관성 + 여유)까지 비어 있어야 한다 `[추정]`"}
