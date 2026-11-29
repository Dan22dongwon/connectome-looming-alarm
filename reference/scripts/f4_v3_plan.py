"""D441 V3 - GF → L3·L4 → R0clip 폐루프의 **순수 부분** (numpy만, CPU 시험 `tests/test_f4_v3.py`).

- 사전등록 공 계획(균형 배정 · 두 카메라 각도에 짝)과 블록 순서
- L4 명령 묶음(`CommanderBank`): 환경마다 `f4_gf_control.DodgeCommander` 하나 (D438 그대로)
- 접촉 센서 관문 규칙
- 같은 시간축 기록에서 사건 시각 뽑기 (보임 · GF 영역 · 경보 · 명령 · 움직임 시작 · 접촉 · 해제 · 정지)

시간 규약 `[확실]`: 정책 스텝 k(1부터)의 끝 = 시뮬레이션 시각 k·0.02 s. 스텝 k 끝에 찍힌 프레임으로 계산한 경보는
스텝 k+1의 물리 구간(시각 k·0.02 s부터)에 명령으로 작동한다(f3_env.py:543→634, D439 ⑦). 공은 스텝
`launch_step`(0부터)의 물리 **앞**에서 발사되므로 발사 시각 = launch_step·0.02 s, 조준점 도착 = 그 + 비행 시간.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

import f4_gf_control as gc

POLICY_DT_S = 0.02
EPISODE_S = 6.0                       # 발사 ≤1.5 s + 비행 0.6 + 회피 1.5 + 정지 관찰 ≥2.4
EPISODE_STEPS = int(round(EPISODE_S / POLICY_DT_S))
LAUNCH_BASE_S = 1.0
LAUNCH_JITTER_S = 0.5
BEARINGS_DEG = (-25.0, -15.0, -8.0, -2.5, 2.5, 8.0, 15.0, 25.0)
FRONTAL_DEG = 5.0                     # f3_logic.FRONTAL_BEARING_DEG
AIMS_M = (0.00, 0.15)
GATE_FAR_AIM_M = 0.80                 # 접촉 관문의 '반드시 빗나가는' 공 (운동학 무피격)
ANGLES_DEG = {"A": -2.6, "B": -3.4}
SPEED_M_S, DISTANCE_M = 10.0, 6.0
#: 블록 순서 (ABBA) - 시간 흐름과 각도를 떼어 놓는다
GF_BLOCKS = (("A", 0.00), ("B", 0.00), ("B", 0.15), ("A", 0.15))
#: 접촉 관문 (사전등록) - 서 있는 로봇에 조준 0·0.15는 운동학상 **모두 맞고**(D440 ③), 0.80은 **모두 빗나간다**
GATE_MIN_HIT = 0.90
GATE_MAX_FAR_HIT = 0.05
#: 정지 판정: 해제 뒤 몸통 수평 속력 < 0.05 m/s가 0.5 s 이어지는 첫 시각
STOP_SPEED_M_S, STOP_HOLD_S = 0.05, 0.5
MOVE_START_M = 0.02                   # 경보 순간 대비 몸통 y축 2 cm (D302와 같은 문턱)


def ball_plan(aim_m: float, n_envs: int = 32, seed: int = 20261126) -> list[dict]:
    """한 조건의 공 계획 (환경마다 공 1개). **카메라 각도와 무관**하다 → A·B 짝.

    방위 8개 × 4개씩(32). 조준 부호: 정면 띠(|b| < 5°)는 + / − 균형(방위마다 2:2), 좌우 접근은 D403 주 결합
    (일치: 조준 쪽 = 공이 오는 쪽)을 따른다. 조준 0.00은 부호가 없다.
    """
    if n_envs % len(BEARINGS_DEG):
        raise ValueError("환경 수가 방위 수의 배수가 아니다")
    rng = np.random.default_rng([int(seed), int(round(aim_m * 1000))])
    per = n_envs // len(BEARINGS_DEG)
    plan = []
    for e in range(n_envs):
        b = BEARINGS_DEG[e % len(BEARINGS_DEG)]
        rep = e // len(BEARINGS_DEG)
        if aim_m == 0.0:
            sign = 0.0
        elif abs(b) < FRONTAL_DEG:
            sign = 1.0 if rep % 2 == 0 else -1.0
        else:
            sign = 1.0 if b > 0 else -1.0
        jitter = float(rng.uniform(0.0, LAUNCH_JITTER_S))
        plan.append({"env": e, "bearing_deg": b, "aim_dy_m": sign * float(aim_m),
                     "launch_step": int(round((LAUNCH_BASE_S + jitter) / POLICY_DT_S)),
                     "frontal": abs(b) < FRONTAL_DEG, "rep": rep})
    assert per * len(BEARINGS_DEG) == n_envs
    return plan


def ball_first(env: int) -> bool:
    """두 에피소드 블록에서 공 에피소드가 먼저인가 (환경 절반씩)."""
    return env % 2 == 0


def plan_problems(plans: Mapping[str, Sequence[Mapping]]) -> list[str]:
    """짝·균형 점검: 같은 조준의 A·B 계획이 같은지, 방위·부호 균형, 발사 시각 범위."""
    p = []
    for aim in AIMS_M:
        a, b = plans.get(f"A_{aim:.2f}"), plans.get(f"B_{aim:.2f}")
        if a is None or b is None:
            p.append(f"조준 {aim}의 A·B 계획이 없다")
            continue
        if [dict(x) for x in a] != [dict(x) for x in b]:
            p.append(f"조준 {aim}: A·B 공 계획이 다르다 (짝이 아니다)")
        for bear in BEARINGS_DEG:
            rows = [x for x in a if x["bearing_deg"] == bear]
            if len(rows) != len(a) // len(BEARINGS_DEG):
                p.append(f"조준 {aim} 방위 {bear}: {len(rows)}개 (균형 아님)")
            if aim > 0 and abs(bear) < FRONTAL_DEG:
                s = sum(1 for x in rows if x["aim_dy_m"] > 0)
                if s * 2 != len(rows):
                    p.append(f"조준 {aim} 정면 {bear}: + {s}/{len(rows)} (부호 균형 아님)")
        for x in a:
            t = x["launch_step"] * POLICY_DT_S
            if not (LAUNCH_BASE_S - 1e-9 <= t <= LAUNCH_BASE_S + LAUNCH_JITTER_S + 1e-9):
                p.append(f"발사 시각 {t} 범위 밖")
            if t + DISTANCE_M / SPEED_M_S + gc.DRIVE_S + 2.0 > EPISODE_S:
                p.append(f"에피소드가 회피·정지 관찰을 담지 못한다 (발사 {t})")
    return p


def gate_verdict(no_dodge_hits: Mapping[str, Sequence[bool]]) -> dict:
    """접촉 센서 관문. 키 'aim0.00'·'aim0.15'(맞아야 한다) · 'far0.80'(빗나가야 한다)."""
    out, ok = {}, True
    for k, v in no_dodge_hits.items():
        n = len(v)
        r = (sum(bool(x) for x in v) / n) if n else None
        if k.startswith("far"):
            good = r is not None and r <= GATE_MAX_FAR_HIT
        else:
            good = r is not None and r >= GATE_MIN_HIT
        out[k] = {"n": n, "hit_rate": r, "pass": good}
        ok &= good
    need = {"aim0.00", "aim0.15", "far0.80"}
    if not need <= set(no_dodge_hits):
        ok = False
        out["missing"] = sorted(need - set(no_dodge_hits))
    out["pass"] = bool(ok)
    return out


@dataclass
class CommanderBank:
    """환경마다 L4 하나. GF 경보(래치)와 쪽(±1, 머리 기준 공 쪽)만 받는다 - 관측에 넣지 않는다."""
    n_envs: int
    cmds: list = field(default_factory=list)

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.cmds = [gc.DodgeCommander() for _ in range(self.n_envs)]

    def step(self, t_s: float, alarm: Sequence[float], side: Sequence[float]) -> np.ndarray:
        out = np.zeros((self.n_envs, 3))
        for e in range(self.n_envs):
            out[e] = self.cmds[e].step(t_s, float(alarm[e]) > 0.5, float(side[e]))
        return out

    def summary(self) -> list[dict]:
        return [{"events": [list(x) for x in c.events], "counters": dict(c.counters)} for c in self.cmds]


# ------------------------------------------------------------ 사건 시각 -------- #
def _first(flags) -> int | None:
    idx = np.flatnonzero(np.asarray(flags, bool))
    return int(idx[0]) if idx.size else None


def lateral_axis(quat_xyzw) -> np.ndarray:
    """몸통 y축(수평) - f3_env._track_clearing과 같은 정의."""
    qx, qy, qz, qw = quat_xyzw
    fx = 1.0 - 2.0 * (qy * qy + qz * qz)
    fy = 2.0 * (qx * qy + qz * qw)
    yaw = math.atan2(fy, fx)
    return np.array([-math.sin(yaw), math.cos(yaw)])


def episode_events(rec: Mapping[str, np.ndarray], launch_step: int, flight_s: float,
                   *, width: int = 160, height: int = 120, gf_rows: int = 55) -> dict:
    """한 환경 · 한 에피소드의 같은 시간축 기록 → 사건 시각 (초, 시뮬레이션 시간).

    rec 키 (모두 길이 T, 인덱스 i = 스텝 i+1의 끝): alarm, side, cmd_vy, root_pos(T,3), root_quat(T,4),
    ball_uvz(T,3), hit(누적 불), contact_force(T). 시각은 (i+1)·dt.
    """
    T = len(rec["alarm"])
    t = (np.arange(T) + 1) * POLICY_DT_S
    t_launch = launch_step * POLICY_DT_S
    t_arrive = t_launch + float(flight_s)
    uvz = np.asarray(rec["ball_uvz"], float)
    after = t > t_launch - 1e-9
    inside = (uvz[:, 2] > 0) & (uvz[:, 0] >= 0) & (uvz[:, 0] < width) & (uvz[:, 1] >= 0) & (uvz[:, 1] < height)
    in_gf = inside & (uvz[:, 1] < gf_rows)
    i_vis = _first(inside & after)
    i_gf = _first(in_gf & after)
    i_alarm = _first(np.asarray(rec["alarm"]) > 0.5)
    i_cmd = _first(np.abs(np.asarray(rec["cmd_vy"])) > 1e-6)
    pos = np.asarray(rec["root_pos"], float)
    out = {"t_launch_s": t_launch, "t_arrive_s": t_arrive,
           "t_visible_s": None if i_vis is None else float(t[i_vis]),
           "t_gf_entry_s": None if i_gf is None else float(t[i_gf]),
           "t_alarm_s": None if i_alarm is None else float(t[i_alarm]),
           "pre_launch_alarm": i_alarm is not None and t[i_alarm] < t_launch - 1e-9,
           # 명령은 그 스텝의 물리 구간 시작부터 작동한다 → 작동 시각 = 스텝 시작 = t − dt
           "t_cmd_effective_s": None if i_cmd is None else float(t[i_cmd] - POLICY_DT_S),
           "side_at_alarm": None if i_alarm is None else float(rec["side"][i_alarm]),
           "cmd_sign": None if i_cmd is None else float(np.sign(rec["cmd_vy"][i_cmd]))}
    out["lead_s"] = None if i_alarm is None else t_arrive - float(t[i_alarm])
    i_move = None
    if i_alarm is not None:
        axis = lateral_axis(rec["root_quat"][i_alarm])
        lat = (pos[:, :2] - pos[i_alarm, :2]) @ axis
        moved = np.abs(lat) >= MOVE_START_M
        moved[:i_alarm + 1] = False
        i_move = _first(moved)
        out["lateral_at_arrival_m"] = float(np.interp(t_arrive, t, lat))
        out["max_lateral_m"] = float(lat[np.argmax(np.abs(lat))])
    out["t_move_start_s"] = None if i_move is None else float(t[i_move])
    out["alarm_to_move_s"] = (None if i_move is None else float(t[i_move] - t[i_alarm]))
    hit = np.asarray(rec["hit"], bool)
    i_hit = _first(hit)
    out["hit"] = i_hit is not None
    out["t_first_contact_s"] = None if i_hit is None else float(t[i_hit])
    # 해제와 정지
    vy = np.asarray(rec["cmd_vy"])
    active = np.abs(vy) > 1e-6
    if active.any():
        last = int(np.flatnonzero(active)[-1])
        t_rel = float(t[last])
        sp = np.r_[0.0, np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) / POLICY_DT_S]
        hold = int(round(STOP_HOLD_S / POLICY_DT_S))
        stop = None
        for i in range(last + 1, T - hold + 1):
            if np.all(sp[i:i + hold] < STOP_SPEED_M_S):
                stop = i
                break
        out["t_release_s"] = t_rel
        out["stop_after_release_s"] = None if stop is None else float(t[stop] - t_rel)
        out["travel_after_release_m"] = float(np.linalg.norm(pos[(stop if stop is not None else T - 1), :2]
                                                             - pos[last, :2]))
        out["stopped_in_episode"] = stop is not None
    return out


def failure_cause(ev: Mapping, *, frontal: bool, aim_dy: float, bearing: float) -> str | None:
    """피격 원인 분류 (사전등록 규칙). 피하지 못한 공에만."""
    if not ev.get("hit"):
        return None
    if ev.get("t_alarm_s") is None or ev.get("lead_s") is None or ev["lead_s"] <= 0:
        return "경보 없음·늦음"
    if frontal:
        # 정면 띠는 공이 오는 쪽으로 '맞는 쪽'을 정할 수 없다(D112) - 조준 쪽으로 움직였는지만 본다
        if aim_dy != 0 and ev.get("cmd_sign") is not None and np.sign(aim_dy) == ev["cmd_sign"]:
            return "방향 선택 (정면 - 조준 쪽으로 이동)"
        return "운동 능력·시간 (정면 - 조준 반대쪽 또는 중앙 조준)"
    want = gc.dodge_side(1.0 if bearing > 0 else -1.0)
    if ev.get("cmd_sign") is not None and ev["cmd_sign"] != want:
        return "방향 선택 (GF 쪽 판독 오류)"
    return "운동 능력·시간 (올바른 쪽으로 움직였으나 맞음)"
