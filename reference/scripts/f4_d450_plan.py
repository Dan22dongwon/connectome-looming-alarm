"""D450 - GF 대 TTC 256쌍 확인 실험 계획 (순수 python, 시험 `tests/test_f4_d450_plan.py`).

**추론 대상(사전 정의한 실험 분포)** `[확실: 설계]`: 거리 6 m · 속도 10 m/s · 조준 오프셋 0.15 m(정면 띠는 부호 2:2,
옆은 공이 오는 쪽 = D403 일치 결합)에서, 접근 방위를 **네 층 × 좌우**로 층화한 연속 균일 분포와 발사 시각 1.0 + U(0, 0.5) s.
블록마다 새 계획을 뽑고(씨 [SEED, 150, 블록]), 세 감지기에 **똑같은 계획**을 준다. 좌우는 거울이 아니라 **독립 표본**이다.
→ 256쌍은 이 분포에서 층화 무작위로 뽑은 독립 궤적이다. 결론은 이 분포로 한정한다.
"""
from __future__ import annotations

import math

import numpy as np

import f4_v3_plan as vp

SEED = 20261201                       # 확인 씨 (D446부터 예약, D449에서 미사용 확인)
BACKUP_SEED = 20261202                # 예비 - 실행 중단 때만, 쓰면 기록
N_BLOCKS = 8
N_ENVS = 32
AIM_M = 0.15
#: 방위 층 (좌측 +, 도). 옛 고정 방위 2.5 · 8 · 15 · 25를 각각 품는다. 첫 층 = 정면 띠(|b| < 5°)
STRATA_DEG = ((0.25, 5.0), (5.0, 11.0), (11.0, 18.0), (18.0, 26.0))
PER_STRATUM_SIDE = 4                  # 층 × 쪽마다 4 → 32
ARMS = ("G0", "G1sym", "TTC_d321")
PRIMARY = ("G0", "TTC_d321")
SECONDARY = ("G1sym", "TTC_d321")
EXPLORATORY = ("G0", "G1sym")
#: 감지기마다 독립 난수 (작업자 회로 씨). 같은 GF 회로를 쓰는 G0 · G1sym도 서로 다른 흐름을 받는다
WORKER_SEED = {"G0": SEED * 10 + 0, "G1sym": SEED * 10 + 1, "TTC_d321": SEED * 10 + 2}


def block_order(block: int) -> tuple[str, ...]:
    """블록마다 세 팔 순서를 돌린다(라틴 방진: 8블록에서 각 팔이 각 자리에 2~3번)."""
    k = block % len(ARMS)
    return ARMS[k:] + ARMS[:k]


def ball_first(env: int, block: int) -> bool:
    """공 에피소드가 먼저인 환경 - 블록마다 절반씩 뒤바꿔 순서 효과를 맞춘다."""
    return (env + block) % 2 == 0


def block_plan(block: int, seed: int = SEED, n_envs: int = N_ENVS, aim_m: float = AIM_M) -> list[dict]:
    if n_envs != 2 * len(STRATA_DEG) * PER_STRATUM_SIDE:
        raise ValueError("환경 32개를 가정한다")
    rng = np.random.default_rng([int(seed), int(round(aim_m * 1000)), int(block)])
    plan, e = [], 0
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        for s, (lo, hi) in enumerate(STRATA_DEG):
            for rep in range(PER_STRATUM_SIDE):
                b = sgn * float(rng.uniform(lo, hi))
                frontal = abs(b) < vp.FRONTAL_DEG
                if frontal:
                    dy = aim_m if rep % 2 == 0 else -aim_m            # 정면 띠: 부호 2:2
                else:
                    dy = sgn * aim_m                                   # 일치 결합
                jitter = float(rng.uniform(0.0, vp.LAUNCH_JITTER_S))
                plan.append({"env": e, "block": int(block), "bearing_deg": round(b, 4), "aim_dy_m": dy,
                             "launch_step": int(round((vp.LAUNCH_BASE_S + jitter) / vp.POLICY_DT_S)),
                             "frontal": frontal, "side": side, "stratum": s, "type": f"{side}-s{s}"
                             + (f"-{'+' if dy > 0 else '-'}" if frontal else "")})
                e += 1
    return plan


def all_plans(seed: int = SEED) -> list[list[dict]]:
    return [block_plan(b, seed) for b in range(N_BLOCKS)]


def nominal_trajectory(p: dict) -> dict:
    """몸 기준(발사 순간 머리 방향) 명목 궤적: 시작점 · 도착점(조준) · 속도 방향."""
    b = math.radians(p["bearing_deg"])
    start = np.array([vp.DISTANCE_M * math.cos(b), vp.DISTANCE_M * math.sin(b)])
    target = np.array([0.0, p["aim_dy_m"]])
    d = target - start
    v = vp.SPEED_M_S * d / np.linalg.norm(d)
    return {"start_xy": start.tolist(), "target_xy": target.tolist(), "velocity_xy": v.tolist(),
            "approach_deg": math.degrees(math.atan2(-d[1], -d[0])), "launch_s": p["launch_step"] * vp.POLICY_DT_S}


def plan_problems(plans: list[list[dict]]) -> list[str]:
    p = []
    if len(plans) != N_BLOCKS:
        p.append(f"블록 수 {len(plans)} ≠ {N_BLOCKS}")
    keys = set()
    for blk, pl in enumerate(plans):
        if len(pl) != N_ENVS:
            p.append(f"블록 {blk}: 환경 {len(pl)}")
        for side in ("left", "right"):
            for s in range(len(STRATA_DEG)):
                c = [x for x in pl if x["side"] == side and x["stratum"] == s]
                if len(c) != PER_STRATUM_SIDE:
                    p.append(f"블록 {blk} {side} 층 {s}: {len(c)}")
                lo, hi = STRATA_DEG[s]
                if any(not (lo <= abs(x["bearing_deg"]) < hi) for x in c):
                    p.append(f"블록 {blk} {side} 층 {s}: 범위 밖 방위")
                if any((x["bearing_deg"] > 0) != (side == "left") for x in c):
                    p.append(f"블록 {blk}: 쪽 부호 불일치")
            fr = [x for x in pl if x["side"] == side and x["frontal"]]
            if sum(x["aim_dy_m"] > 0 for x in fr) * 2 != len(fr):
                p.append(f"블록 {blk} {side}: 정면 조준 부호 균형 아님")
        for x in pl:
            if not x["frontal"] and math.copysign(1, x["aim_dy_m"]) != math.copysign(1, x["bearing_deg"]):
                p.append(f"블록 {blk} 환경 {x['env']}: 일치 결합 아님")
            if abs(abs(x["aim_dy_m"]) - AIM_M) > 1e-12:
                p.append("조준 크기")
            t = x["launch_step"] * vp.POLICY_DT_S
            if t + vp.DISTANCE_M / vp.SPEED_M_S + 1.5 + 2.0 > vp.EPISODE_S:
                p.append("에피소드가 짧다")
            keys.add((x["bearing_deg"], x["aim_dy_m"], x["launch_step"]))
    if len(keys) != sum(len(pl) for pl in plans):
        p.append(f"같은 궤적이 겹친다: 서로 다른 궤적 {len(keys)}")
    return p
