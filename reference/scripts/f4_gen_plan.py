"""일반화 탐색 계획 (D452 F, CPU 개발만 · 실행 승인 없음). 0.15 m 확인 실험들과 분리한다.

환경마다 공 속도 · 발사 거리 · 조준 오프셋 크기 · 접근 방위를 바꾼다(공 반지름은 0.12 m 고정 - 반지름은 별도 후속 연구).
속도 [8, 12] m/s · 거리 [5, 7] m는 블록마다 라틴 초방격(32칸), 조준 크기 {0.10, 0.20} m(0.15 제외), 방위는 D450과 같은 4층 × 좌우 층화.
"""
from __future__ import annotations

import numpy as np

import f3_logic as f3
import f4_v3_plan as vp

SEED = 20261207                       # 미사용 확인 (D451 · D452)
N_BLOCKS = 4
N_ENVS = 32
SPEED_RANGE = (8.0, 12.0)
DIST_RANGE = (5.0, 7.0)
AIMS = (0.10, 0.20)
STRATA_DEG = ((0.25, 5.0), (5.0, 11.0), (11.0, 18.0), (18.0, 26.0))
BOUNDARY_FLIGHT_S = 0.45              # 이보다 짧은 비행은 회피 경계(선행 약 0.36~0.40 s, D451) 근처라 표시만 한다


def _lhs(rng, n, lo, hi):
    u = (rng.permutation(n) + rng.uniform(0, 1, n)) / n
    return lo + u * (hi - lo)


def block_plan(block: int, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng([int(seed), 7, int(block)])
    sp = _lhs(rng, N_ENVS, *SPEED_RANGE)
    di = _lhs(rng, N_ENVS, *DIST_RANGE)
    plan, e = [], 0
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        for s, (lo, hi) in enumerate(STRATA_DEG):
            for rep in range(4):
                b = sgn * float(rng.uniform(lo, hi))
                aim = AIMS[(rep + s) % 2]
                frontal = abs(b) < vp.FRONTAL_DEG
                dy = (aim if rep % 2 == 0 else -aim) if frontal else sgn * aim
                spd, dist = float(sp[e]), float(di[e])          # 반올림하지 않는다 - 라틴 초방격 칸 경계를 넘을 수 있다
                flight = f3.flight_time(spd, dist)
                plan.append({"env": e, "block": int(block), "bearing_deg": round(b, 4), "aim_dy_m": dy, "aim_abs_m": aim,
                             "speed_m_s": spd, "distance_m": dist, "flight_s": flight, "boundary": flight < BOUNDARY_FLIGHT_S,
                             "launch_step": int(round((vp.LAUNCH_BASE_S + float(rng.uniform(0, vp.LAUNCH_JITTER_S))) / vp.POLICY_DT_S)),
                             "frontal": frontal, "side": side, "stratum": s})
                e += 1
    return plan


def all_plans(seed: int = SEED) -> list[list[dict]]:
    return [block_plan(b, seed) for b in range(N_BLOCKS)]


def launch_groups(env_ids: list[int], plan: list[dict | None]) -> dict:
    """발사할 환경들을 (속도, 거리)로 묶는다 - 묶음마다 환경의 전역값을 바꿔 원래 발사 함수를 부른다."""
    g: dict = {}
    for e in env_ids:
        p = plan[e]
        if p is None:
            continue
        g.setdefault((float(p["speed_m_s"]), float(p["distance_m"])), []).append(int(e))
    return g


def plan_problems(plans: list[list[dict]]) -> list[str]:
    p = []
    for blk, pl in enumerate(plans):
        if len(pl) != N_ENVS:
            p.append(f"블록 {blk} 환경 수")
        if any(abs(x["aim_abs_m"] - 0.15) < 1e-9 for x in pl):
            p.append("0.15 m 조준이 섞였다 - 확인 실험과 분리해야 한다")
        for x in pl:
            if not (SPEED_RANGE[0] <= x["speed_m_s"] <= SPEED_RANGE[1] and DIST_RANGE[0] <= x["distance_m"] <= DIST_RANGE[1]):
                p.append(f"블록 {blk} 환경 {x['env']}: 범위 밖")
            if x["launch_step"] * vp.POLICY_DT_S + x["flight_s"] + 1.5 + 2.0 > vp.EPISODE_S:
                p.append("에피소드가 짧다")
        # 라틴 초방격: 속도 · 거리 각 32칸에 하나씩
        for key, (lo, hi) in (("speed_m_s", SPEED_RANGE), ("distance_m", DIST_RANGE)):
            bins = sorted(min(31, int((x[key] - lo) / (hi - lo) * 32)) for x in pl)
            if bins != list(range(32)):
                p.append(f"블록 {blk}: {key} 라틴 초방격 아님")
    return p


ARMS = ("G0", "G1sym", "TTC_d321")
WORKER_SEED = {a: SEED * 10 + i for i, a in enumerate(ARMS)}
AIM_M = None                          # 환경마다 다르다 (계획의 aim_dy_m)


def block_order(block: int) -> tuple[str, ...]:
    k = block % len(ARMS)
    return ARMS[k:] + ARMS[:k]
