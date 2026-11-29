"""D452 - 좌우 상호작용 확인 실험(H1 · H2) 계획 (순수 python, 시험 `tests/test_f4_d452_plan.py`).

거울 짝 설계: 블록마다 왼쪽 궤적 16개를 층화 연속 균일로 뽑고(정면 띠 밖, [5, 11) · [11, 18) · [18, 26)° 각 5 · 5 · 6),
환경 16~31에 그 거울상(방위 · 조준 부호 반전, 발사 스텝 같음)을 둔다. 6블록 → 거울 짝 96 = 공 조건 192.
거리 · 속도 · 공 크기 · 조준 크기 · 초기 자세(pose1)는 실행 전역값이라 좌우가 같다.
"""
from __future__ import annotations

import numpy as np

import f4_v3_plan as vp

SEED = 20261202                       # 확인 씨 (D446부터 예약 · D450 예비 · D451/D452 미사용 확인)
N_BLOCKS = 6
N_ENVS = 32
HALF = 16
AIM_M = 0.15
STRATA_DEG = ((5.0, 11.0), (11.0, 18.0), (18.0, 26.0))
PER_STRATUM = (5, 5, 6)               # 왼쪽 16 = 5 + 5 + 6
ARMS = ("G0", "G1sym", "TTC_d321")
WORKER_SEED = {"G0": SEED * 10 + 0, "G1sym": SEED * 10 + 1, "TTC_d321": SEED * 10 + 2}
H1 = ("G0", "TTC_d321")               # δ = TTC − G0
H2 = ("G0", "G1sym")                  # δ = G1sym − G0


def block_order(block: int) -> tuple[str, ...]:
    k = block % len(ARMS)
    return ARMS[k:] + ARMS[:k]


def block_plan(block: int, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng([int(seed), int(round(AIM_M * 1000)), 452, int(block)])
    left = []
    for s, ((lo, hi), cnt) in enumerate(zip(STRATA_DEG, PER_STRATUM)):
        for _ in range(cnt):
            b = float(rng.uniform(lo, hi))
            jitter = float(rng.uniform(0.0, vp.LAUNCH_JITTER_S))
            left.append({"bearing_deg": round(b, 4), "aim_dy_m": AIM_M, "stratum": s,
                         "launch_step": int(round((vp.LAUNCH_BASE_S + jitter) / vp.POLICY_DT_S))})
    plan = []
    for e, p in enumerate(left):
        plan.append({**p, "env": e, "block": int(block), "side": "left", "frontal": False, "pair": f"b{block}m{e}",
                     "type": f"left-s{p['stratum']}"})
    for e, p in enumerate(left):
        plan.append({**p, "env": e + HALF, "block": int(block), "side": "right", "frontal": False, "pair": f"b{block}m{e}",
                     "bearing_deg": -p["bearing_deg"], "aim_dy_m": -p["aim_dy_m"], "type": f"right-s{p['stratum']}"})
    return plan


def all_plans(seed: int = SEED) -> list[list[dict]]:
    return [block_plan(b, seed) for b in range(N_BLOCKS)]


def plan_problems(plans: list[list[dict]]) -> list[str]:
    p = []
    if len(plans) != N_BLOCKS:
        p.append("블록 수")
    keys = set()
    for blk, pl in enumerate(plans):
        if len(pl) != N_ENVS:
            p.append(f"블록 {blk} 환경 수")
            continue
        for e in range(HALF):
            L, R = pl[e], pl[e + HALF]
            if not (R["bearing_deg"] == -L["bearing_deg"] and R["aim_dy_m"] == -L["aim_dy_m"]
                    and R["launch_step"] == L["launch_step"] and R["pair"] == L["pair"] and R["stratum"] == L["stratum"]):
                p.append(f"블록 {blk} 짝 {e}: 거울이 아니다")
            if not (L["bearing_deg"] > 0 and L["side"] == "left" and R["side"] == "right"):
                p.append(f"블록 {blk} 짝 {e}: 쪽")
            lo, hi = STRATA_DEG[L["stratum"]]
            if not (lo <= L["bearing_deg"] < hi) or abs(L["bearing_deg"]) < vp.FRONTAL_DEG:
                p.append(f"블록 {blk} 짝 {e}: 층 범위")
            if abs(L["aim_dy_m"]) != AIM_M or (L["aim_dy_m"] > 0) != (L["bearing_deg"] > 0):
                p.append(f"블록 {blk} 짝 {e}: 조준 (일치 결합)")
            t = L["launch_step"] * vp.POLICY_DT_S
            if t + vp.DISTANCE_M / vp.SPEED_M_S + 1.5 + 2.0 > vp.EPISODE_S:
                p.append("에피소드가 짧다")
            keys.add((L["bearing_deg"], L["launch_step"]))
        if [sum(1 for x in pl[:HALF] if x["stratum"] == s) for s in range(3)] != list(PER_STRATUM):
            p.append(f"블록 {blk}: 층 개수")
    if len(keys) != N_BLOCKS * HALF:
        p.append(f"거울 짝 궤적이 겹친다: {len(keys)}")
    return p
