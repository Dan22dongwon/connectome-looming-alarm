"""D443 - G0 대 G1sym 폐루프 파일럿의 계획 (순수 python, 시험 `tests/test_f4_d443_plan.py`).

4층(중앙 0.00 / 비껴 0.15 × 왼쪽 / 오른쪽 접근) × 16 = 64 시나리오. 오른쪽 시나리오는 왼쪽의 **수평 거울상**
(방위 −b · 조준 −dy · 같은 발사 시각)이다. 같은 계획을 두 해독기에 그대로 쓴다(짝). 카메라 −2.6° 고정.
"""
from __future__ import annotations

import numpy as np

import f4_v3_plan as vp

SEED = 20261128                              # 새 씨 - 보정(dev · v5c 캡처)·E1(20261125)·D441(20261126)과 다르다
SIDE_BEARINGS = (2.5, 8.0, 15.0, 25.0)       # 왼쪽(+) 접근. 오른쪽은 부호를 뒤집는다
ANGLE_DEG = -2.6
ARMS = {"G0": {"alarm_decoders": None, "timing": "reports/f3_alarm_timing_v5c_pooled_fa010.json"},
        "G1sym": {"alarm_decoders": "reports/d443/alarm_decoders_g1sym.json",
                  "timing": "reports/d443/alarm_timing_g1sym.json"}}
#: 블록 순서 ABBA - 시간 흐름과 해독기를 떼어 놓는다
BLOCKS = (("G0", 0.00), ("G1sym", 0.00), ("G1sym", 0.15), ("G0", 0.15))


def plan(aim_m: float, n_envs: int = 32, seed: int = SEED) -> list[dict]:
    """환경 0..15 = 왼쪽 접근, 16..31 = 그 거울상. 방위 4 × 4."""
    half = n_envs // 2
    if half != 4 * len(SIDE_BEARINGS):
        raise ValueError("환경 32개(층마다 16)를 가정한다")
    rng = np.random.default_rng([int(seed), int(round(aim_m * 1000))])
    left = []
    for e in range(half):
        b = SIDE_BEARINGS[e % len(SIDE_BEARINGS)]
        rep = e // len(SIDE_BEARINGS)
        if aim_m == 0.0:
            dy = 0.0
        elif abs(b) < vp.FRONTAL_DEG:
            dy = aim_m if rep % 2 == 0 else -aim_m           # 정면 띠: 부호 2:2
        else:
            dy = aim_m                                        # 일치 결합 (조준 쪽 = 공 쪽)
        jitter = float(rng.uniform(0.0, vp.LAUNCH_JITTER_S))
        left.append({"env": e, "bearing_deg": b, "aim_dy_m": dy,
                     "launch_step": int(round((vp.LAUNCH_BASE_S + jitter) / vp.POLICY_DT_S)),
                     "frontal": abs(b) < vp.FRONTAL_DEG, "side": "left", "mirror_of": None})
    right = [{**p, "env": p["env"] + half, "bearing_deg": -p["bearing_deg"], "aim_dy_m": -p["aim_dy_m"] + 0.0,
              "side": "right", "mirror_of": p["env"]} for p in left]
    return left + right


def plan_problems(plans: dict) -> list[str]:
    p = []
    for aim in (0.00, 0.15):
        pl = plans.get(aim)
        if pl is None:
            p.append(f"조준 {aim} 계획 없음")
            continue
        half = len(pl) // 2
        for a, b in zip(pl[:half], pl[half:]):
            if not (b["bearing_deg"] == -a["bearing_deg"] and b["aim_dy_m"] == -a["aim_dy_m"]
                    and b["launch_step"] == a["launch_step"] and b["mirror_of"] == a["env"]):
                p.append(f"거울 짝이 아니다: {a['env']} ↔ {b['env']}")
        if sum(1 for x in pl if x["side"] == "left") != 16:
            p.append("층마다 16이 아니다")
        for x in pl:
            t = x["launch_step"] * vp.POLICY_DT_S
            if t + vp.DISTANCE_M / vp.SPEED_M_S + 1.5 + 2.0 > vp.EPISODE_S:
                p.append("에피소드가 짧다")
    return p
