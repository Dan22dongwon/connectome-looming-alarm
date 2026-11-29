"""D445 - 대기 공 수정 프로필과 GF 대 TTC 탐색 파일럿 계획 (순수 python, 시험 `tests/test_f4_d445_plan.py`).

대기 공 (C): 기존 `DodgeVecEnv._park_ball`은 모든 공을 **세계** (50, 50, 1)에 둔다 → 32환경 격자에서 환경 15 원점과 겹친다(D444 B).
수정 프로필은 공을 **자기 환경 원점 + (50, 50, r)**(네 환경 사이 한가운데, 바닥에 정지)에 둔다. 기존 D403·D441·D443 경로는 그대로다.
"""
from __future__ import annotations

import math

import numpy as np

import f4_d443_plan as dp

SEED = 20261130                     # 탐색 씨 (확인 실험은 20261201 · 20261202, 재사용 금지)
ENV_SPACING_M = 100.0               # f3_logic.ENV_SPACING_M
PARK_LOCAL = (50.0, 50.0, 0.12)     # 환경 원점 기준 (바닥 위 공 반지름)
FAR_CLIP_M = 60.0                   # 머리 카메라 먼 자르기 면
CAM_HEIGHT_M = 1.25
DODGE_REACH_M = 3.0                 # 회피·관성으로 원점에서 벗어날 수 있는 최대 (D441·D443 실측 ≤ 1.7 m에 여유)
ARMS = {                            # 사전등록 (GPU 결과 보기 전)
    "G0": {"detector": "circuit_gf", "alarm_decoders": None, "timing": "reports/f3_alarm_timing_v5c_pooled_fa010.json",
           "readout_report": None, "kind": "worker"},
    "G1sym": {"detector": "circuit_gf", "alarm_decoders": "reports/d443/alarm_decoders_g1sym.json",
              "timing": "reports/d443/alarm_timing_g1sym.json", "readout_report": None, "kind": "worker"},
    "TTC": {"detector": "ttc_integrator", "alarm_decoders": None, "timing": "reports/f3_alarm_timing_v5c_pooled_fa010.json",
            "readout_report": None, "kind": "worker"},
    "KEEPW1": {"detector": "circuit_keepw_gf_s1", "alarm_decoders": None, "timing": None,
               "readout_report": "reports/f3_gf_readouts_d388.json", "kind": "worker"},
    "ORACLE": {"kind": "oracle"},
}
PRIMARY = ("G0", "TTC", 0.15)       # 주 비교 (논문 연속성)
SECONDARY = ("G1sym", "TTC", 0.15)  # 보조 (해독기 개선 포함)
#: 블록 우선순위 - 예산이 모자라면 뒤에서부터 못 돈다 (주 비교가 먼저)
BLOCKS = (("G0", 0.15), ("TTC", 0.15), ("G1sym", 0.15), ("KEEPW1", 0.15), ("ORACLE", 0.15),
          ("G0", 0.00), ("TTC", 0.00), ("G1sym", 0.00), ("KEEPW1", 0.00), ("ORACLE", 0.00))
#: 관문: 기존 NO-DODGE 접촉 관문 + 리셋 뒤 1 s 무공 경보 0 (모든 환경, GF-G0 작업자)
RESET_WINDOW_S = 1.0
RESET_GATE_ARMS = ("G0",)


def plan(aim_m: float, n_envs: int = 32):
    return dp.plan(aim_m, n_envs, SEED)


def grid_origins(n_envs: int, spacing: float = ENV_SPACING_M) -> np.ndarray:
    """격자 원점 - 기록된 D443 몸통 초기 위치로 맞춘 식 (열 = ceil(√n), 행 = ceil(n/열); 32환경이면 6 × 6)."""
    cols = int(math.ceil(math.sqrt(n_envs)))
    rows = int(math.ceil(n_envs / cols))
    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    o = np.zeros((n_envs, 3))
    o[:, 0] = -(ii.flatten()[:n_envs] - (rows - 1) / 2) * spacing
    o[:, 1] = (jj.flatten()[:n_envs] - (cols - 1) / 2) * spacing
    return o


def park_positions(origins: np.ndarray, rule: str) -> np.ndarray:
    if rule == "legacy":                     # DodgeVecEnv 기본 (세계 좌표)
        return np.tile([50.0, 50.0, 1.0], (len(origins), 1))
    if rule == "local":
        return origins + np.array(PARK_LOCAL)
    raise KeyError(rule)


def park_problems(origins: np.ndarray, rule: str) -> dict:
    """모든 공 × 모든 로봇 카메라 거리 · 공끼리 거리. 회피로 로봇이 움직일 수 있는 만큼(DODGE_REACH) 줄여 본다."""
    P = park_positions(origins, rule)
    cams = origins + np.array([0, 0, CAM_HEIGHT_M])
    d = np.linalg.norm(P[:, None, :] - cams[None, :, :], axis=2)            # (공, 로봇)
    worst = float(d.min()) - DODGE_REACH_M
    pair = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) + np.eye(len(P)) * 1e9
    out = {"min_ball_to_camera_m": float(d.min()), "min_after_dodge_reach_m": worst,
           "min_ball_to_ball_m": float(pair.min()), "worst_env": int(np.unravel_index(d.argmin(), d.shape)[1])}
    out["problems"] = []
    if worst <= FAR_CLIP_M:
        out["problems"].append(f"공이 어떤 로봇 카메라의 먼 면 {FAR_CLIP_M} m 안에 들어온다 (최소 {worst:.2f} m)")
    if out["min_ball_to_ball_m"] < 1.0:
        out["problems"].append("대기 공끼리 겹친다")
    return out
