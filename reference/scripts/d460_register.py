"""D460: 검증 산출(통계 추론 단위 · 실행 조건)을 `results/`에 등록한다 (읽기만 · 새 실행 없음).

왜 있는가 `[확실]`: D460이 원고에 새로 적는 숫자도 `paper/numbers.csv` → `results/…`로
되짚여야 한다. 이 글은 **이미 계산된** `reports/d460/*.json`과 **코드 상수 · 실행 기록**을
모아 두 파일로 만든다. 시뮬레이션 · GPU · 학습이 없다.

출력: `results/p0/d460_cluster_stats.json` · `results/p0/d460_run_conditions.json`
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results" / "p0"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def provenance(source: str, note: str) -> dict:
    return {"source": source, "script": "scripts/d460_register.py",
            "run_id": "d460_verification",
            "generating_commit_inferred": _git("rev-parse", "--short=12", "HEAD"),
            "collected_at_commit": _git("rev-parse", "--short=7", "HEAD"),
            "collected_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "trimmed_keys": ["levels.*.per_cell"], "note": note}


def cluster_stats() -> dict:
    raw = json.loads((REPORTS / "d460/cluster_stats.json").read_text(encoding="utf-8"))
    levels = {}
    for arm, rec in raw["levels"].items():
        trimmed = {k: v for k, v in rec.items() if k != "per_cell"}
        levels[arm] = trimmed
    pd_ = raw["paired_differences"]
    out = {
        "stage": "d460_cluster_stats",
        "note": raw["note"],
        "registered_cells": raw["registered_cells"],
        "bootstrap": raw["bootstrap"],
        "levels": levels,
        "paired_differences": {k: v for k, v in pd_.items() if k != "rows"},
        "paired_rows": pd_["rows"],
    }
    out["_provenance"] = provenance(
        "reports/d460/cluster_stats.json (scripts/d460_cluster_stats.py)",
        "[확실] 사후 민감도다 — 등록 분석을 대체하지 않는다. 기존 폐루프 기록의 재집계")
    return out


def run_conditions() -> dict:
    """실행 조건: **코드가 실제로 거는 값**과 기록 파일의 값을 나란히 둔다. `[확실]`"""
    d450 = json.loads((REPORTS / "d450/confirm_main.json").read_text(encoding="utf-8"))
    d452 = json.loads((REPORTS / "d452/confirm_main.json").read_text(encoding="utf-8"))
    out = {
        "stage": "d460_run_conditions",
        "note": ("[확실] `_apply_common`이 setup을 **덮어쓰기 전에** 적으므로 기록의 "
                 "`physics_dt_s` · `decimation`은 **옛 값**이다. 실제 값은 호출 코드에서 "
                 "읽었고, D450 · D452가 적은 `hold`가 그 값을 확인해 준다"),
        "code_constants": {
            "f3_logic.PHYSICS_DT_S": 0.00125, "f3_logic.POLICY_DT_S": 0.02,
            "f3_smoke.build.sets_sim_dt": "f3.PHYSICS_DT_S",
            "f3_smoke.build.sets_decimation": 1,
            "f1_logic.physics_steps_per_decision": "policy_dt / sim.dt",
            "f1_logic.MAX_LIN_VEL_m_s": 1.0, "f1_logic.FALL_FORCE_N": 1.0,
            "f1_logic.FALL_TILT_DEG": 45.0, "f1_logic.BALL_RADIUS_M": 0.12,
            "f1_logic.GROUND_MARGIN_M": 0.02,
            "f4_gf_control.VY_MAX_M_S": 2.0, "f4_gf_control.DRIVE_S": 1.5,
            "run_preflight.RULE_GATE_PITCH_DEG": 8.2,
            "f4_v3_plan.ANGLES_DEG": {"A": -2.6, "B": -3.4},
            "camera": {"width": 160, "height": 120, "update_period_s": 0.02,
                       "focal_length_mm": 15.0, "horizontal_aperture_mm": 20.0,
                       "clipping_range_m": [0.05, 60.0]},
            "ball_launch": {"horizontal_m_s": "speed toward the aim point (10.0)",
                            "vertical_m_s": "0.5 * 9.81 * flight_s (gravity cancelled)",
                            "flight_s": "distance_m / speed_m_s",
                            "gravity": "on (disable_gravity=False)"},
            "hit_rule": ("ball-filtered contact force > 1 N on torso/head colliders, "
                         "counted only before the ball first touches the ground"),
        },
        "executed": {
            "f3_closed_loop_both_studies": {"sim_dt_s": 0.00125, "env_decimation": 1,
                                            "action_hold_steps": 16, "policy_dt_s": 0.02,
                                            "camera_pitch_deg": 8.2,
                                            "lateral_cap_m_s": 1.0,
                                            "checkpoint": "v1 91507a3a"},
            "f1_experiment_a_and_standstill": {"sim_dt_s": 0.00125, "env_decimation": 1,
                                               "action_hold_steps": 16, "policy_dt_s": 0.02,
                                               "checkpoint": "v5 5e470900 / v1 91507a3a"},
            "f4_d450_d452": {"sim_dt_s": 0.00125, "env_decimation": 1,
                             "action_hold_steps": int(d450["hold"]),
                             "policy_dt_s": 0.02, "camera_pitch_deg": -2.6,
                             "lateral_cap_m_s": 2.0, "dodge_drive_s": 1.5,
                             "flight_s": float(d450["flight_s"]),
                             "checkpoint": "R0clip f7d9a189 + pose1 + reset kick off"},
        },
        "stale_record_fields": {
            "where": ["reports/d450/confirm_main.json:/setup/physics_dt_s",
                      "reports/d452/confirm_main.json:/setup/physics_dt_s",
                      "results/f3_main/f3_rule_gate.json:/setup/physics_dt_s",
                      "results/f3_main/f3_rule_gate_v1c.json:/setup/physics_dt_s"],
            "recorded_physics_dt_s": 0.005, "recorded_decimation": 4,
            "why": ("`p1_env_check._apply_common`이 setup을 만들고 **그 뒤** "
                    "`f3_smoke.build`가 sim.dt를 0.00125로, decimation을 1로 덮는다"),
            "cross_check": {"d450_hold": int(d450["hold"]), "d452_hold": int(d452["hold"]),
                            "implied_sim_dt_s": round(0.02 / int(d450["hold"]), 5)},
        },
    }
    out["_provenance"] = provenance(
        "scripts/{f3_logic,f3_smoke,f1_logic,f1_dodge,f3_env,f4_gf_control,f4_v3_plan,"
        "run_preflight}.py · reports/d45{0,2}/confirm_main.json",
        "[확실] 코드 상수와 실행 기록을 나란히 둔 표다. 새 측정이 아니다")
    return out


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, payload in (("d460_cluster_stats", cluster_stats()),
                          ("d460_run_conditions", run_conditions())):
        path = RESULTS / f"{name}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        print(f"wrote results/p0/{path.name} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
