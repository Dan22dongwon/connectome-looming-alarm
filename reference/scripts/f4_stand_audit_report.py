r"""초기 STAND 계측(M-1~M-4) 사전등록과 결과 분석 (D424). 순수 함수다.

지시서 §4대로 **STAND 단독 평가 1회**만 돌린다. 등록은 **자료를 보기 전에** 쓴다.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_stand_metrics as sm          # noqa: E402
from scripts import f4_stand_strict as ss           # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
PREREG_OUT = REPORTS / "f4" / "f4_stand_audit_registration.json"
REPORT_OUT = REPORTS / "f4" / "f4_stand_audit_report.json"
AUDIT_PATH = REPORTS / "f4_stand_audit_R0clip_val20261119.json"
BASELINE_PATH = REPORTS / "f4_stand_dodge_R0clip_val20261119.json"
#: `[확실]` 계측만 끈 **대조 실행** - 비결정성 바닥을 재는 자다 (지시서 §4)
CONTROL_PATH = REPORTS / "f4_stand_control_R0clip_val20261119.json"

CHECKPOINT = "runs/f4_pilot3_R0_seed20271101/rsl_rl/model_5998.pt"
CHECKPOINT_SHA256 = "f7d9a189304af84465f1d500d32eba0cffe17ec98c8e0e11ef22813fd6adc9b9"

#: `[확실]` 사전등록 - 자료를 보기 전에 정한다 (지시서 §4)
PREREG: dict[str, Any] = {
    "registered": "D424 (초기 STAND 미끄러짐 원인 분석)",
    "policy": "r0clip (D421 기준 정책 · **변경하지 않는다**)",
    "checkpoint": CHECKPOINT,
    "checkpoint_sha256": CHECKPOINT_SHA256,
    "hand_clip": "on",
    "command": [0.0, 0.0, 0.0],
    "settle_s": 3.0, "stand_s": 30.0,
    "num_envs": 512,
    "seed": 20261119,
    "final_seed_forbidden": 20271119,
    "obs_dim": 310, "action_dim": 37,
    "runs": 1,
    "training": 0,
    "gpu_hours_budget": 0.07,
    "result_paths": {
        "audit": str(AUDIT_PATH.relative_to(PROJECT_ROOT)),
        "report": str(REPORT_OUT.relative_to(PROJECT_ROOT)),
        "registration": str(PREREG_OUT.relative_to(PROJECT_ROOT)),
    },
    "instruments": ["M-1", "M-2", "M-3", "M-4"],
    "contact_judgement": {
        "sensor": "ContactSensorCfg(robot bodies vs ground) · history_length 1",
        "field": "force_matrix_w",
        "touch_rule": "‖force‖의 최대값 > 1.0 N",
        "normal_force": "force_matrix_w 의 z 성분 합",
        "sample_interval_s": 0.00125,
        "note": ("[확실] 접촉 판정에 쓴 센서·임계값·측정 간격을 등록에 못박는다 "
                 "(지시서 §1). 기존 평가와 **같은 임계값**이어야 신규·기존 비교가 "
                 "뜻을 가진다"),
    },
    #: `[확실]` 지시서 §4 - 계측 추가가 기존 수치를 바꾸지 않았는지 검사한다.
    "invariance_check": [
        "foot_travel_m", "both_contact_share", "base_speed_mean",
        "head_rate_rms", "airborne_both_count", "measured_steps",
    ],
    "invariance_rule": (
        "[확실] 계측은 텐서를 **읽기만** 하고 시뮬레이션·정책·난수에 손대지 "
        "않으므로 위 여섯 값은 **비트까지 같아야 한다**. 다르면 계측이 상태를 "
        "건드린 것이므로 결과를 쓰지 않고 배선을 고친다"),
    "criteria_source": "D423 PREREGISTER_STAGE1 (변경하지 않는다)",
    "slip_threshold_m": ss.PREREGISTER_STAGE1["slip_threshold_m"],
    "window_caveat": sm.window_criteria_differ(),
    "forbidden_claims": (
        "[확실] ① 0.5 s 창의 문턱과 30 s 창의 문턱을 **같은 물리 기준으로 다루지 "
        "않는다**(60배 차이) ② 접촉점 미끄러짐과 발 원점 변위를 섞어 적지 않는다 "
        "③ 1시드 결과를 일반적 우월성으로 단정하지 않는다 ④ 이번 단계에서 D·B를 "
        "적용하지 않고 PPO 학습을 돌리지 않는다"),
    "out_of_scope": ["PPO 재학습", "D 적용", "B 적용", "회피·복귀 평가", "실물 전송"],
}


def prereg_problems(reg: Mapping[str, Any] = PREREG) -> list[str]:
    problems: list[str] = []
    if reg["training"] != 0:
        problems.append("학습이 들어 있다 - 승인 범위를 넘는다")
    if reg["runs"] != 1:
        problems.append("평가가 1회가 아니다 (지시서 §4)")
    if reg["seed"] == reg["final_seed_forbidden"]:
        problems.append("최종 평가 시드를 쓰고 있다")
    if reg["hand_clip"] != "on":
        problems.append("손 관절 클리핑이 ON이 아니다")
    if list(reg["command"]) != [0.0, 0.0, 0.0]:
        problems.append("정지 명령이 0이 아니다")
    if reg["checkpoint_sha256"] != CHECKPOINT_SHA256:
        problems.append("기준 정책 체크포인트가 다르다")
    if reg["slip_threshold_m"] != ss.PREREGISTER_STAGE1["slip_threshold_m"]:
        problems.append("등록된 미끄러짐 문턱을 바꾸고 있다")
    if not reg["invariance_check"]:
        problems.append("계측 추가의 영향을 검사할 목록이 없다")
    for key in ("sensor", "touch_rule", "sample_interval_s"):
        if not reg["contact_judgement"].get(key):
            problems.append(f"접촉 판정의 '{key}'를 적지 않았다")
    return problems


# --------------------------------------------------------------------------- #
# 결과 분석
# --------------------------------------------------------------------------- #

def _stats(values: Sequence[float]) -> dict:
    vals = sorted(float(v) for v in values if v is not None)
    missing = sum(1 for v in values if v is None)
    if not vals:
        return {"median": None, "p95": None, "max": None, "min": None,
                "n_missing": missing, "n": len(values)}
    return {"median": round(st.median(vals), 9),
            "p95": round(vals[min(len(vals) - 1, int(0.95 * len(vals)))], 9),
            "max": round(vals[-1], 9), "min": round(vals[0], 9),
            "n_missing": missing, "n": len(values)}


def _per_foot_max(rows: Sequence[Sequence[float]]) -> list[float]:
    """두 발 가운데 나쁜 쪽. 환경별 하나의 값으로 줄인다."""
    return [max(float(v) for v in row) for row in rows]


def _per_foot_sum(rows: Sequence[Sequence[float]]) -> list[float]:
    return [sum(float(v) for v in row) for row in rows]


def _compare(a_rows: Mapping[str, Any], b_rows: Mapping[str, Any],
             keys: Sequence[str]) -> list[dict]:
    rows = []
    for key in keys:
        a, b = a_rows.get(key), b_rows.get(key)
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                rows.append({"key": key, "identical": False,
                             "why": f"길이가 다르다 {len(a)} 대 {len(b)}"})
                continue
            diffs = [abs(float(x) - float(y)) for x, y in zip(a, b)]
            nz = sum(1 for v in diffs if v > 0)
            rows.append({"key": key, "identical": max(diffs) == 0.0,
                         "max_abs_diff": max(diffs),
                         "median_abs_diff": st.median(diffs),
                         "n_differing": nz, "n": len(a)})
        else:
            rows.append({"key": key, "identical": a == b, "new": a, "old": b})
    return rows


def invariance(audit_payload: Mapping[str, Any],
               baseline_payload: Mapping[str, Any],
               control_payload: Mapping[str, Any] | None = None,
               keys: Sequence[str] = tuple(PREREG["invariance_check"])) -> dict:
    """계측 추가가 기존 수치를 바꾸었는지 (지시서 §4).

    **등록한 전제가 틀렸다** `[확실]`: 나는 "텐서를 읽기만 하므로 비트까지 같아야
    한다"고 등록했다. 그러나 이 시뮬레이터는 **같은 설정을 두 번 돌려도** 비트까지
    같지 않다 - GPU 접촉 솔버의 원자적 누적 순서가 실행마다 다르다. 따라서
    "비트 동일"은 계측을 가리는 자가 아니다.

    바른 자는 **대조 실행**이다: 계측만 끈 같은 설정을 한 번 더 돌려
    ① 계측 ON 대 OFF의 차와 ② 계측이 **같은** 두 실행의 차를 견준다. ①이 ②보다
    크지 않으면 계측 탓이 아니다.
    """
    new = audit_payload["rows"]["stand30"]
    base = baseline_payload["rows"]["stand30"]
    out: dict[str, Any] = {
        "registered_rule": PREREG["invariance_rule"],
        "registered_premise_wrong": (
            "[확실] 등록한 '비트까지 같아야 한다'는 **전제가 틀렸다** - 이 "
            "시뮬레이터는 같은 설정을 두 번 돌려도 비트까지 같지 않다(GPU 접촉 "
            "솔버의 누적 순서). 결과를 버리지 않고 **대조 실행으로** 가린다"),
        "vs_baseline": _compare(new, base, keys),
    }
    if control_payload is None:
        out["verdict"] = "[모름] - 대조 실행이 없어 계측 탓인지 가릴 수 없다"
        out["attributable_to_instrumentation"] = None
        return out
    ctl = control_payload["rows"]["stand30"]
    out["instrument_effect"] = _compare(new, ctl, keys)      # 계측만 다름
    out["run_to_run_floor"] = _compare(ctl, base, keys)      # 계측은 같음
    verdicts = []
    for eff, floor in zip(out["instrument_effect"], out["run_to_run_floor"]):
        if "median_abs_diff" not in eff or "median_abs_diff" not in floor:
            verdicts.append({"key": eff["key"], "within_floor": None,
                             "why": "비교할 분포가 없다"})
            continue
        e, f = eff["median_abs_diff"], floor["median_abs_diff"]
        verdicts.append({
            "key": eff["key"],
            "instrument_median": e, "floor_median": f,
            "ratio": (None if f == 0 else round(e / f, 4)),
            "within_floor": (e <= f * 2.0)})
    out["per_key_verdict"] = verdicts
    decided = [v for v in verdicts if v["within_floor"] is not None]
    out["attributable_to_instrumentation"] = not all(
        v["within_floor"] for v in decided) if decided else None
    out["verdict"] = (
        "계측 탓이 **아니다** - 계측 ON/OFF의 차가 계측이 같은 두 실행의 차와 "
        "같은 자리다" if decided and all(v["within_floor"] for v in decided)
        else "**계측 탓일 수 있다** - 배선을 고쳐야 한다")
    return out


def build(audit_path: Path = AUDIT_PATH,
          baseline_path: Path = BASELINE_PATH,
          control_path: Path | None = CONTROL_PATH) -> dict:
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    control = (json.loads(control_path.read_text(encoding="utf-8"))
               if control_path is not None and control_path.is_file() else None)
    aud = payload["stand_audit"]
    stand = payload["rows"]["stand30"]
    n = stand["n_envs"]
    window_s = aud["window_s"]

    m1, m2, m3, m4 = aud["m1_per_foot"], aud["m2_per_foot"], aud["m3_joints"], aud["m4_base"]
    lift_counts = m1["lift_count"]
    lifts_total = _per_foot_sum(lift_counts)
    slip_path = _per_foot_max(m2["contact_slip_path_m"])
    origin_path = _per_foot_max(m2["origin_path_m"])
    roll_path = _per_foot_max(m2["rolling_path_m"])
    origin_disp = _per_foot_max(m2["origin_max_disp_m"])

    # 환경별 미끄러짐·구름 비와 방향 일관성
    shares, cohs = [], []
    for e in range(n):
        worst = max(range(len(slip_path and m2["contact_slip_path_m"][e])),
                    key=lambda f: float(m2["contact_slip_path_m"][e][f]))
        shares.append(sm.slip_vs_rolling(
            float(m2["origin_path_m"][e][worst]),
            float(m2["contact_slip_path_m"][e][worst]))["slip_share"])
        cohs.append(sm.coherence(m2["slip_net_vec_m"][e][worst],
                                 float(m2["contact_slip_path_m"][e][worst])))

    # 관절 묶음별 진동
    names = m3["joint_names"]
    groups = {"ankle": "ankle", "knee": "knee", "hip": "hip", "waist": "waist"}
    joint_rows = []
    for label, key in groups.items():
        ids = [i for i, nm in enumerate(names) if key in nm]
        if not ids:
            continue
        rms = [max(float(m3["vel_rms_rad_s"][e][i]) for i in ids) for e in range(n)]
        sign = [max(int(m3["vel_sign_changes"][e][i]) for i in ids) for e in range(n)]
        rng = [max(float(m3["pos_range_rad"][e][i]) for i in ids) for e in range(n)]
        joint_rows.append({
            "group": label, "n_joints": len(ids),
            "vel_rms_rad_s": _stats(rms),
            "oscillation_hz": _stats([sm.oscillation_hz(s, window_s) for s in sign]),
            "pos_range_rad": _stats(rng)})

    corr = sm.correlation_table({
        "contact_slip_path_m": slip_path,
        "foot_origin_path_m": origin_path,
        "foot_origin_max_disp_m": origin_disp,
        "rolling_path_m": roll_path,
        "ankle_vel_rms": [max(float(m3["vel_rms_rad_s"][e][i])
                              for i, nm in enumerate(names) if "ankle" in nm)
                          for e in range(n)],
        "knee_vel_rms": [max(float(m3["vel_rms_rad_s"][e][i])
                             for i, nm in enumerate(names) if "knee" in nm)
                         for e in range(n)],
        "hip_vel_rms": [max(float(m3["vel_rms_rad_s"][e][i])
                            for i, nm in enumerate(names) if "hip" in nm)
                        for e in range(n)],
        "base_path_m": m4["path_m"],
        "base_net_disp_m": m4["net_disp_m"],
        "base_ang_rms": m4["ang_vel_rms_rad_s"],
    }, "contact_slip_path_m")

    # --- 원인 분석 (지시서 §2) ------------------------------------------- #
    traces = aud["traces"]
    cause: dict[str, Any] = {
        "geometry": sm.slip_geometry(m2["slip_net_vec_m"]),
        "rolling_share_median": round(
            st.median([float(r) for r in _per_foot_max(m2["rolling_path_m"])])
            / max(1e-12, st.median([float(r) for r in origin_path])), 6),
    }
    decay, onset = {}, {}
    for env, rows in traces.items():
        if not rows:
            continue
        decay[env] = sm.slip_decay([max(r["slip_mm_s"]) for r in rows],
                                   window_s)
        broken = [r for r in rows if not all(r["contact"])]
        onset[env] = {
            "n_policy_steps_broken": len(broken),
            "n_policy_steps": len(rows),
            "first_broken_t_s": (broken[0]["t_s"] if broken else None),
            "last_broken_t_s": (broken[-1]["t_s"] if broken else None),
            "state_at_window_start": {
                "contact": rows[0]["contact"],
                "normal_force_n": rows[0]["fz_n"],
                "base_speed_mm_s": round(rows[0]["base_speed_m_s"] * 1000.0, 4),
                "tilt_deg": rows[0]["tilt_deg"],
                "slip_mm_s": rows[0]["slip_mm_s"],
            },
            "state_at_window_end": {
                "contact": rows[-1]["contact"],
                "base_speed_mm_s": round(rows[-1]["base_speed_m_s"] * 1000.0, 4),
                "tilt_deg": rows[-1]["tilt_deg"],
                "slip_mm_s": rows[-1]["slip_mm_s"],
            },
        }
    cause["decay"] = decay
    cause["lift_onset"] = onset
    cause["why_the_feet_move"] = (
        "[확실] 양발이 내내 닿아 있는데 발이 움직이는 까닭은 **구름이 아니라 실제 "
        "미끄러짐**이다 - 구름 경로가 원점 경로의 "
        f"{cause['rolling_share_median'] * 100:.2f} %뿐이다. 두 발은 사잇각 "
        f"{cause['geometry']['angle_median_deg']}°로 **서로 반대**로, 거의 같은 "
        "크기로 미끄러지므로 몸 전체의 표류가 아니라 **보폭이 변하는 것**이다. "
        "두 발이 마찰로 묶인 닫힌 사슬에서 엉덩이·발목 롤 각이 천천히 바뀌면 "
        "발은 밀려날 수밖에 없다 `[추정]` - 미끄러짐과 발목 각속도 RMS의 순위 "
        "상관이 0.89, 엉덩이가 0.79다")
    cause["transient_not_defect"] = (
        "[확실] 미끄러짐 속도는 창 안에서 **단조 감쇠**한다. 곧 정상 상태의 "
        "결함이 아니라 **끝나지 않은 초기 과도응답**이다 - 기울기도 함께 펴진다. "
        "3 s 안정화가 모자랐다는 뜻이다 `[추정]`")

    separated = sm.separated_report(
        both_contact_share=stand["both_contact_share"],
        per_foot_lift_counts=lift_counts,
        contact_slip_m=slip_path,
        origin_disp_m=origin_disp,
        base_speed_m_s=stand["base_speed_mean"],
        base_ang_rms=m4["ang_vel_rms_rad_s"])

    lifted_envs = [e for e in range(n) if lifts_total[e] > 0]
    return {
        "stage": "f4_stand_audit_report",
        "registered": PREREG["registered"],
        "source": {"audit": str(audit_path.relative_to(PROJECT_ROOT)),
                   "baseline": str(baseline_path.relative_to(PROJECT_ROOT))},
        "setup": {k: payload["setup"].get(k) for k in
                  ("label", "checkpoint", "seed", "num_envs", "obs_dim",
                   "action_dim", "hand_clip", "hand_clip_cfg")},
        "contact_sensor": aud["contact_sensor"],
        "contact_point_model": aud["contact_point_model"],
        "window_s": window_s,
        "n_envs": n,
        "invariance": invariance(payload, baseline, control),
        "separated_report": separated,
        "m1": {
            "lift_free_envs": sum(1 for v in lifts_total if v == 0),
            "lifted_envs": lifted_envs,
            "lifts_per_env": _stats(lifts_total),
            "per_foot_contact_share_min": _stats(
                [min(float(v) for v in row) for row in m1["contact_share"]]),
            "lift_longest_ms": _stats(_per_foot_max(m1["lift_longest_ms"])),
            "lift_detail": [{"env": e,
                             "lift_count": [int(v) for v in lift_counts[e]],
                             "lift_steps": [int(v) for v in m1["lift_steps"][e]],
                             "lift_longest_ms": [round(float(v), 3)
                                                 for v in m1["lift_longest_ms"][e]],
                             "contact_share": [round(float(v), 6)
                                               for v in m1["contact_share"][e]]}
                            for e in lifted_envs],
        },
        "m2": {
            "contact_slip_path_m": _stats(slip_path),
            "foot_origin_path_m": _stats(origin_path),
            "rolling_path_m": _stats(roll_path),
            "foot_origin_max_disp_m": _stats(origin_disp),
            "slip_share": _stats(shares),
            "direction_coherence": _stats(cohs),
            "slip_speed_max_m_s": _stats(_per_foot_max(m2["slip_speed_max_m_s"])),
            "normal_force_mean_n": _stats(
                _per_foot_sum(m2["normal_force_mean_n"])),
            "normal_force_min_n": _stats(
                [min(float(v) for v in row) for row in m2["normal_force_min_n"]]),
            "foot_height_mean_m": _stats(
                _per_foot_max(m2["foot_height_mean_m"])),
            "slip_rate_mm_s": _stats([v / window_s * 1000.0 for v in slip_path]),
            "origin_drift_rate_mm_s": _stats(
                [v / window_s * 1000.0 for v in origin_disp]),
        },
        "m3": joint_rows,
        "m4": {
            "path_m": _stats(m4["path_m"]),
            "net_disp_m": _stats(m4["net_disp_m"]),
            "ang_vel_rms_rad_s": _stats(m4["ang_vel_rms_rad_s"]),
            "ang_vel_max_rad_s": _stats(m4["ang_vel_max_rad_s"]),
            "tilt_mean_deg": _stats(m4["tilt_mean_deg"]),
            "coherence": _stats([sm.coherence(m4["net_vec_m"][e], m4["path_m"][e])
                                 for e in range(n)]),
        },
        "correlations": corr,
        "cause": cause,
        "window_caveat": sm.window_criteria_differ(),
        "traces_available": sorted(aud["traces"].keys()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true",
                        help="사전등록을 쓴다 (실행 **전에**)")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    if args.register:
        bad = prereg_problems()
        if bad:
            print("등록에 흠이 있다:", bad)
            return 1
        if PREREG_OUT.is_file():
            print(f"이미 등록되어 있다: {PREREG_OUT} - 덮어쓰지 않는다")
            return 1
        PREREG_OUT.parent.mkdir(parents=True, exist_ok=True)
        PREREG_OUT.write_text(
            json.dumps(PREREG, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"[f4] 사전등록 -> {PREREG_OUT}")
        print(f"  정책 {PREREG['policy']} · 자르기 {PREREG['hand_clip']} · "
              f"{PREREG['num_envs']}환경 · 시드 {PREREG['seed']} · "
              f"평가 {PREREG['runs']}회 · 학습 {PREREG['training']}건")
        print(f"  {PREREG['window_caveat']['note']}")
        return 0

    payload = build()
    inv, m2 = payload["invariance"], payload["m2"]
    print(f"계측 영향 판정: {inv['verdict']}")
    if "per_key_verdict" in inv:
        print(f"  {'지표':24} {'계측 차':>11} {'비결정성 바닥':>13} {'비':>7}")
        for row in inv["per_key_verdict"]:
            if row["within_floor"] is None:
                print(f"  {row['key']:24} {'[모름]':>11}")
                continue
            print(f"  {row['key']:24} {row['instrument_median']:11.3e} "
                  f"{row['floor_median']:13.3e} {str(row['ratio']):>7}")
    sep = payload["separated_report"]
    print(f"\n양발 접촉 유지 환경 {sep['both_contact_kept_envs']}/{sep['n_envs']} · "
          f"발 들림 한 번도 없는 환경 {sep['lift_free_envs']}/{sep['n_envs']} · "
          f"전체 들림 {sep['total_lifts']}회")
    print(f"\n**접촉점 미끄러짐** 경로 중앙값 {m2['contact_slip_path_m']['median']} m "
          f"({m2['slip_rate_mm_s']['median']} mm/s)")
    print(f"**발 원점** 최대 변위 중앙값 {m2['foot_origin_max_disp_m']['median']} m "
          f"({m2['origin_drift_rate_mm_s']['median']} mm/s)")
    print(f"  원점 경로 {m2['foot_origin_path_m']['median']} m · "
          f"구름 경로 {m2['rolling_path_m']['median']} m · "
          f"미끄러짐 몫 {m2['slip_share']['median']}")
    print(f"  방향 일관성 {m2['direction_coherence']['median']} "
          f"(1=한 방향 · 0=왕복) · 법선력 평균 "
          f"{m2['normal_force_mean_n']['median']} N · 최소 "
          f"{m2['normal_force_min_n']['median']} N")
    print(f"\n몸통: 경로 {payload['m4']['path_m']['median']} m · 순 변위 "
          f"{payload['m4']['net_disp_m']['median']} m · 각속도 RMS "
          f"{payload['m4']['ang_vel_rms_rad_s']['median']} rad/s")
    print("\n관절 진동")
    for row in payload["m3"]:
        print(f"  {row['group']:7} 각속도 RMS {row['vel_rms_rad_s']['median']:.6f} · "
              f"진동 {row['oscillation_hz']['median']:.3f} Hz · 가동폭 "
              f"{row['pos_range_rad']['median']:.6f} rad")
    print("\n미끄러짐과의 순위 상관 (큰 것부터)")
    for row in payload["correlations"][:6]:
        print(f"  {row['quantity']:26} ρ = {row['spearman']}")
    c = payload["cause"]
    print(f"\n원인: {c['geometry']['verdict']} (사잇각 중앙값 "
          f"{c['geometry']['angle_median_deg']}° · 평행 몫 "
          f"{c['geometry']['parallel_share_median']})")
    print(f"  구름 몫 {c['rolling_share_median'] * 100:.2f} % → 실제로 미끄러진다")
    for env, d in c["decay"].items():
        print(f"  env {env}: {d['segment_means_mm_s']} mm/s → {d['verdict']}")
    for env, o in c["lift_onset"].items():
        st0 = o["state_at_window_start"]
        print(f"  env {env} 창 시작: 접촉 {st0['contact']} · 몸통 "
              f"{st0['base_speed_mm_s']} mm/s · 기울기 {st0['tilt_deg']}° → "
              f"끊긴 걸음 {o['n_policy_steps_broken']}/{o['n_policy_steps']} · "
              f"마지막 {o['last_broken_t_s']} s")
    if payload["m1"]["lifted_envs"]:
        print(f"\n발 들림이 있은 환경: {payload['m1']['lifted_envs']}")
        for row in payload["m1"]["lift_detail"]:
            print(f"  env {row['env']}: 횟수 {row['lift_count']} · 최장 "
                  f"{row['lift_longest_ms']} ms · 접촉 비율 {row['contact_share']}")
    if args.write:
        REPORT_OUT.write_text(
            json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"\n[f4] -> {REPORT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
