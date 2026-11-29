r"""E-3 초기 자세 보정의 사전등록·자세 만들기·결과 분석 (D426). 순수 함수다.

    python scripts/f4_init_pose_report.py --register      # 자료를 보기 **전에**
    python scripts/f4_init_pose_report.py --make-pose     # base 실행 뒤, CPU 검증
    python scripts/f4_init_pose_report.py --write         # 세 팔을 본 뒤

`--make-pose`가 **CPU 사전검증**이다(지시서 3절) - 하나라도 걸리면 자세 파일을
쓰지 않으므로 GPU 실행이 시작되지 못한다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_init_pose as ip                  # noqa: E402
from scripts import f4_stand_e1 as e1                   # noqa: E402
from scripts import f4_stand_e1_report as e1rep         # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
PREREG_OUT = REPORTS / "f4" / "f4_init_pose_registration.json"
PRECHECK_OUT = REPORTS / "f4" / "f4_init_pose_precheck.json"
POSE_OUT = REPORTS / "f4" / "f4_init_pose_single.json"
PER_ENV_OUT = REPORTS / "f4_init_pose_per_env.json"
REPORT_OUT = REPORTS / "f4" / "f4_init_pose_report.json"
LIMITS_PATH = REPORTS / "f4" / "f4_joint_limits.json"

#: `[확실]` 세 팔의 측정 파일. `base`는 스냅샷을 뜨는 실행이자 기준선이다.
ARM_PATHS = {
    "base": REPORTS / "f4_e3_base_R0clip_val20261119.json",
    "restore": REPORTS / "f4_e3_restore_R0clip_val20261119.json",
    "pose1": REPORTS / "f4_e3_pose1_R0clip_val20261119.json",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def limits() -> list[dict]:
    return _load(LIMITS_PATH)["joints"]


# --------------------------------------------------------------------------- #
# 자세 만들기 + CPU 사전검증
# --------------------------------------------------------------------------- #

def make_pose(base_path: Path = ARM_PATHS["base"]) -> dict:
    """`base` 실행의 60초 관측 자세에서 **단일 자세**와 **환경별 복원**을 만든다."""
    payload = _load(base_path)
    block = (payload.get("stand_snapshot") or {})
    snap = block.get("end")
    if not snap:
        raise SystemExit(f"{base_path}에 관찰 끝 스냅샷이 없다 - "
                         "--stand_snapshot으로 돌렸는가")
    gates: dict[str, Any] = {
        "stage": "f4_init_pose_precheck",
        "registered": "D426 §3 (CPU 사전검증 - 통과하지 못하면 GPU를 쓰지 않는다)",
        "source": str(base_path.relative_to(PROJECT_ROOT)),
        "pose_name": ip.POSE_NAME,
        "pose_caveat": ip.POSE_CAVEAT,
        "snapshot_t_s": snap.get("t_s"),
        "snapshot_problems": ip.snapshot_problems(snap),
    }
    if gates["snapshot_problems"]:
        gates["verdict"] = "실패 - 스냅샷이 불완전하다"
        return {"gates": gates, "pose": None, "snapshot": snap}
    rows = limits()
    medoid = ip.medoid_env(snap)
    raw_pose = ip.pose_from_env(snap, medoid["env"])
    clamped = ip.clamp_pose(raw_pose, rows)
    pose = clamped["pose"]
    gates["medoid"] = medoid
    gates["amendment"] = dict(ip.GATE_AMENDMENT)
    gates["clamped"] = clamped["clamped"]
    # D408의 교훈 - 고친 관문을 **기준선에 먼저** 돌린다
    gates["gate_on_baseline"] = ip.gate_on_baseline(snap, rows)
    gates["amendment_b"] = dict(ip.GATE_AMENDMENT_B)
    gates["pose_problems"] = ip.pose_problems(pose, rows, snap, medoid["env"])
    gates["restore_gate"] = ip.restore_gate(snap, rows)
    gates["restore_problems"] = gates["restore_gate"]["blocking"]
    post = block.get("post_reset")
    gates["reset_kick"] = (None if not post else ip.kick_summary(post))
    setup = payload.get("setup") or {}
    gates["condition_problems"] = ip.condition_problems(
        episode_length_s=float(setup.get("episode_length_s_effective") or 0.0),
        total_s=float((payload.get("stand_e1") or {}).get("total_s") or 0.0),
        hand_clip=str(setup.get("hand_clip")),
        checkpoint_sha256=str(setup.get("checkpoint_sha256")),
        seed=int(setup.get("seed") or 0))
    gates["cpu_gates"] = list(ip.PREREG["cpu_gates"])
    blocking = (gates["pose_problems"] + gates["condition_problems"]
                + gates["snapshot_problems"])
    # 기준선 판정은 **복원 관문**으로 본다 (D426-B) - 측정된 상태를 묻는 자다
    gates["gate_on_baseline"] = {
        **gates["gate_on_baseline"],
        "by_restore_gate": {
            "usable": gates["restore_gate"]["usable"],
            "n_clamped": gates["restore_gate"]["n_clamped"],
            "clamp_max_rad": gates["restore_gate"]["clamp_max_rad"],
            "n_fast": gates["restore_gate"]["n_fast"],
            "fast_share": gates["restore_gate"]["fast_share"],
        },
    }
    if not gates["restore_gate"]["usable"]:
        blocking = blocking + ["복원 관문이 기준선을 막는다 - "
                               + "; ".join(gates["restore_gate"]["blocking"][:3])]
    gates["passed"] = not blocking
    gates["verdict"] = (
        "통과 - 단일 자세와 환경별 복원을 쓴다" if not blocking else
        "실패 - 자세 파일을 쓰지 않는다 (GPU 실행이 시작되지 못한다)")
    gates["restore_note"] = (
        "[확실] `restore_problems`는 **환경별 복원 팔**에만 거는 관문이다 - "
        "비어 있지 않으면 그 팔을 돌리지 않는다"
        if gates["restore_problems"] else
        "[확실] 환경 전부가 한계·관통·속도 관문을 지난다")
    return {"gates": gates, "pose": pose, "snapshot": snap, "medoid": medoid}


# --------------------------------------------------------------------------- #
# 결과 분석
# --------------------------------------------------------------------------- #

def arm_row(payload: Mapping[str, Any]) -> dict:
    """한 팔의 측정에서 비교에 쓸 숫자만 뽑는다."""
    report = e1rep.build(payload)
    w1, w3 = report["windows"]["W1"], report["windows"].get("W3") or {}
    geometry = w1["pair_geometry"]
    rows = (payload.get("rows") or {}).get("stand60") or {}
    fell = rows.get("fell") or []
    post = ((payload.get("stand_snapshot") or {}).get("post_reset"))
    kick = (ip.kick_summary(post) if post else None)
    raw_w1 = ((payload.get("stand_e1") or {}).get("windows") or [None])[0]
    step_ms = 1000.0 * float((payload.get("setup") or {}).get("physics_dt_s") or 0.0)
    lifts = (None if not raw_w1 else ip.lift_profile(raw_w1["per_foot"], step_ms))
    return {
        "row": {
            "w1_foot_disp_median_m": w1["foot_origin_max_disp_m"]["median"],
            "w1_foot_disp_p95_m": w1["foot_origin_max_disp_m"]["p95"],
            "w1_lift_events": w1["lift_total"],
            "w1_lifted_envs": (None if lifts is None else lifts["lifted_envs"]),
            "w1_lift_longest_ms_median_lifted": (
                None if lifts is None or lifts["longest_ms_among_lifted"] is None
                else lifts["longest_ms_among_lifted"]["median"]),
            "w1_both_contact_share_median": (w1.get("both_contact_share") or {}).get(
                "median"),
            "w1_base_speed_median_m_s": w1["base_speed_mean_m_s"]["median"],
            "w1_base_ang_vel_rms_median_rad_s": w1["base_ang_vel_rms_rad_s"]["median"],
            "falls": sum(1 for v in fell if v),
            "w1_lift_free_share": w1["lift_free_share"],
            "w1_width_change_m": geometry.get("width_change_m", {}).get("median"),
            "w1_both_contact_full_envs": w1["both_contact_full_envs"],
            "fall_rate": (None if not fell
                          else round(sum(1 for v in fell if v) / len(fell), 6)),
            "kick_lin_median_m_s": (None if kick is None
                                    else kick["lin_speed_m_s"]["median"]),
            "w3_foot_disp_median_m": w3.get("foot_origin_max_disp_m", {}).get(
                "median"),
            "n_envs": w1["n_envs"],
        },
        "report": report,
        "kick": kick,
        "lifts": lifts,
        "init_pose": (payload.get("setup") or {}).get("init_pose"),
        "episode": report["episode"],
    }


def build(paths: Mapping[str, Path] = ARM_PATHS) -> dict:
    arms, reports = {}, {}
    for arm, path in paths.items():
        if not Path(path).is_file():
            continue
        block = arm_row(_load(Path(path)))
        arms[arm] = block["row"]
        reports[arm] = block
    if "base" not in arms:
        raise SystemExit("기준선(base) 측정 파일이 없다")
    comparison = ip.compare_arms(arms)
    decomposition = ip.decompose(
        {arm: arms.get(arm, {}).get("w1_foot_disp_median_m") for arm in
         ("base", "pose1", "restore")})

    # 킥과 W1 결과의 상관 - 초기 과도에서 킥이 설명하는 몫
    correlations = {}
    for arm, block in reports.items():
        post = ((_load(Path(paths[arm])).get("stand_snapshot") or {})
                .get("post_reset"))
        if not post:
            continue
        payload = _load(Path(paths[arm]))
        window = ((payload.get("stand_e1") or {}).get("windows") or [None])[0]
        if not window:
            continue
        mode = ((payload.get("setup") or {}).get("init_pose") or {}).get("mode")
        if mode == "per_env":
            # 복원 팔의 '킥'은 리셋 킥이 아니라 **되쓴 60 s 몸통 속도**(~1e-4 m/s)다
            correlations[arm] = {
                "spearman": None, "applicable": False,
                "verdict": ("[확실] 해당 없음 - 복원이 리셋 킥을 60 s 몸통 속도로 "
                            "덮어썼으므로 '킥'이 아니다"),
            }
            continue
        disp = [max(float(v) for v in row)
                for row in window["per_foot"]["origin_max_disp_m"]]
        kick = [sum(float(c) ** 2 for c in r["lin_vel"]) ** 0.5
                for r in post["root"]]
        correlations[arm] = ip.kick_correlation(kick, disp)

    # 지시서 4 - 환경별 복원이 일관되게 되었는가
    fidelity = None
    if "restore" in reports and PER_ENV_OUT.is_file():
        target = _load(PER_ENV_OUT)["snapshot"]
        restore_payload = _load(Path(paths["restore"]))
        post = (restore_payload.get("stand_snapshot") or {}).get("post_reset")
        raw_w1 = ((restore_payload.get("stand_e1") or {}).get("windows")
                  or [None])[0]
        fidelity = ip.restore_fidelity(
            target, post,
            w1_foot_xy_start=(None if not raw_w1
                              else raw_w1["per_foot"]["xy_start_m"]))
        fidelity["readback_at_run"] = (restore_payload.get("stand_snapshot")
                                       or {}).get("restore")
        fidelity["source"] = {
            "target": str(PER_ENV_OUT.relative_to(PROJECT_ROOT)),
            "post": str(Path(paths["restore"]).relative_to(PROJECT_ROOT))}
    hypothesis = ip.hypothesis_verdict(comparison, fidelity)

    claim = comparison["arms"].get("pose1", {}).get("verdict", "")
    return {
        "stage": "f4_init_pose",
        "registered": "D426 (초기 자세 보정 E-3)",
        "pose_name": ip.POSE_NAME,
        "pose_caveat": ip.POSE_CAVEAT,
        "baseline_policy": "r0clip (D421 · 가중치·자산·정책 불변)",
        "checkpoint_sha256": ip.CHECKPOINT_SHA256,
        "arms": arms,
        "per_arm": {arm: {
            "windows": {wid: {
                "foot_origin_max_disp_m": w["foot_origin_max_disp_m"],
                "contact_slip_rate_mm_s": w["contact_slip_rate_mm_s"],
                "lift_free_share": w["lift_free_share"],
                "lift_total": w["lift_total"],
                "both_contact_full_envs": w["both_contact_full_envs"],
                "base_speed_mean_m_s": w["base_speed_mean_m_s"],
                "base_ang_vel_rms_rad_s": w["base_ang_vel_rms_rad_s"],
                "tilt_start_deg": w["tilt_start_deg"],
                "tilt_end_deg": w["tilt_end_deg"],
                "pair_geometry": w["pair_geometry"],
            } for wid, w in block["report"]["windows"].items()},
            "abc": block["report"]["abc"],
            "episode": block["episode"],
            "init_pose": block["init_pose"],
            "kick": block["kick"],
            "w1_lifts": block["lifts"],
        } for arm, block in reports.items()},
        "comparison": comparison,
        "restore_fidelity": fidelity,
        "hypothesis": hypothesis,
        "gpu_runs_after_analysis": 0,
        "decomposition": decomposition,
        "kick_correlation": correlations,
        "claim_guard": {"claim": claim,
                        "problems": ip.claim_problems(comparison, claim)},
        "thresholds": dict(e1.THRESHOLDS),
        "window_note": e1.WINDOW_NOTE,
        "training_runs": 0,
    }


# --------------------------------------------------------------------------- #
# D427 - pose1 사전등록 (`single_reset`)
# --------------------------------------------------------------------------- #

D427_REG_OUT = REPORTS / "f4" / "f4_init_pose_d427_registration.json"
D427_POSE_OUT = REPORTS / "f4" / "f4_init_pose_single_reset.json"


def d427_registration() -> dict:
    """등록 + 실행 전 CPU 근거(두 합성의 관통 셈)."""
    bad = ip.d427_registration_problems()
    snap = _load(PER_ENV_OUT)["snapshot"]
    pose = _load(POSE_OUT)["pose"]
    base_post = _load(ARM_PATHS["base"])["stand_snapshot"]["post_reset"]
    yaws = [ip.yaw_of_pure_yaw_xyzw(r["quat"]) for r in base_post["root"]]
    census = {c: ip.penetration_census(snap, pose, yaws, c) for c in ("body", "world")}
    if census["world"]["envs_penetrating_over_tol"] or census["world"][
            "envs_rising_over_tol"]:
        bad.append("세계 z축 합성에서도 발이 파고들거나 뜬다 - 배선을 다시 본다")
    if not census["body"]["envs_penetrating_over_tol"]:
        bad.append("[예상과 다름] 몸체 z축 합성에서 관통이 없다 - 흠 ②를 다시 본다")
    rows = limits()
    pose_bad = ip.pose_problems(pose, rows, snap, int(pose["env"]))
    bad += pose_bad
    ref = [float(v) for v in snap["feet"][int(pose["env"])]["height_m"]]
    return {
        "registration": dict(ip.PREREG_D427),
        "cpu_evidence": {
            "yaw_draws_source": ("base 실행의 리셋 직후 사원수 - 기본 자세가 단위이므로 "
                                 "yaw만 있다. 같은 시드이므로 pose1도 같은 값을 뽑는다"),
            "penetration_census": census,
            "pose_problems": pose_bad,
            "foot_height_ref_m": ref,
        },
        "problems": bad,
        "passed": not bad,
    }


D427_REPORT_OUT = REPORTS / "f4" / "f4_init_pose_d427_report.json"


def _quartile_rates(kick: list[float], lifted: list[bool]) -> dict:
    order = sorted(range(len(kick)), key=lambda i: kick[i])
    q = len(order) // 4
    low, high = order[:q], order[-q:]
    return {"lowest_quarter_kick_lift_rate": round(sum(lifted[i] for i in low) / q, 6),
            "highest_quarter_kick_lift_rate": round(sum(lifted[i] for i in high) / q, 6),
            "n_per_quarter": q}


def d427_build() -> dict:
    """pose1 결과 + 실행 뒤 조건 대조 + 등록 판정 + 들림 원인 분리 (D427)."""
    payloads = {arm: _load(ARM_PATHS[arm]) for arm in ("base", "restore", "pose1")}
    blocks = {arm: arm_row(p) for arm, p in payloads.items()}
    arms = {arm: b["row"] for arm, b in blocks.items()}
    base_snap = payloads["base"]["stand_snapshot"]
    pose_snap = payloads["pose1"]["stand_snapshot"]

    # ---- 실행 뒤 조건 대조 ------------------------------------------------- #
    setup_diff = ip.setup_differences(payloads["base"]["setup"], payloads["pose1"]["setup"])
    draw = ip.same_draw_problems(base_snap["post_reset"], pose_snap["pre_write"])
    default_row = base_snap["post_reset"]["joint_pos"][0]
    offs = {}
    for key in ("default_joint_pos_env0", "action_offset_env0"):
        got = payloads["pose1"]["setup"].get(key)
        offs[key] = (None if got is None else
                     max(abs(float(a) - float(b)) for a, b in zip(got, default_row)))
    registered_offset_ok = all(v is not None and v <= 1e-6 for v in offs.values())
    # 등록한 대조는 **잘못 적었다** `[확실]`: base의 리셋 직후 관절각은 기본값이 아니라
    # **연한 한계로 자른** 기본값이다(`reset_joints_by_scale`가 soft limit으로 자른다,
    # events.py:1477). 기본값 0.0이 연한 한계 밖인 D412 결함 관절 넷
    # (`left/right_four/six`)만 ±0.092로 잘린다. 고친 대조: ① 오프셋 = 기본값,
    # ② 기본값과 base 리셋 각이 다른 관절은 그 넷뿐이고 차가 연한 한계 0.092다,
    # ③ pose1의 쓰기 전 관절 상태 = base의 리셋 직후 관절 상태(전 환경).
    names = list(payloads["pose1"]["setup"]["joint_names"])
    dflt = payloads["pose1"]["setup"]["default_joint_pos_env0"]
    offset = payloads["pose1"]["setup"]["action_offset_env0"]
    differing = [names[i] for i in range(len(names))
                 if abs(float(dflt[i]) - float(default_row[i])) > 1e-6]
    expected = {"left_four_joint", "left_six_joint", "right_four_joint",
                "right_six_joint"}
    pre_vs_base = max(abs(float(x) - float(y))
                      for r1, r2 in zip(pose_snap["pre_write"]["joint_pos"],
                                        base_snap["post_reset"]["joint_pos"])
                      for x, y in zip(r1, r2))
    corrected = {
        "offset_equals_default_max_abs": max(abs(float(a) - float(b))
                                             for a, b in zip(offset, dflt)),
        "default_vs_base_reset_differing_joints": differing,
        "differing_are_d412_defect_joints": set(differing) == expected,
        "differing_amount_rad": sorted({round(abs(float(dflt[names.index(n)])
                                                  - float(default_row[names.index(n)])),
                                              6) for n in differing}),
        "pre_write_joint_state_vs_base_post_reset_max_abs": pre_vs_base,
    }
    corrected["passed"] = bool(corrected["offset_equals_default_max_abs"] == 0.0
                               and corrected["differing_are_d412_defect_joints"]
                               and pre_vs_base == 0.0)
    offset_ok = corrected["passed"]
    post = pose_snap["post_reset"]
    heights = [h for r in post["feet"] for h in r["height_m"]]
    applied = {
        "joint_pos_env0": dict(zip(post["joint_names"], post["joint_pos"][0])),
        "root_z_m": sorted({round(float(r["pos"][2]), 6) for r in post["root"]}),
        "tilt_deg": {"min": min(r["tilt_deg"] for r in post["root"]),
                     "max": max(r["tilt_deg"] for r in post["root"])},
        "foot_height_m": {"min": min(heights), "max": max(heights)},
        "write_record": pose_snap.get("single_reset"),
        "last_action_max_abs": max(abs(float(v)) for row in (post.get("action") or [[None]])
                                   for v in row) if post.get("action") else None,
    }
    conditions = {
        "setup_differences": setup_diff,
        "reset_draw_problems": draw,
        "offset_vs_base_default_max_abs": offs,
        "registered_offset_check_passed": registered_offset_ok,
        "registered_offset_check_note": (
            "[확실] 등록한 대조(오프셋 = base 리셋 직후 관절각)는 **잘못 적었다** - 리셋은 "
            "기본값을 연한 한계로 자르므로 D412 결함 관절 넷에서 0.092 rad 다르다. 결과를 "
            "보고 문턱을 바꾼 것이 아니라 비교 대상을 바로잡았다. 등록한 대조의 실패도 "
            "그대로 남긴다"),
        "offset_check_corrected": corrected,
        "passed": not setup_diff and not draw and offset_ok,
    }

    # ---- 등록 판정 ---------------------------------------------------------- #
    abc = blocks["pose1"]["report"]["abc"]
    verdict = ip.d427_verdict(arms, abc["B"]["passed"])
    comparison = ip.compare_arms(arms)

    # ---- 들림 원인 분리 (등록 §lift_cause_plan) -------------------------- #
    w1 = {arm: (p.get("stand_e1") or {})["windows"][0]["per_foot"]
          for arm, p in payloads.items()}
    pre = pose_snap["pre_write"]["root"]
    kick = [math.sqrt(sum(float(v) ** 2 for v in r["lin_vel"])) for r in pre]
    kick_ang = [math.sqrt(sum(float(v) ** 2 for v in r["ang_vel"])) for r in pre]
    lifted = {arm: [sum(int(v) for v in row) > 0 for row in w["lift_count"]]
              for arm, w in w1.items()}
    disp = {arm: [max(float(v) for v in row) for row in w["origin_max_disp_m"]]
            for arm, w in w1.items()}
    causes = {
        "initial_impact": {
            "kick_vs_w1_disp_spearman": {
                arm: ip.kick_correlation(kick, disp[arm])["spearman"]
                for arm in ("base", "pose1")},
            "kick_vs_lifted_spearman": {
                arm: ip.kick_correlation(kick, [float(v) for v in lifted[arm]])["spearman"]
                for arm in ("base", "pose1")},
            "ang_kick_vs_lifted_spearman_pose1": ip.kick_correlation(
                kick_ang, [float(v) for v in lifted["pose1"]])["spearman"],
            "lift_rate_by_kick_quarter": {
                arm: _quartile_rates(kick, lifted[arm]) for arm in ("base", "pose1")},
            "note": ("[확실] pose1과 base의 킥은 **같은 값**이다(리셋 추첨 대조). restore는 "
                     "킥이 없다(60 s 속도 ~1e-4 m/s)"),
        },
        "contact_state": {
            "start_foot_height_m": applied["foot_height_m"],
            "base_start_foot_height_m": "0.0535 (19 mm 낙하)",
            "restore_start_foot_height_m": "60 s 값 그대로 (접촉)",
        },
        "policy_control": {
            arm: blocks[arm]["lifts"] for arm in ("base", "restore", "pose1")},
        "body_posture": {
            "pose1": "대표 자세 하나 (env 384) + 킥",
            "restore": "환경별 60 s 자세 + 킥 없음",
            "note": ("[확실] restore − pose1에는 '킥 없음'과 '환경별 맞춤'이 섞인다 - "
                     "킥 몫은 위의 킥 상관으로만 간접 추정한다"),
        },
    }
    return {
        "stage": "f4_init_pose_d427",
        "registered": "D427 (E-3 pose1 단독 진단)",
        "registration": "reports/f4/f4_init_pose_d427_registration.json",
        "applied_pose": applied,
        "conditions": conditions,
        "arms": arms,
        "windows": {arm: {wid: {k: w[k] for k in (
            "foot_origin_max_disp_m", "lift_free_share", "lift_total",
            "both_contact_share", "both_contact_full_envs", "contact_slip_rate_mm_s",
            "contact_slip_path_m", "base_speed_mean_m_s", "base_ang_vel_rms_rad_s",
            "tilt_start_deg", "tilt_end_deg", "pair_geometry") if k in w}
            for wid, w in b["report"]["windows"].items()}
            for arm, b in blocks.items()},
        "abc": {arm: b["report"]["abc"] for arm, b in blocks.items()},
        "comparison": comparison,
        "d427_verdict": verdict,
        "lift_causes": causes,
        "episode": {arm: b["episode"] for arm, b in blocks.items()},
        "dodge": "[모름] - 회피 즉시성·회피 뒤 복귀는 재지 않았다",
        "training_runs": 0,
    }


# --------------------------------------------------------------------------- #
# D428 - 리셋 킥 × 초기 기구학적 상태 2 × 2
# --------------------------------------------------------------------------- #

D428_PATHS = {
    ("base", "on"): ARM_PATHS["base"],
    ("base", "off"): REPORTS / "f4_e3_base_nokick_R0clip_val20261119.json",
    ("pose1", "on"): ARM_PATHS["pose1"],
    ("pose1", "off"): REPORTS / "f4_e3_pose1_nokick_R0clip_val20261119.json",
}
D428_REG_OUT = REPORTS / "f4" / "f4_e3_kick_registration.json"
D428_REPORT_OUT = REPORTS / "f4" / "f4_e3_kick_report.json"
D428_KEYS = ("w1_foot_disp_median_m", "w1_foot_disp_p95_m", "w1_lift_free_share",
             "w1_real_lift_envs", "w1_flicker_only_envs", "w1_runaway_envs", "falls",
             "w1_base_speed_median_m_s", "w1_base_ang_vel_rms_median_rad_s",
             "w1_both_contact_share_median", "w1_contact_slip_mm_s",
             "w1_width_change_m", "w2_foot_disp_median_m", "w2_foot_disp_p95_m",
             "w2_lift_free_share", "w3_foot_disp_median_m", "w3_foot_disp_p95_m",
             "w3_lift_free_share")


def register_d428() -> int:
    if D428_REG_OUT.is_file():
        print(f"이미 있다: {D428_REG_OUT} - 덮어쓰지 않는다")
        return 1
    D428_REG_OUT.write_text(json.dumps(dict(ip.PREREG_D428), indent=1,
                                       ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[f4] D428 사전등록 -> {D428_REG_OUT}")
    return 0


def _start_state(payload: Mapping[str, Any]) -> dict:
    """리셋 추첨 직후 상태 - pose1은 쓰기 전(`pre_write`), base는 `post_reset`."""
    snap = payload["stand_snapshot"]
    return snap.get("pre_write") or snap["post_reset"]


def _pose_draw_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    worst = 0.0
    for ra, rb in zip(a["root"], b["root"]):
        va, vb = list(ra["pos"]) + list(ra["quat"]), list(rb["pos"]) + list(rb["quat"])
        worst = max(worst, max(abs(float(x) - float(y)) for x, y in zip(va, vb)))
    return worst


def d428_cell(payload: Mapping[str, Any]) -> dict:
    block = arm_row(payload)
    report = block["report"]
    windows = payload["stand_e1"]["windows"]
    w1 = windows[0]["per_foot"]
    split = ip.lift_split(w1)
    runaway = ip.runaway_envs(w1)
    fell = [i for i, v in enumerate(payload["rows"]["stand60"]["fell"]) if v]
    row = dict(block["row"])
    rw = report["windows"]
    row.update({
        "w1_real_lift_envs": split["real_lift_envs"],
        "w1_flicker_only_envs": split["flicker_only_envs"],
        "w1_start_airborne_only_envs": split["start_airborne_only_envs"],
        "w1_runaway_envs": len(runaway),
        "w1_contact_slip_mm_s": rw["W1"]["contact_slip_rate_mm_s"]["median"],
        "w2_foot_disp_median_m": rw["W2"]["foot_origin_max_disp_m"]["median"],
        "w2_foot_disp_p95_m": rw["W2"]["foot_origin_max_disp_m"]["p95"],
        "w2_lift_free_share": rw["W2"]["lift_free_share"],
        "w3_foot_disp_median_m": rw["W3"]["foot_origin_max_disp_m"]["median"],
        "w3_foot_disp_p95_m": rw["W3"]["foot_origin_max_disp_m"]["p95"],
        "w3_lift_free_share": rw["W3"]["lift_free_share"],
    })
    b_passed = report["abc"]["B"]["passed"]
    return {"row": row, "split": split, "runaway": runaway, "fell": fell,
            "pass": ip.d428_cell_pass(row, b_passed), "abc": report["abc"],
            "lifts": block["lifts"], "disp": [max(float(v) for v in r)
                                              for r in w1["origin_max_disp_m"]]}


def d428_build() -> dict:
    payloads = {c: _load(path) for c, path in D428_PATHS.items()}
    cells = {c: d428_cell(p) for c, p in payloads.items()}

    # ---- 실행 뒤 조건 대조 ------------------------------------------------- #
    conditions = {}
    for pose in ("base", "pose1"):
        on, off = payloads[(pose, "on")], payloads[(pose, "off")]
        conditions[pose] = {
            "setup_differences_vs_kick_on": ip.setup_differences(on["setup"], off["setup"]),
            "reset_kick_recorded": off["setup"].get("reset_kick"),
            "velocity_range_used": (off["setup"].get("reset_base_velocity_range")
                                    or {}).get("used"),
            "pose_draw_max_abs_vs_kick_on": _pose_draw_diff(_start_state(on),
                                                            _start_state(off)),
            "kick_off_problems": ip.kick_off_problems(_start_state(off)["root"]),
        }
    rv = {pose: payloads[(pose, "off")]["setup"].get("randomisation_values") or {}
          for pose in ("base", "pose1")}
    same_mass = {}
    for key in set(rv["base"]) | set(rv["pose1"]):
        a, b = rv["base"].get(key), rv["pose1"].get(key)
        same_mass[key] = (None if not isinstance(a, (dict, list)) or not isinstance(
            b, (dict, list)) or (isinstance(a, dict) and "unreadable" in a)
            else a == b)
    conditions["randomisation_off_runs_identical"] = same_mass
    conditions["passed"] = all(
        not conditions[p]["setup_differences_vs_kick_on"]
        and conditions[p]["reset_kick_recorded"] == "off"
        and conditions[p]["pose_draw_max_abs_vs_kick_on"] <= 1e-6
        and not conditions[p]["kick_off_problems"] for p in ("base", "pose1"))
    pose1_off_gate = (payloads[("pose1", "off")]["stand_snapshot"].get("single_reset")
                      or {}).get("gate_problems")

    # ---- 효과 --------------------------------------------------------------- #
    rows = {c: cells[c]["row"] for c in ip.CELLS}
    effects = ip.factorial_2x2(rows, D428_KEYS)
    lifted = {c: cells[c]["split"]["per_env"]["lifted"] for c in ip.CELLS}
    real = {c: cells[c]["split"]["per_env"]["real"] for c in ip.CELLS}
    transitions = {
        "kick_off_base_lifted": ip.paired_transitions(lifted[("base", "on")],
                                                      lifted[("base", "off")]),
        "kick_off_pose1_lifted": ip.paired_transitions(lifted[("pose1", "on")],
                                                       lifted[("pose1", "off")]),
        "kick_off_base_real": ip.paired_transitions(real[("base", "on")],
                                                    real[("base", "off")]),
        "kick_off_pose1_real": ip.paired_transitions(real[("pose1", "on")],
                                                     real[("pose1", "off")]),
        "kinematic_kick_off_lifted": ip.paired_transitions(lifted[("base", "off")],
                                                           lifted[("pose1", "off")]),
        "note": "[확실] 같은 환경 번호 = 같은 xy·yaw·질량 추첨이므로 짝이 맞다",
    }
    passed = {f"{p}_{k}": cells[(p, k)]["pass"]["passed"] for p, k in ip.CELLS}

    # ---- 여전히 실패하는 환경의 특징 (킥 OFF 셀) ----------------------------- #
    features = {}
    for pose in ("base", "pose1"):
        c = cells[(pose, "off")]
        mass = rv[pose].get("torso_mass_per_env")
        lifted_ids = [i for i, v in enumerate(c["split"]["per_env"]["real"]) if v]
        feat = {"real_lift_envs": lifted_ids[:60], "n_real_lift": len(lifted_ids),
                "runaway_envs": c["runaway"], "fell": c["fell"],
                "also_real_lift_with_kick_on": sum(
                    1 for i in lifted_ids if real[(pose, "on")][i])}
        if isinstance(mass, list) and lifted_ids:
            others = [m for i, m in enumerate(mass) if i not in set(lifted_ids)]
            import statistics as st
            feat["torso_mass_median_real_lift"] = round(st.median(mass[i] for i in lifted_ids), 4)
            feat["torso_mass_median_others"] = (round(st.median(others), 4)
                                                if others else None)
            feat["torso_mass_vs_real_lift_spearman"] = ip.kick_correlation(
                mass, [float(v) for v in c["split"]["per_env"]["real"]])["spearman"]
        features[pose] = feat

    return {
        "stage": "f4_e3_kick_2x2",
        "registered": "D428",
        "registration": str(D428_REG_OUT.relative_to(PROJECT_ROOT)),
        "conditions": conditions,
        "pose1_off_write_gate_problems": pose1_off_gate,
        "cells": {f"{p}_{k}": {"row": cells[(p, k)]["row"],
                               "pass": cells[(p, k)]["pass"],
                               "abc_B": cells[(p, k)]["abc"]["B"]["passed"],
                               "runaway": cells[(p, k)]["runaway"],
                               "fell": cells[(p, k)]["fell"],
                               "lifts": cells[(p, k)]["lifts"],
                               "lift_split": {k2: v for k2, v in
                                              cells[(p, k)]["split"].items()
                                              if k2 != "per_env"}}
                  for p, k in ip.CELLS},
        "effects": effects,
        "paired_transitions": transitions,
        "failing_env_features": features,
        "decision": ip.d428_decision(passed),
        "naming": ip.PREREG_D428["naming"],
        "not_claimed": list(ip.PREREG_D428["forbidden_claims"]),
        "training_runs": 0,
    }


# --------------------------------------------------------------------------- #
# D429 - 독립 시드 STAND 검증
# --------------------------------------------------------------------------- #

D429_PATH = REPORTS / "f4_e3_pose1_nokick_indep20261123.json"
D429_REG_OUT = REPORTS / "f4" / "f4_e3_indep_registration.json"
D429_REPORT_OUT = REPORTS / "f4" / "f4_e3_indep_report.json"


def register_d429() -> int:
    bad = ip.d429_seed_problems()
    if bad:
        print("시드에 흠이 있다:", bad)
        return 1
    if D429_REG_OUT.is_file():
        print(f"이미 있다: {D429_REG_OUT} - 덮어쓰지 않는다")
        return 1
    D429_REG_OUT.write_text(json.dumps(dict(ip.PREREG_D429), indent=1,
                                       ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[f4] D429 사전등록 (시드 {ip.D429_SEED}) -> {D429_REG_OUT}")
    return 0


def _seed_block(payload: Mapping[str, Any]) -> dict:
    """한 실행의 독립 검증 지표 (D429 등록 §measures)."""
    cell = d428_cell(payload)
    windows = payload["stand_e1"]["windows"]
    rv = payload["setup"].get("randomisation_values") or {}
    mass = rv.get("torso_mass_per_env")
    w1 = windows[0]
    disp_w1 = cell["disp"]
    disp_w3 = [max(float(v) for v in r) for r in windows[2]["per_foot"]["origin_max_disp_m"]]
    slip_w1 = [max(float(v) for v in r) / 3.0 * 1000.0
               for r in w1["per_foot"]["contact_slip_path_m"]]
    base_w1 = w1["base"]
    ang_rms = [float(v) for v in base_w1["ang_vel_rms_rad_s"]]
    ang_max = [float(v) for v in base_w1["ang_vel_max_rad_s"]]
    speed = [float(v) for v in base_w1["speed_mean_m_s"]]
    width60 = ip.stance_width_change(windows[0], windows[2])
    start = _start_state(payload)
    post = payload["stand_snapshot"]["post_reset"]
    lin0 = [math.sqrt(sum(float(v) ** 2 for v in r["lin_vel"])) for r in post["root"]]
    ang0 = [math.sqrt(sum(float(v) ** 2 for v in r["ang_vel"])) for r in post["root"]]
    sens = None
    if isinstance(mass, list):
        sens = {
            "torso_mass_kg": e1._stats(mass),
            "spearman_vs": {
                "w1_disp": ip.rank_correlation(mass, disp_w1),
                "w3_disp": ip.rank_correlation(mass, disp_w3),
                "w1_slip_mm_s": ip.rank_correlation(mass, slip_w1),
                "w1_ang_rms": ip.rank_correlation(mass, ang_rms),
                "width_change_60s": ip.rank_correlation(mass, width60),
            },
            "quartiles": {
                "w1_disp_m": ip.quartile_medians(mass, disp_w1),
                "w3_disp_m": ip.quartile_medians(mass, disp_w3),
                "width_change_60s_m": ip.quartile_medians(mass, width60),
                "w1_ang_rms_rad_s": ip.quartile_medians(mass, ang_rms),
            },
            "inertia_note": ("[확실] 관성은 따로 무작위화하지 않는다 - 질량 비율로 다시 계산된다"
                             "(recompute_inertia=True). 그래서 질량 민감도가 관성 민감도를 겸한다"),
        }
    return {
        "row": cell["row"], "pass": cell["pass"], "abc_B": cell["abc"]["B"]["passed"],
        "fell": cell["fell"], "runaway": cell["runaway"], "lifts": cell["lifts"],
        "lift_split": {k: v for k, v in cell["split"].items() if k != "per_env"},
        "start_velocity": {
            "post_reset_lin_m_s_max": max(lin0), "post_reset_ang_rad_s_max": max(ang0),
            "w1_speed_mean_m_s": e1._stats(speed), "w1_ang_rms_rad_s": e1._stats(ang_rms),
            "w1_ang_max_rad_s": e1._stats(ang_max)},
        "slip_w1_mm_s": e1._stats(slip_w1),
        "width_change_60s_m": e1._stats(width60),
        "mass_sensitivity": sens,
        "_mass": mass, "_start": start,
    }


def d429_build() -> dict:
    val = _load(D428_PATHS[("pose1", "off")])
    ind = _load(D429_PATH)
    blocks = {"val_20261119": _seed_block(val), "indep_20261123": _seed_block(ind)}
    seed_bad = ip.d429_seed_problems(int(ind["setup"]["seed"]))
    mv, mi = blocks["val_20261119"]["_mass"], blocks["indep_20261123"]["_mass"]
    same_mass_share = (None if not isinstance(mv, list) or not isinstance(mi, list) else
                       round(sum(1 for a, b in zip(mv, mi) if a == b) / len(mv), 6))
    draw_diff = _pose_draw_diff(blocks["val_20261119"]["_start"],
                                blocks["indep_20261123"]["_start"])
    setup_diff = [d for d in ip.setup_differences(val["setup"], ind["setup"])
                  if not d.startswith("seed:")]
    conditions = {
        "seed": int(ind["setup"]["seed"]), "seed_problems": seed_bad,
        "setup_differences_except_seed": setup_diff,
        "same_torso_mass_env_share_vs_val": same_mass_share,
        "pose_draw_max_abs_vs_val": draw_diff,
        "kick_off_problems": ip.kick_off_problems(blocks["indep_20261123"]["_start"]["root"]),
        "write_gate_problems": (ind["stand_snapshot"].get("single_reset") or {}).get(
            "gate_problems"),
        "pose_file": (ind["setup"].get("init_pose") or {}).get("path"),
    }
    conditions["independent"] = bool(not seed_bad and (same_mass_share or 0) < 0.01
                                     and draw_diff > 1e-3)
    conditions["passed"] = bool(conditions["independent"] and not setup_diff
                                and not conditions["kick_off_problems"]
                                and not conditions["write_gate_problems"])
    for b in blocks.values():
        b.pop("_mass"); b.pop("_start");
    passed = blocks["indep_20261123"]["pass"]["passed"]
    return {
        "stage": "f4_e3_indep", "registered": "D429",
        "registration": str(D429_REG_OUT.relative_to(PROJECT_ROOT)),
        "conditions": conditions, "seeds": blocks,
        "usable": {
            "passed_all_five": passed,
            "verdict": ("이 독립 시드(20261123)의 512환경에서도 pose1 + 킥 OFF가 엄격 초기 정지 "
                        "기준 다섯을 모두 넘었다 - **쓸 수 있는 초기 설정**으로 적는다(1시드)"
                        if passed else
                        "독립 시드에서 미달이 있다 - 쓸 수 있는 초기 설정이라 적지 않는다"),
        },
        "not_claimed": list(ip.PREREG_D429["forbidden_claims"]),
        "training_runs": 0,
    }


# --------------------------------------------------------------------------- #
# D430 - STAND → DODGE → STAND 통합
# --------------------------------------------------------------------------- #

D430_PATHS = {"R": REPORTS / "f4_sds_R_val20261119.json",
              "P": REPORTS / "f4_sds_P_val20261119.json"}
D430_REG_OUT = REPORTS / "f4" / "f4_sds_registration.json"
D430_REPORT_OUT = REPORTS / "f4" / "f4_sds_report.json"


def register_d430() -> int:
    if D430_REG_OUT.is_file():
        print(f"이미 있다: {D430_REG_OUT} - 덮어쓰지 않는다")
        return 1
    D430_REG_OUT.write_text(json.dumps(dict(ip.PREREG_D430), indent=1,
                                       ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[f4] D430 사전등록 -> {D430_REG_OUT}")
    return 0


def _win(window: Mapping[str, Any]) -> dict:
    w = e1rep.window_summary(window)
    return {"disp_median_m": w["foot_origin_max_disp_m"]["median"],
            "disp_p95_m": w["foot_origin_max_disp_m"]["p95"],
            "lift_free_share": w["lift_free_share"], "lift_total": w["lift_total"],
            "runaway": len(ip.runaway_envs(window["per_foot"])),
            "both_contact_full_envs": w["both_contact_full_envs"],
            "slip_mm_s_median": w["contact_slip_rate_mm_s"]["median"],
            "base_speed_median_m_s": w["base_speed_mean_m_s"]["median"],
            "ang_rms_median_rad_s": w["base_ang_vel_rms_rad_s"]["median"],
            "width_change_median_m": (w["pair_geometry"].get("width_change_m") or {}).get(
                "median"),
            "lift_split": {k: v for k, v in ip.lift_split(window["per_foot"]).items()
                           if k != "per_env"}}


def d430_side_row(payload: Mapping[str, Any], side: str) -> dict:
    row = payload["rows"][f"dodge_{side}"]
    wins = {w["id"]: w for w in payload["sds"][side]["e1"]["windows"]}
    cross = row["crossings"]
    rec = row.get("recovery_s_per_env") or []
    signed = row.get("lateral_signed_at_release_m") or []
    vy = row.get("realised_vy_signed_per_env_m_s") or []
    out = {
        "PRE": _win(wins["PRE"]), "DRIVE": _win(wins["DRIVE"]), "POST": _win(wins["POST"]),
        "times": {"first_2cm": cross["0.02"], "clear_0p22": cross["0.22"],
                  "clear_0p37": cross["0.37"], "recovery": rec},
        "fail_0p22_within_drive": ip.failure_rate(cross["0.22"], 1.5),
        "fail_0p22_within_4s": ip.failure_rate(cross["0.22"], 4.0),
        "fail_0p37_within_drive": ip.failure_rate(cross["0.37"], 1.5),
        "direction_accuracy": (round(sum(1 for v in signed if v > 0) / len(signed), 6)
                               if signed else None),
        "recovery_fail_rate": (ip.failure_rate(rec, ip.RECOVERY_LIMIT_S) if rec else None),
        "falls": sum(1 for v in row["fell"] if v),
        "fell_envs": [i for i, v in enumerate(row["fell"]) if v],
        "mid_resets": sum(1 for v in row.get("mid_episode_resets") or [] if v > 0),
        "realised_vy_m_s": e1._stats(vy) if vy else None,
        "lateral_at_release_m": e1._stats(signed) if signed else None,
        "coast_after_release_m": e1._stats(
            [abs(float(a) - abs(float(b))) for a, b in
             zip(row["last_lateral_m"], signed)]) if signed else None,
    }
    for key in ("first_2cm", "clear_0p22", "clear_0p37", "recovery"):
        out[f"{key}_s"] = e1._stats([t for t in out["times"][key] if t is not None]) \
            if any(t is not None for t in out["times"][key]) else None
    return out


def d430_build() -> dict:
    pay = {arm: _load(path) for arm, path in D430_PATHS.items()}
    conditions = {
        "setup_differences": ip.setup_differences(pay["R"]["setup"], pay["P"]["setup"]),
        "reset_kick": {a: pay[a]["setup"].get("reset_kick", "on") for a in pay},
        "init_pose": {a: (pay[a]["setup"].get("init_pose") or {}).get("mode") for a in pay},
        "episode_length_s_effective": {a: pay[a]["setup"]["episode_length_s_effective"]
                                       for a in pay},
        "max_vy_m_s": {a: pay[a]["setup"]["max_vy_m_s"] for a in pay},
        "hand_clip": {a: pay[a]["setup"]["hand_clip"] for a in pay},
        "checkpoint_sha256_ok": {a: pay[a]["setup"]["checkpoint_sha256"]
                                 == ip.CHECKPOINT_SHA256 for a in pay},
        "seed": {a: pay[a]["setup"]["seed"] for a in pay},
    }
    sides = {}
    for side in ("left", "right"):
        rows = {a: d430_side_row(pay[a], side) for a in pay}
        for key in ("first_2cm", "clear_0p22", "clear_0p37", "recovery"):
            rows["P"].setdefault("paired", {})[key] = ip.paired_median_diff(
                rows["R"]["times"][key], rows["P"]["times"][key])
        rows["R"]["paired"] = {k: {"median": 0.0} for k in
                               ("first_2cm", "clear_0p22", "clear_0p37", "recovery")}
        verdict = {a: ip.d430_side_verdict(rows[a], rows["R"]) for a in pay}
        for a in pay:
            rows[a].pop("times")
        sides[side] = {"rows": rows, "verdict": verdict}
    integrated = all(sides[s]["verdict"]["P"]["passed"] for s in sides)
    return {
        "stage": "f4_sds", "registered": "D430",
        "registration": str(D430_REG_OUT.relative_to(PROJECT_ROOT)),
        "conditions": conditions, "sides": sides,
        "safety": {a: pay[a]["metrics"]["안전"] for a in pay},
        "pooled_metrics": {a: {k: pay[a]["metrics"][k] for k in
                               ("초기 이동", "회피", "복귀", "균형")} for a in pay},
        "d421_reference": dict(ip.D421_REFERENCE),
        "integrated_passed": integrated,
        "verdict": ("P가 네 묶음을 좌·우 모두 통과했다 - 통합 성공(이 조건 · 1시드)"
                    if integrated else
                    "P가 네 묶음 가운데 미달이 있다 - 통합 정책은 **미완성**"),
        "not_claimed": list(ip.PREREG_D430["forbidden_claims"]),
        "training_runs": 0,
    }


def register_d427() -> int:
    out = d427_registration()
    c = out["cpu_evidence"]["penetration_census"]
    print(f"[f4] D427 사전등록 - 문제 {out['problems'] or '없음'}")
    for key, row in c.items():
        print(f"  {key:5} 합성: 관통(>1 mm) {row['envs_penetrating_over_tol']}/"
              f"{row['n_envs']} · 최대 관통 {row['max_penetration_m']} m · "
              f"최대 상승 {row['max_rise_m']} m")
    if not out["passed"]:
        print("  관문을 통과하지 못했다 - 자세 파일을 쓰지 않는다")
        return 1
    for path in (D427_REG_OUT, D427_POSE_OUT):
        if path.is_file():
            print(f"이미 있다: {path} - 덮어쓰지 않는다")
            return 1
    D427_REG_OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    single = _load(POSE_OUT)
    D427_POSE_OUT.write_text(json.dumps({
        "mode": "single_reset", "name": ip.POSE_NAME, "caveat": ip.POSE_CAVEAT,
        "registered": "D427", "source": str(POSE_OUT.relative_to(PROJECT_ROOT)),
        "medoid": single.get("medoid"), "pose": single["pose"],
        "foot_height_ref_m": out["cpu_evidence"]["foot_height_ref_m"],
        "why": ("[확실] 설정(`init_state`)을 건드리지 않고 리셋 뒤에 쓴다 - 행동 오프셋·"
                "관측 기준이 base와 같고, yaw를 세계 z축 둘레로 합성해 발이 파고들지 "
                "않는다 (D427)"),
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[f4] -> {D427_REG_OUT}\n[f4] -> {D427_POSE_OUT}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--make-pose", dest="make_pose", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--register-d427", dest="register_d427", action="store_true")
    parser.add_argument("--d427", action="store_true")
    parser.add_argument("--register-d428", dest="register_d428", action="store_true")
    parser.add_argument("--d428", action="store_true")
    parser.add_argument("--register-d429", dest="register_d429", action="store_true")
    parser.add_argument("--d429", action="store_true")
    parser.add_argument("--register-d430", dest="register_d430", action="store_true")
    parser.add_argument("--d430", action="store_true")
    args = parser.parse_args(argv)

    if args.register_d427:
        return register_d427()
    if args.register_d430:
        return register_d430()
    if args.d430:
        out = d430_build()
        print(json.dumps({k: out[k] for k in ("conditions", "integrated_passed", "verdict")},
                         indent=1, ensure_ascii=False, default=str))
        if args.write:
            D430_REPORT_OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False,
                                                  default=str) + "\n", encoding="utf-8")
            print(f"[f4] -> {D430_REPORT_OUT}")
        return 0
    if args.register_d429:
        return register_d429()
    if args.d429:
        out = d429_build()
        print(json.dumps({k: out[k] for k in ("conditions", "usable")}, indent=1,
                         ensure_ascii=False, default=str))
        if args.write:
            D429_REPORT_OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False,
                                                  default=str) + "\n", encoding="utf-8")
            print(f"[f4] -> {D429_REPORT_OUT}")
        return 0
    if args.register_d428:
        return register_d428()
    if args.d428:
        out = d428_build()
        print(json.dumps({k: out[k] for k in ("conditions", "decision")},
                         indent=1, ensure_ascii=False, default=str))
        if args.write:
            D428_REPORT_OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False,
                                                  default=str) + "\n", encoding="utf-8")
            print(f"[f4] -> {D428_REPORT_OUT}")
        return 0
    if args.d427:
        out = d427_build()
        print(json.dumps({k: out[k] for k in ("conditions", "arms", "d427_verdict")},
                         indent=1, ensure_ascii=False, default=str)[:6000])
        if args.write:
            D427_REPORT_OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False,
                                                  default=str) + "\n", encoding="utf-8")
            print(f"[f4] -> {D427_REPORT_OUT}")
        return 0

    if args.register:
        bad = ip.prereg_problems()
        if bad:
            print("등록에 흠이 있다:", bad)
            return 1
        if PREREG_OUT.is_file():
            print(f"이미 등록되어 있다: {PREREG_OUT} - 덮어쓰지 않는다")
            return 1
        PREREG_OUT.parent.mkdir(parents=True, exist_ok=True)
        PREREG_OUT.write_text(
            json.dumps(ip.PREREG, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"[f4] 사전등록 -> {PREREG_OUT}")
        print(f"  자세 이름: {ip.POSE_NAME} (평형이라고 적지 않는다)")
        for arm in ip.PREREG["arms"]:
            print(f"  팔 {arm['id']:8} 배치가능 {str(arm['deployable']):5} "
                  f"- {arm['what']}")
        print(f"  멈출 조건: {ip.PREREG['stopping_rule']}")
        print(f"  CPU 관문 {len(ip.PREREG['cpu_gates'])}개 · 학습 "
              f"{ip.PREREG['training']}건")
        return 0

    if args.make_pose:
        out = make_pose()
        gates = out["gates"]
        print(f"[f4] CPU 사전검증: {gates['verdict']}")
        if gates.get("medoid"):
            m = gates["medoid"]
            print(f"  단일 자세 = env {m['env']} (거리 {m['distance']} · 중앙값 "
                  f"{m['distance_median']} · 최대 {m['distance_max']})")
            if m["degenerate_features"]:
                print(f"  MAD 0인 특징: {m['degenerate_features']}")
        if gates.get("restore_gate"):
            r = gates["restore_gate"]
            print(f"  복원 관문: 쓸 수 있다 {r['usable']} · 자른 환경 "
                  f"{r['n_clamped']}/{r['n_envs']}(최대 {r['clamp_max_rad']:.3e} rad) "
                  f"· 관절속도 초과 환경 {r['n_fast']}({r['fast_share']})")
        if gates.get("clamped"):
            for row in gates["clamped"]:
                print(f"  자름: {row['joint']} {row['from_rad']:.6f} → "
                      f"{row['to_rad']:.6f} ({row['amount_rad']:.3e} rad · "
                      f"손 {row['is_hand']})")
        for key in ("snapshot_problems", "pose_problems", "condition_problems",
                    "restore_problems"):
            rows = gates.get(key) or []
            print(f"  {key}: {'없음' if not rows else ''}")
            for row in rows[:6]:
                print(f"    - {row}")
        if gates.get("reset_kick"):
            k = gates["reset_kick"]
            print(f"  리셋 속도 킥: 선속도 중앙 {k['lin_speed_m_s']['median']} m/s "
                  f"(p95 {k['lin_speed_m_s']['p95']}) · 각속도 중앙 "
                  f"{k['ang_speed_rad_s']['median']} rad/s")
        if args.write:
            PRECHECK_OUT.parent.mkdir(parents=True, exist_ok=True)
            PRECHECK_OUT.write_text(
                json.dumps(gates, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8")
            print(f"[f4] -> {PRECHECK_OUT}")
            if not gates["passed"]:
                print("  관문을 통과하지 못했다 - 자세 파일을 쓰지 않는다")
                return 1
            POSE_OUT.write_text(json.dumps(
                {"mode": "single", "name": ip.POSE_NAME,
                 "caveat": ip.POSE_CAVEAT, "registered": "D426",
                 "source": gates["source"], "medoid": out["medoid"],
                 "pose": out["pose"]},
                indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[f4] -> {POSE_OUT}")
            if gates["restore_problems"]:
                print("  환경별 복원은 관문에 걸렸다 - 그 팔은 돌리지 않는다")
            else:
                PER_ENV_OUT.write_text(json.dumps(
                    {"mode": "per_env", "name": ip.POSE_NAME,
                     "caveat": ip.POSE_CAVEAT, "registered": "D426",
                     "deployable": False,
                     "why": ("[확실] 환경마다 다른 상태를 쓰므로 **배치할 수 "
                             "없다** - 진단용 상한이다"),
                     "source": gates["source"], "snapshot": out["snapshot"]},
                    indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"[f4] -> {PER_ENV_OUT}")
        return 0 if gates["passed"] else 1

    payload = build()
    print(f"[f4] E-3 결과 - 팔 {list(payload['arms'])}")
    print(f"\n{'팔':9} {'W1 변위':>10} {'변화':>8} {'들림없음':>9} "
          f"{'보폭변화':>10} {'낙상':>6} {'배치':>5}")
    for arm, row in payload["comparison"]["arms"].items():
        print(f"{arm:9} {row['w1_foot_disp_median_m']:10.6f} "
              f"{str(row['w1_change_share']):>8} "
              f"{str(row['w1_lift_free_share']):>9} "
              f"{str(row['w1_width_change_m']):>10} "
              f"{str(row['fall_rate']):>6} {str(row['deployable']):>5}")
        print(f"          {row['verdict']}")
    d = payload["decomposition"]
    print(f"\n분해: 자세 몫 {d['pose_effect']} · 정지 출발·환경별 맞춤 몫 "
          f"{d['rest_and_per_env_effect']} · 합 {d['total']} → {d['verdict']}")
    for arm, row in payload["kick_correlation"].items():
        print(f"  {arm}: 킥과 W1 변위의 상관 ρ = {row['spearman']} → "
              f"{row['verdict']}")
    print(f"\nW1 (0~3 s) 상세")
    keys = ("w1_foot_disp_median_m", "w1_foot_disp_p95_m", "w1_lift_events",
            "w1_lifted_envs", "w1_lift_free_share", "w1_lift_longest_ms_median_lifted",
            "w1_both_contact_share_median", "w1_both_contact_full_envs",
            "w1_base_speed_median_m_s", "w1_base_ang_vel_rms_median_rad_s", "falls")
    for key in keys:
        print(f"  {key:36} " + " ".join(f"{str(payload['arms'][a].get(key)):>14}"
                                         for a in payload["arms"]))
    f = payload["restore_fidelity"]
    if f:
        print(f"\n복원 일관성: {f['consistent']} - {f['verdict']}")
        for key, row in f["buffer"].items():
            print(f"  버퍼 {key:15} 최대 차 {row['max']:.3e} · 초과 환경 "
                  f"{row['n_envs_over_tol']}")
        s = f["simulator"]
        if s["evaluated"]:
            print(f"  시뮬레이터 발 xy: 중앙 {s['foot_xy_diff_m']['median']:.3e} m · "
                  f"최대 {s['foot_xy_diff_m']['max']:.3e} · 초과 환경 "
                  f"{s['envs_over_tol']}")
        print(f"  접촉 센서: {f['contact']['note']}")
    print("\n가설 판정")
    for c in payload["hypothesis"]["claims"]:
        print(f"  [{c['verdict']}] {c['claim']}")
    print(f"\n멈출 조건: {payload['comparison']['stop_reason']}")
    print(f"회피: {payload['comparison']['dodge']['verdict']}")
    for arm, block in payload["per_arm"].items():
        abc = block["abc"]
        print(f"  {arm}: A {abc['A']['passed']} · B {abc['B']['passed']} · "
              f"C {abc['C']['passed']}")
    if payload["claim_guard"]["problems"]:
        print("문구 관문:", payload["claim_guard"]["problems"])
    if args.write:
        REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
        REPORT_OUT.write_text(
            json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"\n[f4] -> {REPORT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
