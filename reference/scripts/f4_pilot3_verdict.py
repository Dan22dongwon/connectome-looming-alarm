r"""등록 관문 16개를 R0 기준선으로 적용한 판정 (D416 §3·§7). 측정을 읽기만 한다.

규칙은 모두 `reports/f4/f4_pilot3_registration.json`에서 읽는다 - 여기서 문턱을
손으로 적지 않는다. 기준선은 **R0**이고, 상대 관문은 등록 마진과 절대 문턱 가운데
**더 엄한 쪽**이 묶으며, 기준선이 바닥이면 `f4_gates3.resolve_threshold`가 절대
쪽으로 갈아탄다 (D412 S4의 잘못을 되풀이하지 않는다).

구간 `[확실]`: 환경마다 한 값인 양(정지 도달·폭주·복귀 실패·낙상)에만 정확
이항 구간을 붙인다. **걸음별 비율**(손·발목 포화)은 걸음끼리 세게 상관되어
이항 구간의 독립 가정이 깨지므로 구간을 적지 않고 점값으로 판정한다 -
등록의 `interval` 칸이 과하게 적혀 있던 자리이고, 그 사실을 숨기지 않는다.

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_pilot3_verdict.py --write
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_gates3 as g3                   # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
REGISTRATION = REPORTS / "f4" / "f4_pilot3_registration.json"
VERDICT = REPORTS / "f4" / "f4_pilot3_verdict.json"
SUMMARY = REPORTS / "f4" / "f4_pilot3_summary.json"

#: `[확실]` 환경마다 한 값인 양 - 여기에만 정확 이항 구간을 붙인다.
PER_ENV_SHARES = ("standstill_reached_fail_rate", "runaway_share",
                  "recovery_fail_rate", "fall_rate")
#: `[확실]` 걸음별 비율 - 걸음끼리 상관되어 이항 구간을 쓸 수 없다.
PER_STEP_SHARES = ("hand_saturated_step_share", "ankle_saturated_step_share")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def eval_path(arm: str, seed: int) -> Path:
    return REPORTS / f"f4_stand_dodge_{arm}_val{seed}.json"


def clip_path(arm: str, seed: int) -> Path:
    return REPORTS / f"f4_clip_audit_{arm}_s{seed}.json"


def runaway(rows: dict, threshold: float) -> dict:
    travel = rows["stand30"]["foot_travel_m"]
    idx = [i for i, v in enumerate(travel) if v is not None and float(v) > threshold]
    return {"k": len(idx), "n": len(travel), "envs": idx}


def measure(arm: str, seed: int, threshold: float) -> dict:
    """등록 관문이 쓰는 양을 한자리에 모은다. 없는 값은 `None`으로 남긴다 (규칙 5)."""
    ev = load(eval_path(arm, seed))
    m = ev["metrics"]
    run = runaway(ev["rows"], threshold)
    out: dict[str, Any] = {
        "standstill_reached_fail_rate": m["정지"]["standstill_reached_s"]["fail_rate"],
        "standstill_fail_k": m["정지"]["standstill_reached_s"]["n_fail"],
        "standstill_n": m["정지"]["standstill_reached_s"]["n"],
        "runaway_share": (run["k"] / run["n"]) if run["n"] else None,
        "runaway_k": run["k"], "runaway_n": run["n"],
        "runaway_envs": run["envs"],
        "foot_travel_median_m": m["정지"]["foot_travel_m"]["median"],
        "foot_travel_p95_m": m["정지"]["foot_travel_m"]["p95"],
        "foot_travel_mean_m": m["정지"]["foot_travel_m"]["mean"],
        "first_command_to_2cm_s_median":
            m["초기 이동"]["first_command_to_2cm_s"]["median"],
        "clear_0p22_s_median": m["회피"]["clear_0p22_s"]["median"],
        "clear_0p37_s_median": m["회피"]["clear_0p37_s"]["median"],
        "reversal_clear_0p22_s_median": m["균형"]["reversal_clear_0p22_s"]["median"],
        "recovery_to_standstill_s_median":
            m["복귀"]["recovery_to_standstill_s"]["median"],
        "recovery_fail_rate": m["복귀"]["recovery_to_standstill_s"]["fail_rate"],
        "recovery_fail_k": m["복귀"]["recovery_to_standstill_s"]["n_fail"],
        "recovery_n": m["복귀"]["recovery_to_standstill_s"]["n"],
        "fall_rate": m["균형"]["fall_rate"]["mean"],
        "fall_k": int(round(m["균형"]["fall_rate"]["mean"]
                            * m["균형"]["fall_rate"]["n"])),
        "fall_n": m["균형"]["fall_rate"]["n"],
        "command_step_gap_legs_rad": m["안전"]["command_step_gap_legs_rad"]["median"],
        "airborne_both_count": ev["rows"]["stand30"]["airborne_both_count"],
        "_eval_file": str(eval_path(arm, seed).relative_to(PROJECT_ROOT)),
        "_eval_envs": ev["setup"]["num_envs"],
        "_checkpoint_sha256": ev["setup"]["checkpoint_sha256"],
    }
    path = clip_path(arm, seed)
    if path.is_file():
        ca = load(path)
        det = ca["modes"]["det"]
        hand = det["by_group"].get("hand", {})
        ankle = det["by_group"].get("ankle", {})
        out.update({
            "hand_post_clip_excess_max_rad": hand.get("post_clip_excess_max_rad"),
            "hand_pre_clip_excess_max_rad": hand.get("pre_clip_excess_max_rad"),
            "hand_saturated_step_share": hand.get("saturated_step_share_max"),
            "hand_torque_abs_max_nm": hand.get("torque_abs_max_nm"),
            "hand_clip_step_share_max": hand.get("clip_step_share_max"),
            "hand_clip_longest_run_ms": hand.get("clip_longest_run_ms"),
            "hand_actual_abs_deviation_max_rad":
                hand.get("actual_abs_deviation_max_rad"),
            "hand_raw_action_abs_max": hand.get("raw_action_abs_max"),
            "hand_raw_action_std_mean": hand.get("raw_action_std_mean"),
            "hand_non_finite_action_share": hand.get("non_finite_action_share_max"),
            "ankle_saturated_step_share": ankle.get("saturated_step_share_max"),
            "ankle_pre_clip_excess_max_rad": ankle.get("pre_clip_excess_max_rad"),
            "ankle_torque_abs_max_nm": ankle.get("torque_abs_max_nm"),
            "delivery_ok": det.get("delivery_ok"),
            "delivery_max_gap_rad": det.get("delivery_max_gap_rad"),
            "_clip_file": str(path.relative_to(PROJECT_ROOT)),
            "_clip_envs": ca["setup"]["num_envs"],
            "_clip_applied": ca["setup"]["clip_applied"],
        })
    return out


def judge(gate: dict, value, baseline, margin: float,
          k=None, n=None, confidence: float = 0.95) -> dict:
    """관문 하나의 판정. 값이 없으면 **판정 불가**로 남긴다 (규칙 5)."""
    error = None
    if baseline is None and gate.get("absolute") is not None:
        # 기준선 자신을 재는 경우. 견줄 상대가 없으므로 **절대 문턱만** 쓴다 -
        # 상대 마진을 자기 값에 곱하면 무조건 통과하는 무의미한 관문이 된다.
        resolved = {"threshold": float(gate["absolute"]),
                    "basis": "absolute (기준선 자신)", "margin_applied": False}
    else:
        try:
            resolved = g3.resolve_threshold(gate, baseline, margin)
        except ValueError as exc:
            resolved = {"threshold": None, "basis": "거부",
                        "margin_applied": False}
            error = str(exc)
    threshold = resolved["threshold"]
    row = {"id": gate["id"], "question": gate["question"],
           "metric": gate["metric"], "kind": gate["kind"],
           "required": gate["required"], "value": value, "baseline": baseline,
           **resolved, "error": error, "interval": None,
           "interval_applicable": None, "verdict": None}
    if gate["metric"] in PER_STEP_SHARES:
        row["interval_applicable"] = False
        row["interval_note"] = ("걸음별 비율이라 걸음끼리 상관된다 - 이항 구간의 "
                                "독립 가정이 깨지므로 점값으로 판정한다")
    elif gate["metric"] in PER_ENV_SHARES and k is not None and n:
        row["interval_applicable"] = True
        row["interval"] = g3.share_interval(int(k), int(n), confidence)
    if value is None or threshold is None:
        row["verdict"] = None
        return row
    lower_is_better = bool(gate.get("lower_is_better", True))
    decide_on_upper = "상한" in str(gate.get("decide_on", ""))
    if decide_on_upper and row["interval"] is not None:
        test = row["interval"]["upper"]
        row["decided_on"] = "정확 95 % 상한"
    else:
        test = float(value)
        row["decided_on"] = "점값"
    row["test_value"] = test
    row["verdict"] = (test <= threshold) if lower_is_better else (test >= threshold)
    return row


def build(arms: list[str] | None = None) -> dict:
    reg = load(REGISTRATION)
    seed = int(reg["evaluation"]["seed"])
    judgement = reg["judgement"]
    margin = float(judgement["relative_margin"])
    threshold_m = float(judgement["runaway_definition_m"])
    baseline_arm = judgement["baseline"]
    stage1 = list(reg["scope"]["stage1"])
    arms = arms or [a for a in stage1 if eval_path(a, seed).is_file()]
    if baseline_arm not in arms:
        raise SystemExit(f"기준선 {baseline_arm}의 평가가 없다 - 먼저 잰다")

    values = {arm: measure(arm, seed, threshold_m) for arm in arms}
    base = values[baseline_arm]
    rows: dict[str, list[dict]] = {}
    for arm in arms:
        got = values[arm]
        table = []
        for gate in judgement["gates"]:
            metric = gate["metric"]
            k = n = None
            if metric == "runaway_share":
                k, n = got.get("runaway_k"), got.get("runaway_n")
            elif metric == "standstill_reached_fail_rate":
                k, n = got.get("standstill_fail_k"), got.get("standstill_n")
            elif metric == "recovery_fail_rate":
                k, n = got.get("recovery_fail_k"), got.get("recovery_n")
            elif metric == "fall_rate":
                k, n = got.get("fall_k"), got.get("fall_n")
            table.append(judge(gate, got.get(metric),
                               None if arm == baseline_arm else base.get(metric),
                               margin, k, n,
                               float(judgement["confidence"])))
        rows[arm] = table

    required = set(judgement["required_gates"])
    # 기준선이 떨어지는 관문은 **선정에 쓸 수 없다** (진전관문) - D411에서 배운 자리
    for arm in arms:
        for row in rows[arm]:
            base_row = next(r for r in rows[baseline_arm] if r["id"] == row["id"])
            row["baseline_passes"] = base_row["verdict"]
            row["role"] = ("선정관문" if base_row["verdict"] else
                           "진전관문 (기준선이 떨어진다)" if base_row["verdict"] is False
                           else "판정 불가")
    status = {}
    for arm in arms:
        broken = [r["id"] for r in rows[arm]
                  if r["id"] in required and r["verdict"] is False]
        unknown = [r["id"] for r in rows[arm]
                   if r["id"] in required and r["verdict"] is None]
        # **가르는** 관문만 모은다: 기준선이 통과하는데 후보가 떨어진 것.
        # 기준선도 떨어지는 관문은 등록의 `why`가 "진전관문으로 적고 선정에 쓰지
        # 않는다"고 한 자리다 (G8a). 두 읽기를 **함께** 적는다.
        discriminating = [r["id"] for r in rows[arm]
                          if r["id"] in required and r["verdict"] is False
                          and r["baseline_passes"] is True]
        shared = [r["id"] for r in rows[arm]
                  if r["id"] in required and r["verdict"] is False
                  and r["baseline_passes"] is False]
        status[arm] = {
            "broken_required": broken, "unknown_required": unknown,
            "broken_required_discriminating": discriminating,
            "broken_required_shared_with_baseline": shared,
            "passes_all_required": not broken and not unknown,
            "passes_all_discriminating_required": (not discriminating
                                                   and not unknown),
        }

    candidate = "R1" if "R1" in status and status["R1"]["passes_all_required"] else None
    candidate_discriminating = (
        "R1" if "R1" in status
        and status["R1"]["passes_all_discriminating_required"] else None)
    stage2_needed = candidate is None
    failure_kind = None
    if "R1" in status and not status["R1"]["passes_all_required"]:
        broken = set(status["R1"]["broken_required"])
        if "G1" in broken:
            failure_kind = "배선 결함 (G1) - 남은 GPU 실행을 멈춘다"
        elif "G8a" in broken:
            failure_kind = "안전 결함 (G8a) - 남은 GPU 실행을 멈춘다"
        elif status["R1"]["unknown_required"]:
            failure_kind = "판정 불가 - 측정이 빠졌다. 측정부터 고친다"
        else:
            failure_kind = "성능 관문만 - R2~R5를 진행할 수 있다"

    return {
        "stage": "f4_pilot3_verdict",
        "registered": reg["registered"],
        "seed": seed, "baseline": baseline_arm, "arms": arms,
        "relative_margin": margin,
        "runaway_definition_m": threshold_m,
        "independence_note": judgement["independence_note"],
        "interval_rule": (
            "환경마다 한 값인 양(정지 도달·폭주·복귀 실패·낙상)에만 정확 이항 구간을 "
            "붙인다. 걸음별 비율(손·발목 포화)은 걸음끼리 상관되어 독립 가정이 "
            "깨지므로 점값으로 판정한다 - 등록의 `interval` 칸이 과하게 적힌 "
            "자리이고 그 사실을 적어 둔다"),
        "values": values,
        "gates": rows,
        "status": status,
        "candidate": candidate,
        "candidate_discriminating": candidate_discriminating,
        "two_readings_note": (
            "[확실] 등록대로 읽으면 **필수 관문 전부**를 통과해야 후보가 된다"
            "(`candidate`). 등록의 G8a `why`는 기준선이 떨어지는 관문을 "
            "'진전관문으로 적고 선정에 쓰지 않는다'고 적어 두었으므로, **기준선도 "
            "떨어지는 관문을 뺀** 읽기도 함께 적는다(`candidate_discriminating`). "
            "이 구분은 **R0의 측정을 보고 R1의 측정을 보기 전에** 보탰다 - R0의 "
            "낙상률이 0이 아니어서 G8a가 가르지 못할 것이 미리 보였기 때문이고, "
            "그 사실을 숨기지 않는다. 등록 관문과 문턱은 하나도 바꾸지 않았다"),
        "stage2_needed": stage2_needed,
        "failure_kind": failure_kind,
        "forbidden_claims": judgement["forbidden_claims"],
        "note": ("[확실] 판정은 **결정론 동작점**(관측 잡음 꺼짐 · 평균 행동)으로 "
                 "한다 - D247·D412가 그렇게 쟀다. 확률적 동작점은 "
                 "`f4_clip_audit`의 `stoch`에 따로 적는다"),
    }


#: `[확실]` §7의 비교표에 넣을 양.
TABLE: tuple[tuple[str, str, str], ...] = (
    ("손 자르기 뒤 목표 초과량", "hand_post_clip_excess_max_rad", "rad"),
    ("손 자르기 **전** 목표 초과량", "hand_pre_clip_excess_max_rad", "rad"),
    ("손 자르기 발생 비율", "hand_clip_step_share_max", "-"),
    ("손 연속 자르기 최장", "hand_clip_longest_run_ms", "ms"),
    ("손 토크 최대", "hand_torque_abs_max_nm", "N·m"),
    ("손 토크 포화 비율", "hand_saturated_step_share", "-"),
    ("손 실제각 이탈 최대", "hand_actual_abs_deviation_max_rad", "rad"),
    ("손 |raw action| 최대", "hand_raw_action_abs_max", "-"),
    ("손 raw action 표준편차", "hand_raw_action_std_mean", "-"),
    ("비유한 행동 비율", "hand_non_finite_action_share", "-"),
    ("발목 포화 비율", "ankle_saturated_step_share", "-"),
    ("발목 자르기 전 초과량", "ankle_pre_clip_excess_max_rad", "rad"),
    ("발목 토크 최대", "ankle_torque_abs_max_nm", "N·m"),
    ("폭주 비율", "runaway_share", "-"),
    ("정지 발 경로 중앙값", "foot_travel_median_m", "m"),
    ("정지 발 경로 p95", "foot_travel_p95_m", "m"),
    ("정지 발 경로 평균", "foot_travel_mean_m", "m"),
    ("정지 도달 실패율", "standstill_reached_fail_rate", "-"),
    ("첫 2 cm", "first_command_to_2cm_s_median", "s"),
    ("0.22 m 회피", "clear_0p22_s_median", "s"),
    ("0.37 m 회피", "clear_0p37_s_median", "s"),
    ("방향 전환 0.22 m", "reversal_clear_0p22_s_median", "s"),
    ("정지 복귀", "recovery_to_standstill_s_median", "s"),
    ("복귀 실패율", "recovery_fail_rate", "-"),
    ("낙상률", "fall_rate", "-"),
    ("다리 목표 급변", "command_step_gap_legs_rad", "rad"),
    ("동시 공중 횟수", "airborne_both_count", "회"),
)


def summary(verdict: dict) -> dict:
    arms = verdict["arms"]
    values = verdict["values"]
    table = []
    for label, key, unit in TABLE:
        table.append({"what": label, "metric": key, "unit": unit,
                      "by_arm": {a: values[a].get(key) for a in arms}})
    modes = {}
    for arm in arms:
        path = clip_path(arm, verdict["seed"])
        if not path.is_file():
            continue
        ca = load(path)
        block = {}
        for mode, data in ca["modes"].items():
            hand = data["by_group"].get("hand", {})
            ankle = data["by_group"].get("ankle", {})
            block[mode] = {
                "observation_corruption": data["observation_corruption"],
                "hand_pre_clip_excess_max_rad": hand.get("pre_clip_excess_max_rad"),
                "hand_post_clip_excess_max_rad": hand.get("post_clip_excess_max_rad"),
                "hand_raw_action_abs_max": hand.get("raw_action_abs_max"),
                "hand_raw_action_std_mean": hand.get("raw_action_std_mean"),
                "hand_saturated_step_share": hand.get("saturated_step_share_max"),
                "hand_clip_step_share_max": hand.get("clip_step_share_max"),
                "ankle_saturated_step_share": ankle.get("saturated_step_share_max"),
                "delivery_ok": data.get("delivery_ok"),
            }
        modes[arm] = block
    return {
        "stage": "f4_pilot3_summary",
        "registered": verdict["registered"],
        "seed": verdict["seed"], "arms": arms, "baseline": verdict["baseline"],
        "table": table,
        "action_modes": modes,
        "action_mode_note": (
            "[확실] `det`는 관측 잡음 꺼짐 + 평균 행동(등록 판정의 동작점)이고 "
            "`stoch`는 관측 잡음 켜짐 + 표집 행동(학습과 같은 동작점)이다. "
            "두 동작점의 차이를 함께 적는다 (D416 §5)"),
        "candidate": verdict["candidate"],
        "candidate_discriminating": verdict["candidate_discriminating"],
        "two_readings_note": verdict["two_readings_note"],
        "stage2_needed": verdict["stage2_needed"],
        "failure_kind": verdict["failure_kind"],
        "forbidden_claims": verdict["forbidden_claims"],
        "final_seed_unused": True,
        "final_seed_note": ("[확실] 최종 평가 시드 20271119는 쓰지 않았다. "
                            "이 보고의 모든 수치는 검증 시드 20261119다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--arms", default=None)
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",")] if args.arms else None
    verdict = build(arms)
    report = summary(verdict)

    print(f"기준선 {verdict['baseline']} · 마진 {verdict['relative_margin']} · "
          f"시드 {verdict['seed']} · 조건 {verdict['arms']}")
    for arm in verdict["arms"]:
        print(f"\n== {arm}")
        for row in verdict["gates"][arm]:
            mark = ("통과" if row["verdict"] else
                    "탈락" if row["verdict"] is False else "판정 불가")
            need = "필수" if row["required"] else "참고"
            val = row["value"]
            vs = "없음" if val is None else f"{float(val):.5g}"
            th = "없음" if row["threshold"] is None else f"{row['threshold']:.5g}"
            extra = ""
            if row.get("interval"):
                extra = (f" CI[{row['interval']['lower']:.4f},"
                         f"{row['interval']['upper']:.4f}]")
            print(f"   {row['id']:5} {need} {mark:7} {row['metric']:34} "
                  f"{vs:>10} ≤ {th:>9} ({row['basis']}){extra}")
        s = verdict["status"][arm]
        print(f"   → 필수 깨짐 {s['broken_required'] or '없음'} "
              f"(가르는 것 {s['broken_required_discriminating'] or '없음'} · "
              f"기준선도 깨는 것 {s['broken_required_shared_with_baseline'] or '없음'})"
              f" · 판정 불가 {s['unknown_required'] or '없음'}")
    print(f"\n후보(등록대로): {verdict['candidate'] or '없음'} · "
          f"후보(가르는 관문만): {verdict['candidate_discriminating'] or '없음'}")
    print(f"2단계 필요 {verdict['stage2_needed']} · 실패 유형 "
          f"{verdict['failure_kind'] or '-'}")
    if args.write:
        VERDICT.write_text(json.dumps(verdict, indent=1, ensure_ascii=False) + "\n",
                           encoding="utf-8")
        SUMMARY.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                           encoding="utf-8")
        print(f"[f4] -> {VERDICT}\n[f4] -> {SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
