"""제안 관문을 **실제 측정에 적용**해 표로 만든다 (D410). 분석 전용 - 학습 없다.

읽는 것:
  reports/f4_safety_audit_<label>.json      관절별 토크·한계 (scripts/f4_safety_audit.py)
  reports/f4_stand_dodge_<label>.json       구간별·환경별 안전과 성능

쓰는 것:
  reports/f4_audit_gates.json / .md         관문마다 임계값·기준선 통과·후보 판정

**원래 등록 판정과 섞지 않는다** - 이 파일은 `f4_audit` 계열이고, D408·D409의
판정 파일(`f4_selection.json` · `f4_main_lastckpt_verdict.json`)은 건드리지 않는다.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_gates2 as g2   # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT_JSON = REPORTS / "f4_audit_gates.json"
OUT_MD = REPORTS / "f4_audit_gates.md"
BASELINE = "v5"
#: f4_stand_dodge 보고의 label은 감사 보고의 label과 다르다 (평가 시드가 붙는다)
STAND_DODGE_LABEL = {"v5": "v5_final20271231",
                     "f4mlast_s20271101": "f4mlast_s20271101",
                     "f4mlast_s20240312": "f4mlast_s20240312",
                     "f4mlast_s20250615": "f4mlast_s20250615"}
CANDIDATES = ("f4mlast_s20271101", "f4mlast_s20240312", "f4mlast_s20250615")
#: D412의 절대 관문 셋. 등록 파일에서 **읽는다** - 여기서 손으로 적지 않는다.
REGISTRATION = PROJECT_ROOT / "reports" / "f4" / "f4_pilot2_registration.json"
#: 감사 구간 → 관문 상태. `dodge_left`·`reversal`은 구동 구간부터 재므로 회피다.
AUDIT_PHASE = {"stand": "stand", "dodge_left": "dodge", "reversal": "dodge"}


def load(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


AUDIT_SUFFIX = {"value": ""}


def audit_of(label: str):
    return load(REPORTS / f"f4_safety_audit_{label}{AUDIT_SUFFIX['value']}.json")


def stand_dodge_of(label: str):
    name = STAND_DODGE_LABEL.get(label, label)
    return load(REPORTS / f"f4_stand_dodge_{name}.json")


def group_saturation(audit, stage: str, groups) -> float | None:
    """그 구간에서 묶음 안 관절의 **포화 스텝 비율의 최대**. 없으면 None."""
    if audit is None:
        return None
    segment = next((s for s in audit["segments"] if s["stage"] == stage), None)
    if segment is None:
        return None
    values = [j["saturated_step_share"] for j in segment["per_joint"]
              if g2.joint_group(j["name"]) in groups]
    return max(values) if values else None


def soft_out_by_group(audit, stage: str, groups) -> float | None:
    """묶음 안 관절의 연한 위치 한계 밖 비율의 **최대**.

    손 관절을 섞으면 어떤 정책에서도 1.0이 되어 가르지 못한다 - 그래서 묶음을
    받는다 (D410 측정으로 확인).
    """
    if audit is None:
        return None
    segment = next((s for s in audit["segments"] if s["stage"] == stage), None)
    if segment is None:
        return None
    values = [j["soft_limit_out_share"] for j in segment["per_joint"]
              if g2.joint_group(j["name"]) in groups]
    return max(values) if values else None


def registered_airborne(label: str) -> float | None:
    """등록된 계측기가 센 **30 s 창의 동시 공중 표본 수** (기준 ③의 그 양).

    `f4_stand_dodge`의 `airborne_longest_ms`와 **다른 양**이다 - 섞으면 안 된다.
    """
    sources = [PROJECT_ROOT / "results" / "f1" / "f1_v5_verdict.json",
               REPORTS / "f4" / "f4_main_lastckpt_verdict.json"]
    wanted = {"v5": "v5_seed20250615"}.get(label, label)
    for path in sources:
        data = load(path)
        if data is None:
            continue
        for row in data.get("rows") or []:
            if row.get("label") == wanted:
                return (row.get("measurements") or {}).get(
                    "standing", {}).get("both_feet_airborne_count")
    return None


def joint_group_max(audit, groups, key: str) -> float | None:
    """모든 구간·그 묶음 안 관절에 걸친 `key`의 최대. 없으면 None (규칙 5)."""
    if audit is None:
        return None
    values = []
    for segment in audit["segments"]:
        for joint in segment["per_joint"]:
            if g2.joint_group(joint["name"]) in groups and key in joint:
                values.append(joint[key])
    return max(values) if values else None


def knee_physical_limit(audit) -> float | None:
    """자산의 무릎 관절 위치 한계 가운데 **절대값이 큰 쪽**."""
    if audit is None:
        return None
    knees = [j for j in audit["setup"]["joints"] if "knee" in j["name"]]
    if not knees:
        return None
    return max(max(abs(j["hard_lower_rad"]), abs(j["hard_upper_rad"])) for j in knees)


def stage_median(report, stage: str, key: str) -> float | None:
    if report is None:
        return None
    row = (report.get("rows") or {}).get(stage)
    if not row:
        return None
    values = (row.get("safety") or {}).get(key) or row.get(key)
    if not values:
        return None
    return round(st.median(values), 6)


def dodge_median(report, key: str) -> float | None:
    """좌·우 회피와 반전을 합친 중앙값 - 회피 상태의 대표값."""
    if report is None:
        return None
    pooled: list[float] = []
    for stage in ("dodge_left", "dodge_right", "reversal"):
        row = (report.get("rows") or {}).get(stage) or {}
        values = (row.get("safety") or {}).get(key) or row.get(key)
        if values:
            pooled.extend(values)
    return round(st.median(pooled), 6) if pooled else None


def measure(label: str) -> dict:
    """한 정책의 관문별 측정값을 모은다."""
    audit = audit_of(label)
    report = stand_dodge_of(label)
    stand_row = (report or {}).get("rows", {}).get("stand30") or {}
    travel = stand_row.get("foot_travel_m") or []
    runaway = g2.runaway_share(travel) if travel else {"share": None}
    airborne = stand_row.get("airborne_longest_ms") or []
    falls: list[float] = []
    for stage in ("dodge_left", "dodge_right", "reversal"):
        row = (report or {}).get("rows", {}).get(stage) or {}
        falls.extend(row.get("fell") or [])
    recover = ((report or {}).get("metrics", {}).get("복귀", {})
               .get("recovery_to_standstill_s") or {})
    return {
        "label": label,
        "stand": {
            "knee_abs_max_rad": stage_median(report, "stand30", "knee_abs_max_rad"),
            "root_z_min_m": stage_median(report, "stand30", "root_z_min_m"),
            # 등록 기준 ③의 동시 공중은 **스텝 수**다. 여기서는 최장 구간이 0 ms인지로
            # 본다 - 환경별 배열이 있는 양이 그것뿐이다 `[확실]`.
            "both_feet_airborne_count": registered_airborne(label),
            "airborne_longest_ms_median": (None if not airborne
                                           else round(st.median(airborne), 4)),
            "balance_soft_limit_out_share": soft_out_by_group(
                audit, "stand", g2.BALANCE_GROUPS),
            "runaway_share": runaway.get("share"),
            "runaway": runaway,
        },
        "dodge": {
            "knee_abs_max_rad": dodge_median(report, "knee_abs_max_rad"),
            "root_z_min_m": dodge_median(report, "root_z_min_m"),
            "tilt_max_deg": dodge_median(report, "tilt_max_deg"),
            "balance_soft_limit_out_share": max(
                (v for v in (soft_out_by_group(audit, s, g2.BALANCE_GROUPS)
                             for s in ("dodge_left", "reversal"))
                 if v is not None), default=None),
        },
        "any": {
            "ankle_saturated_share": max(
                (v for v in (group_saturation(audit, s, ("ankle",))
                             for s in AUDIT_PHASE) if v is not None), default=None),
            "balance_saturated_share": max(
                (v for v in (group_saturation(audit, s, g2.BALANCE_GROUPS)
                             for s in AUDIT_PHASE) if v is not None), default=None),
            "finger_saturated_share": max(
                (v for v in (group_saturation(audit, s, ("finger",))
                             for s in AUDIT_PHASE) if v is not None), default=None),
            "hand_soft_limit_out_share": max(
                (v for v in (soft_out_by_group(audit, s, ("finger",))
                             for s in AUDIT_PHASE) if v is not None), default=None),
            # D412의 절대 관문이 보는 세 양
            "finger_longest_saturated_run_ms": joint_group_max(
                audit, ("finger",), "longest_saturated_run_ms"),
            "hand_target_excess_max_rad": joint_group_max(
                audit, ("finger",), "target_excess_max_rad"),
            "balance_target_excess_max_rad": joint_group_max(
                audit, g2.BALANCE_GROUPS, "target_excess_max_rad"),
            "non_finite_target_share": joint_group_max(
                audit, tuple(g2.JOINT_GROUPS), "non_finite_target_share"),
            # 단단한 한계는 이 판에서 재지 않았다 - 모른다 (규칙 5)
            "hard_limit_out_share": None,
            "fall_rate": (None if not falls
                          else round(sum(1 for v in falls if v) / len(falls), 6)),
        },
        "recover": {"recovery_fail_rate": recover.get("fail_rate")},
        "knee_physical_limit_rad": knee_physical_limit(audit),
    }


def absolute_gates_from_registration():
    """등록된 절대 관문 T3a·T3b·A1m을 읽어 온다. 등록이 없으면 빈 목록이다."""
    data = load(REGISTRATION)
    if data is None:
        return []
    return [g for g in data.get("gates") or []
            if g.get("id") in ("T3a", "T3b", "A1m")]


def build(baseline: str = BASELINE, candidates=CANDIDATES) -> dict:
    global BASELINE, CANDIDATES          # noqa: PLW0603
    BASELINE, CANDIDATES = baseline, tuple(candidates)
    measured = {label: measure(label)
                for label in (baseline, *candidates)}
    rows = []
    for gate in g2.PROPOSED_GATES:
        phase, quantity = gate["phase"], gate["quantity"]
        def value_of(label, phase=phase, quantity=quantity):
            return measured[label].get(phase, {}).get(quantity)
        rows.append({
            "gate": gate,
            "baseline": value_of(baseline),
            "physical_limit": measured[baseline].get("knee_physical_limit_rad"),
            "candidates": {c: value_of(c) for c in candidates},
        })
    # D412의 절대 관문을 **등록대로** 더한다 - 기준선 값에서 만들지 않는다
    for extra in absolute_gates_from_registration():
        gate = {"id": extra["id"], "phase": extra["phase"],
                "quantity": extra["quantity"], "basis": "등록기준",
                "threshold": extra["threshold"], "lower_is_better": True,
                "why": extra["why"]}
        rows.append({
            "gate": gate,
            "baseline": measured[baseline]["any"].get(extra["quantity"]),
            "candidates": {c: measured[c]["any"].get(extra["quantity"])
                           for c in candidates},
        })
    table = g2.gate_table(rows)
    usable = g2.selection_gates(table)
    return {
        "stage": "f4_audit_gates",
        "registered": "D410 (동작별 관문 **제안** - 기존 등록 기준은 그대로 둔다)",
        "baseline": BASELINE,
        "candidates": list(CANDIDATES),
        "measured": measured,
        "gates": table,
        "usable_selection_gates": usable,
        "progress_gates": g2.progress_gates(table),
        "useless_gates": g2.useless_gates(table),
        "note": ("[확실] 기준선 v5가 통과하지 못하는 관문은 **선정 관문으로 "
                 "제안하지 않는다** (D409의 교훈). 이 파일은 `f4_audit` 계열이고 "
                 "D408·D409의 등록 판정과 섞지 않는다"),
    }


def render(payload: dict) -> str:
    lines = ["# 동작별 관문 제안의 적용 결과 (D410)", "",
             f"기준선 `{payload['baseline']}` · 후보 "
             + " · ".join(f"`{c}`" for c in payload["candidates"]), "",
             "| id | 상태 | 양 | 근거 | 임계값 | 기준선 | 기준선 통과 | "
             + " | ".join(c.replace("f4mlast_s", "s") for c in payload["candidates"])
             + " | 구실 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    def fmt(v, nd=4):
        if v is None:
            return "—"
        if isinstance(v, bool):
            return "통과" if v else "**탈락**"
        return f"{float(v):.{nd}f}"
    for row in payload["gates"]:
        lines.append(
            f"| {row['id']} | {row['phase']} | `{row['quantity']}` | {row['basis']} | "
            f"{fmt(row['threshold'])} | {fmt(row['baseline'])} | "
            f"{fmt(row['baseline_passes'])} | "
            + " | ".join(fmt(row["candidates"].get(c))
                         for c in payload["candidates"])
            + f" | {row['role']} |")
    lines += ["", "**선정관문** (기준선이 통과 → 후보의 퇴화를 잡는다): "
              + (", ".join(payload["usable_selection_gates"]) or "없음"),
              "", "**진전관문** (기준선이 떨어지고 후보가 통과 → 개선을 보인다): "
              + (", ".join(payload["progress_gates"]) or "없음"),
              "", "**쓸모없는 관문** (참고로만 적는다): "
              + (", ".join(payload["useless_gates"]) or "없음"), ""]
    for row in payload["gates"]:
        lines.append(f"- **{row['id']}** (`{row['quantity']}`, {row['phase']}): "
                     f"{row['why']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="제안 관문 적용 (D410)")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--candidates", default=",".join(CANDIDATES))
    parser.add_argument("--out-stem", default="f4_audit_gates")
    parser.add_argument("--stand-dodge-suffix", default="",
                        help="구간 평가 보고 label에 붙는 꼬리 (예: _val20261119)")
    args = parser.parse_args(argv)
    AUDIT_SUFFIX["value"] = args.stand_dodge_suffix
    if args.stand_dodge_suffix:
        STAND_DODGE_LABEL.clear()
        for label in [args.baseline, *args.candidates.split(",")]:
            STAND_DODGE_LABEL[label] = f"{label}{args.stand_dodge_suffix}"
    payload = build(args.baseline, tuple(args.candidates.split(",")))
    body = render(payload)
    print(body)
    if args.write:
        out_json = REPORTS / f"{args.out_stem}.json"
        out_md = REPORTS / f"{args.out_stem}.md"
        out_json.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        out_md.write_text(body, encoding="utf-8")
        print(f"[f4] -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
