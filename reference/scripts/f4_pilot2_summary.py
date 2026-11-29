"""파일럿 2차 결과를 한 파일로 접는다 (D412 §6·§7). 분석 전용.

**검증 시드 자료만** 쓴다 - 등록 규칙이 아무 조건도 고르지 않았으므로 최종 평가
시드(20271119)는 **쓰지 않고 남겨 둔다**. 고르지 않은 조건에 한 번뿐인 자료를
쓰면 그 자료가 못 쓰게 된다.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_gates2 as g2           # noqa: E402
from scripts import f4_reward_plan2 as plan    # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT_JSON = REPORTS / "f4" / "f4_pilot2_summary.json"
OUT_MD = REPORTS / "f4" / "f4_pilot2_summary.md"
ARMS = ("P0", "P1", "P2", "P3", "P4", "P5")
SUFFIX = "_val20261119"
BASELINE = "P0"

#: `[확실]` 지시서 §6이 견주라고 한 것들. (묶음, 이름, 통계, 단위, 낮을수록 좋은가)
TABLE = (
    ("정지", "foot_travel_m", "mean", "m", True),
    ("정지", "foot_travel_m", "median", "m", True),
    ("정지", "foot_travel_m", "p95", "m", True),
    ("정지", "standstill_reached_s", "median", "s", True),
    ("정지", "standstill_reached_s", "fail_rate", "비율", True),
    ("정지", "foot_contact_keep_rate", "median", "비율", False),
    ("초기 이동", "first_command_to_2cm_s", "median", "s", True),
    ("회피", "clear_0p22_s", "median", "s", True),
    ("회피", "clear_0p22_s", "p95", "s", True),
    ("회피", "clear_0p37_s", "median", "s", True),
    ("균형", "reversal_clear_0p22_s", "median", "s", True),
    ("균형", "fall_rate", "mean", "비율", True),
    ("균형", "reversal_fall_rate", "mean", "비율", True),
    ("복귀", "recovery_to_standstill_s", "median", "s", True),
    ("복귀", "recovery_to_standstill_s", "fail_rate", "비율", True),
    ("종합", "false_alarm_travel_m", "median", "m", True),
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def report(arm: str):
    return load(REPORTS / f"f4_stand_dodge_{arm}{SUFFIX}.json")


def audit(arm: str):
    return load(REPORTS / f"f4_safety_audit_{arm}{SUFFIX}.json")


def cell(arm: str, group: str, name: str, statistic: str):
    data = report(arm)
    if data is None:
        return None
    block = ((data.get("metrics") or {}).get(group) or {}).get(name)
    return block.get(statistic) if isinstance(block, dict) else None


def runaway(arm: str):
    data = report(arm)
    if data is None:
        return {"n_runaway": None}
    travel = (data.get("rows", {}).get("stand30") or {}).get("foot_travel_m") or []
    return g2.runaway_share(travel) if travel else {"n_runaway": None}


def joint_rows(arm: str):
    """묶음별 포화·초과량. 어느 관절이 무엇을 했는지 남긴다."""
    data = audit(arm)
    if data is None:
        return None
    out = {}
    for group in ("ankle", "leg", "waist", "arm", "finger"):
        values = {"saturated_step_share": [], "longest_saturated_run_ms": [],
                  "target_excess_max_rad": []}
        for segment in data["segments"]:
            for joint in segment["per_joint"]:
                if g2.joint_group(joint["name"]) != group:
                    continue
                for key in values:
                    if key in joint:
                        values[key].append(joint[key])
        out[group] = {k: (max(v) if v else None) for k, v in values.items()}
    return out


def build() -> dict:
    curves = load(REPORTS / "f4" / "f4_pilot2_curves.json") or {}
    table = []
    for group, name, statistic, unit, lower in TABLE:
        values = {arm: cell(arm, group, name, statistic) for arm in ARMS}
        base = values[BASELINE]
        reading = {}
        for arm in ARMS:
            if arm == BASELINE:
                continue
            value = values[arm]
            if base is None or value is None:
                reading[arm] = "견줄 수 없다"
            elif base == 0.0:
                reading[arm] = ("같다 (기준선 0)" if value == 0.0
                                else f"기준선이 0이라 비를 낼 수 없다 (값 {value:.5g})")
            else:
                ratio = value / base
                better = (ratio < 1.0) if lower else (ratio > 1.0)
                reading[arm] = (f"{'좋아졌다' if better else '나빠졌다'} "
                                f"(×{ratio:.3f})")
        table.append({"group": group, "metric": name, "statistic": statistic,
                      "unit": unit, "lower_is_better": lower,
                      "values": values, "reading": reading})
    return {
        "stage": "f4_pilot2_summary",
        "registered": "D412 (§6 비교 · §7 정지 조건)",
        "seed_used": "검증 시드 20261119만",
        "final_seed_unused": True,
        "final_seed_note": ("[확실] 등록 규칙이 아무 조건도 고르지 않았으므로 최종 "
                            "평가 시드 20271119는 **쓰지 않고 남겼다**. 고르지 않은 "
                            "조건에 한 번뿐인 자료를 쓰면 그 자료를 잃는다"),
        "arms": list(ARMS), "baseline": BASELINE,
        "table": table,
        "runaway": {arm: runaway(arm) for arm in ARMS},
        "joints": {arm: joint_rows(arm) for arm in ARMS},
        "training": {arm: {"iterations": (curves.get(arm) or {}).get("n"),
                           "reward_last50": (curves.get(arm) or {}).get(
                               "reward_last50"),
                           "a1_episode_last": (curves.get(arm) or {}).get("a1_last")}
                     for arm in ARMS},
        "selection": load(REPORTS / "f4" / "f4_pilot2_selection.json"),
        "gates": load(REPORTS / "f4_audit_gates_pilot2.json"),
        "stop_conditions": list(
            (load(REPORTS / "f4" / "f4_pilot2_registration.json") or {})
            .get("stop_conditions") or []),
        "success_conditions": [list(c) for c in plan.SUCCESS_CONDITIONS],
        "note": ("[확실] 6조건 × 1시드다 - 일반적 성능 우월성을 확정하지 않는다. "
                 "목표 초과량 감소만으로 성공으로 판정하지 않는다"),
    }


def render(payload: dict) -> str:
    arms = payload["arms"]
    lines = ["# 파일럿 2차 결과 (D412)", "",
             f"**{payload['seed_used']}** · 기준선 `{payload['baseline']}`"
             " (같은 추가 예산을 받은 통제 조건)", "",
             f"> {payload['final_seed_note']}", "",
             "| 묶음 | 지표 | 통계 | 단위 | " + " | ".join(arms) + " |",
             "|---|---|---|---|" + "---|" * len(arms)]
    for row in payload["table"]:
        def fmt(v):
            return "—" if v is None else f"{float(v):.5g}"
        arrow = "↓" if row["lower_is_better"] else "↑"
        lines.append(f"| {row['group']} | `{row['metric']}` {arrow} | "
                     f"{row['statistic']} | {row['unit']} | "
                     + " | ".join(fmt(row["values"].get(a)) for a in arms) + " |")
    lines += ["", "**폭주 환경** (30 s 창 발 이동 > 0.1 m):", "",
              "| 조건 | 폭주 수 / 256 | 비율 | 최악 (m) | 폭주 뺀 평균 (m) |",
              "|---|---|---|---|---|"]
    for arm in arms:
        block = payload["runaway"][arm]
        lines.append(f"| {arm} | {block.get('n_runaway')} | "
                     f"{block.get('share')} | {block.get('worst_m')} | "
                     f"{block.get('mean_excluding_runaway')} |")
    lines += ["", "**관절 묶음별 안전** (모든 구간에 걸친 최대):", "",
              "| 조건 | 손가락 포화 | 손가락 최장(ms) | 발목 포화 | 다리 포화 | "
              "손 목표 초과(rad) | 균형 목표 초과(rad) |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        j = payload["joints"][arm] or {}
        def g(group, key):
            v = (j.get(group) or {}).get(key)
            return "—" if v is None else f"{v:.5g}"
        lines.append(f"| {arm} | {g('finger','saturated_step_share')} | "
                     f"{g('finger','longest_saturated_run_ms')} | "
                     f"{g('ankle','saturated_step_share')} | "
                     f"{g('leg','saturated_step_share')} | "
                     f"{g('finger','target_excess_max_rad')} | "
                     f"{g('ankle','target_excess_max_rad')} |")
    pick = (payload.get("selection") or {}).get("pick") or {}
    lines += ["", f"**등록 규칙의 선택**: {pick.get('chosen') or '**선택 없음**'} — "
              f"{pick.get('reason', '')}", ""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="파일럿 2차 요약 (D412)")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    body = render(payload)
    print(body)
    if args.write:
        OUT_JSON.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        OUT_MD.write_text(body, encoding="utf-8")
        print(f"[f4] -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
