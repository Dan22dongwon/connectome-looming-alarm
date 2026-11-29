"""세 시드의 최종 평가를 **한 표**로 접는다 (D408 ㅅ, 지시서 §5·§8).

무엇을 지키는가 `[확실]`:

- **시드마다** 값을 적고, 그 위에 **평균과 표본 분산**을 적는다. 시드 하나를 골라
  전체 성공을 주장하지 않는다.
- 발 이동은 **평균·중앙값·p95를 따로** 적는다 (세 지표가 다른 방향을 가리킨 적이 있다).
- 작은 차를 유의한 개선으로 **단정하지 않는다** - `f4_logic.difference_reading`이
  시드 사이 흩어짐과 견주어 "구분되지 않는다"까지만 적는다.
- 기준선은 **같은 평가 시드에서 다시 잰 v5**다 (초기 상태·명령 계획이 같다).

    env -u PYTHONPATH .venv/bin/python scripts/f4_seed_summary.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_compare as cmp         # noqa: E402
from scripts import f4_logic as f4            # noqa: E402

REGISTRATION = PROJECT_ROOT / "reports" / "f4" / "f4_main_registration.json"
SELECTION = PROJECT_ROOT / "reports" / "f4" / "f4_selection.json"
OUT_JSON = PROJECT_ROOT / "reports" / "f4" / "f4_seed_summary.json"
OUT_MD = PROJECT_ROOT / "reports" / "f4" / "f4_seed_summary.md"
DOC = PROJECT_ROOT / "docs" / "f4_stand_to_dodge.md"
BEGIN = "<!-- GENERATED:f4-main -->"
END = "<!-- /GENERATED:f4-main -->"
#: `[확실]` 등록 규칙이 아무 후보도 고르지 않았을 때 쓰는 **기술적** 표.
#: 체크포인트는 검증 결과를 보고 고른 것이 **아니라** 사전에 고정된 규칙
#: — 학습 **마지막** 체크포인트 — 으로 정해진다. 그래서 검증/평가 분리를
#: 깨지 않는다. 이 표의 숫자로 성공을 주장하지 않는다 (지시서 §5·§6).
DESC_LABEL = "f4mlast_s{seed}"
DESC_ITERATION = 9998
OUT_JSON_DESC = PROJECT_ROOT / "reports" / "f4" / "f4_lastckpt_summary.json"
OUT_MD_DESC = PROJECT_ROOT / "reports" / "f4" / "f4_lastckpt_summary.md"
BEGIN_DESC = "<!-- GENERATED:f4-lastckpt -->"
END_DESC = "<!-- /GENERATED:f4-lastckpt -->"
VERDICT_DESC = PROJECT_ROOT / "reports" / "f4" / "f4_main_lastckpt_verdict.json"

#: `[확실]` 세 통계를 **따로** 적어야 하는 칸 (지시서 §4). 나머지는 중앙값으로 읽는다.
THREE_STATISTICS = ("foot_travel_m",)
STATISTICS = ("mean", "median", "p95")


def load(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"파일이 없다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def metrics_of(label: str):
    path = PROJECT_ROOT / "reports" / f"f4_stand_dodge_{label}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cell(report, group: str, name: str):
    if report is None:
        return None
    block = (report.get("metrics") or {}).get(group) or {}
    found = block.get(name)
    return found if isinstance(found, dict) else None


def build(descriptive: bool = False) -> dict:
    reg = load(REGISTRATION)
    selection = load(SELECTION) if SELECTION.is_file() else None
    final_seed = int(reg["evaluation"]["final_seed"])
    seeds = [int(s) for s in reg["scope"]["seeds"]]
    baseline = metrics_of(f"v5_final{final_seed}")
    per_seed_reports = {}
    for seed in seeds:
        chosen = None
        if selection is not None:
            chosen = selection["per_seed"].get(str(seed), {}).get(
                "pick", {}).get("chosen_iteration")
        if descriptive:
            # 고른 것이 아니다 - 사전에 고정된 "마지막 체크포인트"다 `[확실]`.
            per_seed_reports[seed] = {
                "chosen_iteration": DESC_ITERATION,
                "selected_by_registered_rule": chosen is not None,
                "report": metrics_of(DESC_LABEL.format(seed=seed)),
            }
        else:
            per_seed_reports[seed] = {
                "chosen_iteration": chosen,
                "report": metrics_of(f"f4m_s{seed}_final") if chosen is not None else None,
            }

    rows = []
    for group, name, lower, unit in cmp.TABLE_ROWS:
        statistics = STATISTICS if name in THREE_STATISTICS else ("median",)
        base_cell = cell(baseline, group, name)
        entry = {"group": group, "metric": name, "unit": unit,
                 "lower_is_better": lower, "statistics": {}}
        for statistic in statistics:
            per_seed = {}
            for seed in seeds:
                found = cell(per_seed_reports[seed]["report"], group, name)
                per_seed[str(seed)] = None if found is None else found.get(statistic)
            across = f4.spread(per_seed.values())
            before = None if base_cell is None else base_cell.get(statistic)
            entry["statistics"][statistic] = {
                "baseline_v5": before,
                "per_seed": per_seed,
                "across_seeds": across,
                "reading": f4.difference_reading(before, across["mean"],
                                                 lower_is_better=lower,
                                                 spread_sd=across["sd"]),
            }
        rows.append(entry)

    # 실패율은 따로 적는다 - 평균만 보면 새 실패가 숨는다 (D407의 교훈)
    failure_rows = []
    for group, name in (("정지", "standstill_reached_s"),
                        ("복귀", "recovery_to_standstill_s"),
                        ("회피", "clear_0p22_s"), ("회피", "clear_0p37_s")):
        base_cell = cell(baseline, group, name)
        per_seed = {}
        for seed in seeds:
            found = cell(per_seed_reports[seed]["report"], group, name)
            per_seed[str(seed)] = None if found is None else found.get("fail_rate")
        failure_rows.append({
            "group": group, "metric": name,
            "baseline_v5": None if base_cell is None else base_cell.get("fail_rate"),
            "per_seed": per_seed,
            "across_seeds": f4.spread(per_seed.values()),
        })

    safety_problems = {}
    for seed in seeds:
        report = per_seed_reports[seed]["report"]
        block = ((report or {}).get("metrics") or {}).get("안전") or {}
        safety_problems[str(seed)] = block.get("posture_problems")
    base_safety = ((baseline or {}).get("metrics") or {}).get("안전") or {}

    verdict_path = (VERDICT_DESC if descriptive
                    else PROJECT_ROOT / "reports" / "f4" / "f4_main_verdict.json")
    verdict = (json.loads(verdict_path.read_text(encoding="utf-8"))
               if verdict_path.is_file() else None)

    runtimes = {}
    for seed in seeds:
        train = PROJECT_ROOT / "runs" / f"f4_main_phase3_seed{seed}" / "train.json"
        if train.is_file():
            payload = json.loads(train.read_text(encoding="utf-8"))
            runtimes[str(seed)] = {
                "runtime_s": payload.get("runtime_s"),
                "runtime_h": (None if payload.get("runtime_s") is None
                              else round(float(payload["runtime_s"]) / 3600.0, 4)),
                "iterations": payload.get("iterations"),
                "num_envs": payload.get("num_envs"),
                "last_checkpoint_sha256": payload.get("last_checkpoint_sha256"),
            }
    total_s = sum(v["runtime_s"] for v in runtimes.values()
                  if v.get("runtime_s") is not None)

    return {
        "stage": "f4_lastckpt_summary" if descriptive else "f4_seed_summary",
        "descriptive_not_selected": descriptive,
        "registered": "D408 (본학습 조건·선택·보고 규칙)",
        "final_seed": final_seed,
        "baseline_label": f"v5_final{final_seed}",
        "baseline_present": baseline is not None,
        "seeds": seeds,
        "chosen": {str(s): per_seed_reports[s]["chosen_iteration"] for s in seeds},
        "n_seeds_reported": sum(1 for s in seeds
                                if per_seed_reports[s]["report"] is not None),
        "rows": rows,
        "failure_rates": failure_rows,
        "safety": {"per_seed_posture_problems": safety_problems,
                   "baseline_posture_problems": base_safety.get("posture_problems"),
                   "rule": reg.get("safety_rule")},
        "registered_verdict": verdict,
        "training_cost": {"per_seed": runtimes, "total_s": total_s,
                          "total_h": round(total_s / 3600.0, 4) if total_s else None,
                          "estimate": reg.get("cost_estimate")},
        "reporting_rule": reg.get("reporting_rule"),
        "note": ("[확실] 기준선은 **같은 평가 시드에서 다시 잰 v5**다. 발 이동은 평균·"
                 "중앙값·p95를 따로 적었다. 작은 차는 시드 사이 흩어짐과 견주어 "
                 "'구분되지 않는다'까지만 적는다"),
    }


def render(payload: dict) -> str:
    seeds = [str(s) for s in payload["seeds"]]
    descriptive = bool(payload.get("descriptive_not_selected"))
    lines = [BEGIN_DESC if descriptive else BEGIN, "",
             f"평가 시드 **{payload['final_seed']}** · 기준선 "
             f"`{payload['baseline_label']}`(같은 시드에서 다시 잰 v5) · "
             "생성 `scripts/f4_seed_summary.py`", ""]
    if descriptive:
        lines += ["> **이 표는 등록 규칙이 고른 정책의 평가가 아니다** `[확실]`. "
                  "등록 관문은 세 시드의 후보 아홉 **모두**를 떨어뜨렸고 "
                  "(`reports/f4/f4_selection.json`), 관문을 낮추지 않았다. "
                  f"아래는 사전에 고정된 규칙 — 학습 **마지막** 체크포인트(반복 "
                  f"{DESC_ITERATION}) — 를 평가 시드에서 잰 **기술적 측정**이다. "
                  "검증 결과를 보고 고른 것이 아니므로 검증/평가 분리는 깨지지 "
                  "않지만, 이 숫자로 본학습의 성공을 주장하지 않는다.", ""]
    chosen = payload["chosen"]
    lines.append("고른 체크포인트: " + " · ".join(
        f"시드 {s} → {'it' + str(chosen[s]) if chosen.get(s) is not None else '**선택 없음**'}"
        for s in seeds))
    lines.append("")
    head = ("| 묶음 | 지표 | 통계 | 단위 | v5 | "
            + " | ".join(f"시드 {s}" for s in seeds)
            + " | 세 시드 평균 (표준편차) | 읽기 |")
    lines.append(head)
    lines.append("|---|---|---|---|---|" + "---|" * (len(seeds) + 2))
    for row in payload["rows"]:
        arrow = "↓" if row["lower_is_better"] else "↑"
        for statistic, block in row["statistics"].items():
            across = block["across_seeds"]
            cells = [cmp.fmt(block["per_seed"].get(s)) for s in seeds]
            sd = "—" if across["sd"] is None else cmp.fmt(across["sd"], 5)
            lines.append(
                f"| {row['group']} | `{row['metric']}` {arrow} | {statistic} | "
                f"{row['unit']} | {cmp.fmt(block['baseline_v5'])} | "
                + " | ".join(cells)
                + f" | {cmp.fmt(across['mean'])} ({sd}) | {block['reading']} |")
    lines += ["", "**실패율** (0으로 메우지 않는다 - 평균만 보면 새 실패가 숨는다):", "",
              "| 묶음 | 지표 | v5 | " + " | ".join(f"시드 {s}" for s in seeds) + " |",
              "|---|---|---|" + "---|" * len(seeds)]
    for row in payload["failure_rates"]:
        lines.append(f"| {row['group']} | `{row['metric']}` | "
                     + cmp.fmt(row["baseline_v5"], 5) + " | "
                     + " | ".join(cmp.fmt(row["per_seed"].get(s), 5) for s in seeds)
                     + " |")
    lines.append("")
    safety = payload["safety"]
    lines.append("**안전성 — 등록 자세 한계(D247) 위반**: v5 "
                 + (str(safety["baseline_posture_problems"]) or "—"))
    for seed in seeds:
        problems = safety["per_seed_posture_problems"].get(seed)
        lines.append(f"- 시드 {seed}: "
                     + ("확인할 수 없다 (보고 없음)" if problems is None
                        else ("위반 없음" if not problems else "**" + "; ".join(problems) + "**")))
    cost = payload["training_cost"]
    lines += ["", "**실제 GPU 사용시간**: "
              + " · ".join(f"시드 {s} {cmp.fmt(v.get('runtime_h'), 4)} h"
                           for s, v in cost["per_seed"].items())
              + f" · **합계 {cmp.fmt(cost.get('total_h'), 4)} h**"
              + (f" (등록 추정 {cost['estimate']['lower_bound_h']} h/시드)"
                 if cost.get("estimate") else "")]
    verdict = payload.get("registered_verdict")
    if verdict:
        lines += ["", "**등록 수용 기준(①~④·⑥)별 통과 여부** — "
                  "`scripts/f1_v2_check.py`가 등록된 계측기로 판정한 것이다:", "",
                  "| 정책 | " + " | ".join(("① T05", "② 비우는 시간", "③ 정지 모드",
                                            "④ 회피 중 균형", "⑥ 자세", "전체"))
                  + " |", "|---|---|---|---|---|---|---|"]
        for row in verdict.get("rows") or []:
            crit = (row.get("verdict") or {}).get("criteria") or {}
            def mark(value):
                return {True: "통과", False: "**탈락**", None: "판정 불가"}[value]
            lines.append(f"| {row.get('label')} | "
                         + " | ".join(mark(crit.get(k)) for k in
                                      ("① T05", "② 비우는 시간", "③ 정지 모드",
                                       "④ 회피 중 균형", "⑥ 자세"))
                         + f" | {mark((row.get('verdict') or {}).get('passed'))} |")
    lines += ["", END_DESC if descriptive else END]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="세 시드 최종 요약 (D408)")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--descriptive-last", action="store_true",
                        help="등록 규칙이 아무것도 고르지 않았을 때, 사전에 고정된 "
                             "마지막 체크포인트를 평가 시드에서 잰 기술적 표를 만든다")
    args = parser.parse_args(argv)
    payload = build(descriptive=args.descriptive_last)
    body = render(payload)
    print(body)
    if args.write:
        out_json = OUT_JSON_DESC if args.descriptive_last else OUT_JSON
        out_md = OUT_MD_DESC if args.descriptive_last else OUT_MD
        begin = BEGIN_DESC if args.descriptive_last else BEGIN
        end = END_DESC if args.descriptive_last else END
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        out_md.write_text(body, encoding="utf-8")
        text = DOC.read_text(encoding="utf-8")
        if begin in text and end in text:
            DOC.write_text(text.split(begin)[0] + body + text.split(end)[1],
                           encoding="utf-8")
            print(f"[f4] 문서 블록 교체: {DOC}")
        print(f"[f4] -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
