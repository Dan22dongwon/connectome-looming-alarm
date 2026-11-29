"""파일럿 2차의 **선정 규칙**과 그 적용 (D412 §6).

언제 정했는가 `[확실]`: 이 규칙은 **파일럿 평가가 하나도 없는 때** 고정했다
(학습은 돌고 있었고 평가 보고는 아직 없었다). D412의 첫 등록 파일에 선정 점수를
적지 않은 것은 내 빠뜨림이고, 그 사실을 숨기지 않고 여기에 적는다 - 규칙 자체는
**어떤 파일럿 결과도 보기 전에** 정했다.

규칙 (세 단계):

1. **자격**: 등록된 관문을 **모두** 통과해야 한다. 물리 안전 한계(절대 관문)는
   마진으로 완화하지 않는다. 퇴화 관문(상대)은 **P0 대비 1.10**으로 본다 -
   v5가 아니라 P0다. 여섯 조건이 같은 예산을 더 받았으므로 그 효과를 통제하는
   기준선이 P0이기 때문이다 (지시서 §5). v5 대비도 **함께 적되** 자격에는 쓰지 않는다.
2. **순위**: 자격을 갖춘 조건 가운데 **주 지표**(손 관절 목표 초과량 최대)가 가장
   작은 것. 관문을 먼저 통과해야 하므로 "목표 초과량 감소만으로 성공 판정"이
   되지 않는다 (지시서 §6).
3. **동점**: 0.22 m 회피 시간 중앙값이 짧은 것. 그래도 같으면 **선택 없음**이다.

자격을 갖춘 조건이 없으면 **선택 없음**이고, 관문을 낮추지 않는다. 그 경우 최종
평가 시드에서는 기준선만 재고 어떤 조건도 재지 않는다.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_gates2 as g2           # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
REGISTRATION = REPORTS / "f4" / "f4_pilot2_registration.json"
RULE_OUT = REPORTS / "f4" / "f4_pilot2_selection_rule.json"
OUT = REPORTS / "f4" / "f4_pilot2_selection.json"

ARMS = ("P0", "P1", "P2", "P3", "P4", "P5")
#: `[확실]` 자격 판정의 기준선 - **P0**이다 (같은 예산을 통제한다).
ELIGIBILITY_BASELINE = "P0"
#: `[확실]` 주 지표와 동점 가름.
PRIMARY = "hand_target_excess_max_rad"
TIEBREAK = ("회피", "clear_0p22_s", "median")

SELECTION_RULE = {
    "fixed_when": "파일럿 평가가 하나도 없는 때 (학습 중, 평가 보고 0건)",
    "disclosure": ("D412의 첫 등록 파일에 선정 점수를 적지 않은 것은 빠뜨림이다. "
                   "규칙은 어떤 파일럿 결과도 보기 전에 정했고, 그 사실을 적는다"),
    "steps": [
        "① 자격: 등록 관문을 모두 통과 (절대 관문은 마진으로 완화하지 않는다, "
        "상대 관문은 P0 대비 1.10)",
        f"② 순위: 자격을 갖춘 것 가운데 {PRIMARY}가 가장 작은 것",
        "③ 동점: 0.22 m 회피 시간 중앙값이 짧은 것. 그래도 같으면 선택 없음",
    ],
    "eligibility_baseline": ELIGIBILITY_BASELINE,
    "eligibility_baseline_why": ("여섯 조건이 같은 추가 예산을 받았으므로 그 효과를 "
                                 "통제하는 기준선은 P0다. v5 대비도 함께 적되 "
                                 "자격에는 쓰지 않는다 (지시서 §5)"),
    "no_candidate": "자격을 갖춘 것이 없으면 선택 없음 - 관문을 낮추지 않는다",
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_rule() -> None:
    if RULE_OUT.is_file():
        raise SystemExit(f"선정 규칙이 이미 고정돼 있다 - 덮지 않는다: {RULE_OUT}")
    RULE_OUT.write_text(json.dumps(
        {"stage": "f4_pilot2_selection_rule", "registered": "D412 §6",
         "rule": SELECTION_RULE, "arms": list(ARMS)},
        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[f4] -> {RULE_OUT}")


def eligible(gate_rows: Sequence[Mapping[str, Any]], arm: str) -> list[str]:
    """그 조건이 깨뜨린 관문의 id. 비어 있으면 자격이 있다.

    값을 모르면 **통과로 바꾸지 않고** 깨진 것으로 적는다 (규칙 5). 주 지표
    관문(A1m)은 자격에 쓰지 않는다 - 순위에 쓰는 양이고, 기준선도 통과하지 못한다.
    """
    broken: list[str] = []
    for row in gate_rows:
        if row["id"] == "A1m":
            continue
        if str(row.get("role", "")).startswith(("퇴화관문", "판정 불가")):
            continue                       # 가르지 못하는 관문은 자격에 쓰지 않는다
        verdict = (row.get("candidates") or {}).get(arm)
        if verdict is None:
            broken.append(f"{row['id']}: 값을 확인할 수 없다")
        elif verdict is False:
            broken.append(f"{row['id']} ({row['quantity']})")
    return broken


def pick(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """규칙 ②③을 적용한다. `rows`는 자격을 갖춘 조건의 측정값이다."""
    usable = [r for r in rows if r.get(PRIMARY) is not None]
    if not usable:
        return {"chosen": None, "reason": "자격을 갖춘 조건이 없거나 주 지표가 없다"}
    best = min(r[PRIMARY] for r in usable)
    tied = [r for r in usable if abs(r[PRIMARY] - best) < 1e-9]
    if len(tied) == 1:
        return {"chosen": tied[0]["arm"], "reason": f"주 지표 최소 ({best})",
                "primary": best}
    with_tie = [r for r in tied if r.get("tiebreak") is not None]
    if not with_tie:
        return {"chosen": None, "reason": "동점이고 가름 값이 없다", "tied":
                [r["arm"] for r in tied]}
    second = min(r["tiebreak"] for r in with_tie)
    final = [r for r in with_tie if abs(r["tiebreak"] - second) < 1e-9]
    if len(final) == 1:
        return {"chosen": final[0]["arm"],
                "reason": f"주 지표 동점 → 회피 시간 최소 ({second})",
                "primary": best, "tiebreak": second}
    return {"chosen": None, "reason": "주 지표와 회피 시간이 모두 동점",
            "tied": [r["arm"] for r in final]}


def cell(report, group: str, name: str, statistic: str):
    if report is None:
        return None
    block = ((report.get("metrics") or {}).get(group) or {}).get(name)
    if not isinstance(block, dict):
        return None
    return block.get(statistic)


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="파일럿 2차 선정 (D412 §6)")
    parser.add_argument("--fix-rule", action="store_true",
                        help="선정 규칙을 파일로 고정한다 (평가 전에 한 번)")
    parser.add_argument("--gates", default="f4_audit_gates_pilot2",
                        help="관문 적용 결과의 stem")
    parser.add_argument("--suffix", default="_val20261119")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    if args.fix_rule:
        write_rule()
        return 0

    gates = load(REPORTS / f"{args.gates}.json")
    if gates is None:
        raise SystemExit(f"관문 적용 결과가 없다: {args.gates}.json")
    rule = load(RULE_OUT)
    if rule is None:
        raise SystemExit("선정 규칙이 고정돼 있지 않다 - --fix-rule을 먼저 돌린다")

    arms = [a for a in ARMS if a != ELIGIBILITY_BASELINE]
    rows, per_arm = [], {}
    for arm in arms:
        broken = eligible(gates["gates"], arm)
        report = load(REPORTS / f"f4_stand_dodge_{arm}{args.suffix}.json")
        primary = next((r["candidate_values"].get(arm) for r in gates["gates"]
                        if r["id"] == "A1m"), None)
        tiebreak = cell(report, *TIEBREAK)
        per_arm[arm] = {"broken_gates": broken, PRIMARY: primary,
                        "tiebreak_clear_0p22_s": tiebreak,
                        "eligible": not broken}
        if not broken:
            rows.append({"arm": arm, PRIMARY: primary, "tiebreak": tiebreak})
    chosen = pick(rows)
    payload = {"stage": "f4_pilot2_selection", "registered": "D412 §6",
               "rule": rule["rule"], "baseline": ELIGIBILITY_BASELINE,
               "per_arm": per_arm, "pick": chosen,
               "note": ("[확실] 자격을 먼저 보고 그 다음에 주 지표로 순위를 매긴다 - "
                        "목표 초과량 감소만으로 성공 판정하지 않는다")}
    print(json.dumps(payload, indent=1, ensure_ascii=False))
    for arm in arms:
        block = per_arm[arm]
        mark = "자격 있음" if block["eligible"] else "자격 없음"
        print(f"  {arm}: {mark} · 주 지표 {block[PRIMARY]} · "
              f"깨진 관문 {block['broken_gates'] or '없음'}")
    print(f"  선택: {chosen.get('chosen') or '**선택 없음**'} - {chosen['reason']}")
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
