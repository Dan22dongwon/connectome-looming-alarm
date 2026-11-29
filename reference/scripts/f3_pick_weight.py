"""가중치를 **사전 등록한 규칙**으로 고른다 (D171의 `f3_select.pick`, 실행 전 커밋).

규칙은 체크포인트 선택과 **같다**: 1) 검증 에피소드에서 방위 ± 구간이 겹치고
1b) 방위 ± **각각**의 구간 하한이 ⑤b 하한 관문 상한(0.0045)보다 높은 후보만 남기고
(D184의 퇴화 제외) 2) 그중 검증 평균 보상이 가장 높은 것, 3) 같으면 작은 가중치(개입이
적은 쪽). 통과가 없으면 **고르지 않고 보고한다**.

**규칙 변경 전/후를 병기한다**: `choice`가 등록된 규칙(D171 + D184)이고
`choice_legacy_D171`은 변경 전 규칙의 결과다(`[탐색]`, 주 결과 아님).

또 한 가지를 **반드시 확인한다** `[확실]`: 각 회가 **그 회 안에서** 고른 체크포인트가
등록된 규칙과 같은가. D184를 커밋하기 전에 시작된 회는 그 회의 프로세스가 **옛 규칙**을
들고 돌기 때문이다(파이썬이 모듈을 프로세스마다 한 번 적재한다). 세 갈래로 가른다:

- 다시 고른 것이 **없다**(자격 후보 0개) → 그 회는 **후보가 아니다**. 줄을 빼고
  경위를 `excluded_runs`에 적는다 (지우지 않는다, 규칙 5)
- 다시 고른 것이 **기록과 다르다** → **고르지 않고 멈춘다**(`stale_checkpoint_selection`).
  그 회의 평가 숫자는 자격 없는 체크포인트의 것이므로 다시 평가해야 한다
- 같다 → 그대로 후보로 쓴다

한 회의 후보 값은 그 회가 **이미 고른 체크포인트**의 검증 줄이다(`checkpoint_selection`).
즉 두 선택이 같은 자료·같은 기준을 쓴다.

    python scripts/f3_pick_weight.py --tag sweepmse
    python scripts/f3_pick_weight.py --tag sweep        # KL 꼴 (기록용, D182)

쓰기: `reports/f3_weight_choice_<tag>.json`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 두 쪽 모두 구간 상한이 이 값 아래면 "둘 다 안 피한다"는 뜻이다 - 균형 걸러내기를
#: **통과하지만** 과제를 푸는 정책이 아니다. 걸러내지 않고 **보고만** 한다(D183).
DEGENERATE_CEILING = 0.05


def weight_rows(reports: dict[float, dict]) -> list[dict]:
    """가중치마다 후보 줄 하나 - 그 회가 고른 체크포인트의 검증 값이다."""
    rows = []
    for weight in sorted(reports):
        payload = reports[weight]
        choice = payload.get("checkpoint_selection") or {}
        evaluation = payload.get("eval") or {}
        row = {"label": f"{weight:g}", "weight": float(weight),
               # D180 이전에 돈 회에는 `selected_iteration`이 없다 - 선택 보고의
               # `chosen`이 같은 값이므로 그것으로 메운다 (빈 값으로 두지 않는다)
               "selected_iteration": (payload.get("selected_iteration")
                                      if payload.get("selected_iteration") is not None
                                      else choice.get("chosen")),
               "reward": choice.get("reward"),
               "ci_plus": choice.get("ci_plus"), "ci_minus": choice.get("ci_minus"),
               "eval_avoid_rate": evaluation.get("avoid_rate"),
               "eval_ci95": evaluation.get("ci95"),
               "symmetry_form": payload.get("symmetry_form"),
               "run": payload.get("log_dir")}
        rows.append(row)
    return rows


def degenerate(row: dict, ceiling: float = DEGENERATE_CEILING) -> bool:
    """두 쪽 다 거의 안 피하는가 (= 균형이 '아무것도 안 함'으로 이뤄졌는가)."""
    plus, minus = row.get("ci_plus"), row.get("ci_minus")
    if not plus or not minus:
        return False
    return float(plus[1]) < ceiling and float(minus[1]) < ceiling


def triage(all_rows, reports: dict[float, dict]) -> tuple[list, list, list]:
    """회마다 체크포인트 선택을 **등록된 규칙으로 다시** 보고 세 갈래로 가른다 (D184).

    돌려주는 것: (후보 줄, 제외된 회, 규칙 불일치 회). 아무것도 0으로 바꾸지 않는다.
    """
    from scripts import f3_select as sel

    rows, excluded, stale = [], [], []
    for row in all_rows:
        payload = reports[float(row["weight"])]
        validation = payload.get("validation") or []
        recorded = (payload.get("checkpoint_selection") or {}).get("chosen")
        if not validation:
            rows.append(row)                      # 검증 줄이 없는 회 (옛 설정)
            continue
        again = sel.pick(validation, what="체크포인트")
        row["checkpoint_rule_recheck"] = again.get("chosen")
        row["qualified_checkpoints"] = again.get("qualified")
        if again.get("chosen") is None:
            excluded.append({"weight": row["label"], "recorded": recorded,
                             "reason": ("등록된 규칙(D171 균형 + D184 퇴화 제외)을 "
                                        "통과한 체크포인트가 없다 - 후보가 아니다")})
        elif str(again.get("chosen")) != str(recorded):
            stale.append({"weight": row["label"], "recorded": recorded,
                          "registered_rule_says": again.get("chosen"),
                          "qualified": again.get("qualified")})
        else:
            rows.append(row)
    return rows, excluded, stale


def main(argv=None) -> int:
    import argparse

    from scripts import f3_select as sel

    parser = argparse.ArgumentParser(description="대칭 손실 가중치 고르기")
    parser.add_argument("--tag", default="sweepmse", help="쓸기 이름 (sweepmse | sweep)")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--weights", default="0.01,0.1,1.0")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    weights = [float(x) for x in str(args.weights).split(",") if x]
    reports, missing = {}, []
    for weight in weights:
        path = (PROJECT_ROOT / "reports" /
                f"f3_{args.tag}_oracle_w{weight:g}_seed{args.seed}.json")
        if not path.is_file():
            missing.append(str(path.relative_to(PROJECT_ROOT)))
            continue
        reports[weight] = json.loads(path.read_text(encoding="utf-8"))
    if missing:
        # 규칙 5: 없는 회를 0으로 바꾸지 않는다 - 멈추고 무엇이 없는지 적는다
        raise SystemExit(f"쓸기 결과가 없다: {missing}")

    all_rows = weight_rows(reports)
    legacy = sel.pick(all_rows, what="가중치", legacy=True)
    flagged = [row["label"] for row in all_rows if degenerate(row)]
    # 회 안의 체크포인트 선택이 등록된 규칙과 같은지 확인한다 (D184를 커밋하기 전에
    # 시작된 회는 옛 규칙으로 골랐을 수 있다)
    rows, excluded, stale = triage(all_rows, reports)
    choice = sel.pick(rows, what="가중치")
    payload = {"stage": "f3_pick_weight",
               "registered": "D171 (규칙) · D182 (꼴) · D184 (퇴화 제외)",
               "tag": args.tag, "seed": int(args.seed), "rows": all_rows,
               "candidate_rows": [row["label"] for row in rows],
               "excluded_runs": excluded,
               "choice": choice,
               "choice_legacy_D171": {**legacy, "exploratory": True,
                                      "note": "[탐색] D184 이전 규칙 - 주 결과 아님"},
               "degenerate_candidates": flagged,
               "degenerate_ceiling": DEGENERATE_CEILING,
               "floor_ceiling": sel.FLOOR_CEILING,
               "stale_checkpoint_selection": stale,
               "main_result": (args.tag != "sweep") and not stale,
               "note": ("[확실] 규칙은 실행 전에 커밋한 `f3_select.pick`이다"
                        "(D171 균형 + D184 퇴화 제외). 변경 전 규칙의 결과를 "
                        "`choice_legacy_D171`에 `[탐색]`으로 병기한다. "
                        "`stale_checkpoint_selection`이 비어 있지 않으면 그 회는 "
                        "옛 규칙으로 체크포인트를 골랐다는 뜻이고, 그때는 가중치를 "
                        "고르지 않는다. tag=sweep은 KL 꼴이라 기록용이다(D182)")}
    if stale:
        payload["choice"] = {**choice, "chosen": None,
                             "reason": ("회 안의 체크포인트 선택이 등록된 규칙과 "
                                        "다르다 - 그 회를 자격 있는 체크포인트에서 "
                                        "다시 평가한 뒤 고른다 (D184)")}
    out = Path(args.out or (PROJECT_ROOT / "reports" /
                            f"f3_weight_choice_{args.tag}.json"))
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                              default=str) + "\n", encoding="utf-8")
    for row in all_rows:
        mark = " ← 쏠림 없음이 아니라 '둘 다 안 피함'" if degenerate(row) else ""
        print(f"  가중치 {row['label']:>5}: 고른 it {row['selected_iteration']} · "
              f"검증 보상 {row['reward']} · 방위 + {row['ci_plus']} / − "
              f"{row['ci_minus']} · 평가 회피 {row['eval_avoid_rate']}{mark}")
    for item in excluded:
        print(f"  [제외] 가중치 {item['weight']}: {item['reason']}")
    for item in stale:
        print(f"  [주의] 가중치 {item['weight']}: 기록된 체크포인트 "
              f"{item['recorded']} ≠ 등록 규칙 {item['registered_rule_says']} "
              f"(자격 {item['qualified']})")
    print(f"[탐색] 변경 전 규칙(D171)이면: {legacy.get('chosen')}")
    print(f"[고름] {payload['choice'].get('chosen')} "
          f"({payload['choice'].get('reason')})")
    print(f"[weight] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
