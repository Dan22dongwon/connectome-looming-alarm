"""D178 간격 **재판정** - 등록 보정으로 다시 돈 25회로 (D207, 학습 없음).

D199는 간격이 0.05를 넘어 **발동**이라고 보고했다(⑥ 0.2213 · ③ 0.1646). D203·D206이
그 간격의 원인을 **보정 불일치**로 짚었다: 대리 쪽 표는 등록 보정(coincide)에서
왔는데 폐루프 쪽은 재촬영 전 임계로 돌았다. D207은 **보정만** 바꿔 25회를 다시 돌았다.

이 스크립트가 적는 것:

1. 입력별 **대리·폐루프·간격**을 두 묶음에서 나란히. 대리 쪽은 **같은 표**이므로
   거의 그대로여야 한다 - 그것이 "보정만 바꿨다"의 확인이다(틀어졌으면 적는다).
2. 등록 보정에서의 **D178 판정**(기준 0.05 그대로).
3. 폐루프 **순서**가 바뀌는가.

**D199의 판정은 지우지 않는다** `[확실]`: "보정 불일치 하의 판정"으로 보존하고,
이 재판정이 대체하는지를 사용자가 정한다. 64시간 갱신 재학습은 이 보고서의
결정 사항이 **아니다**.

    python scripts/f3_gap_rejudge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
PRE_TABLE = REPORTS / "f3_loop_table.json"
POST_TABLE = REPORTS / "f3_loopc_table.json"
OUT = REPORTS / "f3_gap_rejudge.json"
#: D178의 기준 (여기서 고르지 않는다 - 읽어서 쓴다)
THRESHOLD = 0.05
#: 대리 쪽이 **같은 표**이므로 이 폭을 넘는 틀어짐은 설명이 필요하다 (D202의 퍼짐)
SURROGATE_DRIFT_LIMIT = 0.0306


def _point(node: Any, *keys: str) -> float | None:
    for key in keys:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node if isinstance(node, (int, float)) else None


def read_table(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def compare(pre: dict, post: dict) -> dict:
    pre_inputs = pre.get("inputs") or {}
    post_inputs = post.get("inputs") or {}
    names = sorted(set(pre_inputs) | set(post_inputs))
    rows = []
    for name in names:
        a, b = pre_inputs.get(name) or {}, post_inputs.get(name) or {}
        pre_sur = _point(a, "surrogate", "cluster_bootstrap", "point")
        post_sur = _point(b, "surrogate", "cluster_bootstrap", "point")
        pre_loop = _point(a, "closed_loop", "cluster_bootstrap", "point")
        post_loop = _point(b, "closed_loop", "cluster_bootstrap", "point")
        pre_gap = _point(a, "gap", "point")
        post_gap = _point(b, "gap", "point")
        drift = (None if pre_sur is None or post_sur is None
                 else round(post_sur - pre_sur, 4))
        rows.append({
            "input": name,
            "surrogate": {"pre": pre_sur, "post": post_sur, "drift": drift,
                          "within_spread": (None if drift is None else
                                            bool(abs(drift) <= SURROGATE_DRIFT_LIMIT))},
            "closed_loop": {"pre": pre_loop, "post": post_loop,
                            "change": (None if pre_loop is None or post_loop is None
                                       else round(post_loop - pre_loop, 4))},
            "gap": {"pre": pre_gap, "post": post_gap,
                    "pre_over": (None if pre_gap is None else pre_gap > THRESHOLD),
                    "post_over": (None if post_gap is None else post_gap > THRESHOLD),
                    "change": (None if pre_gap is None or post_gap is None
                               else round(post_gap - pre_gap, 4))},
            "status": ("측정" if post_gap is not None else
                       "등록 보정 실행이 없다 - 0으로 메우지 않는다"),
        })

    def order(inputs: dict) -> list[str]:
        got = [(n, _point(v, "closed_loop", "cluster_bootstrap", "point"))
               for n, v in inputs.items()]
        return [n for n, p in sorted((g for g in got if g[1] is not None),
                                     key=lambda x: -x[1])]

    pre_order, post_order = order(pre_inputs), order(post_inputs)
    return {"per_input": rows, "order": {
        "pre": pre_order, "post": post_order,
        "same": (None if not pre_order or not post_order
                 else pre_order == post_order),
        "note": "폐루프 회피율 내림차순 (군집 = 시드)"}}


def verdict(rows: list[dict], *, registered_verdict: dict | None) -> dict:
    measured = [r for r in rows if r["gap"]["post"] is not None]
    missing = [r["input"] for r in rows if r["gap"]["post"] is None]
    over = [r["input"] for r in measured if r["gap"]["post_over"]]
    gaps = {r["input"]: r["gap"]["post"] for r in measured}
    if missing:
        triggered: bool | None = None
        reason = (f"입력 {len(missing)}개의 등록 보정 실행이 없다 - 판정하지 "
                  f"않는다(0으로 메우지 않는다, 규칙 5): {missing}")
    elif over:
        triggered, reason = True, f"0.05를 넘는 입력: {over}"
    else:
        triggered = False
        reason = (f"다섯 입력 전부 0.05 이내 (최대 "
                  f"{max(gaps.values()) if gaps else None})")
    return {
        "registered": "D178 (기준 0.05) · 재실행 등록 D207",
        "threshold": THRESHOLD, "gaps": gaps, "over": over, "missing": missing,
        "triggered": triggered, "reason": reason,
        "start_retraining": False,
        "action": ("판정만 적는다. **64시간 갱신 재학습은 사용자 결정 사항**이고 "
                   "이 보고서가 시작하지 않는다"),
        "d199_preserved": {
            "mark": "보정 불일치 하의 판정 (D203·D206)",
            "triggered": (None if registered_verdict is None
                          else registered_verdict.get("triggered")),
            "gaps": (None if registered_verdict is None
                     else registered_verdict.get("gaps")),
            "why_kept": ("D199는 지우지 않는다 - 그때의 자료로 그 기준을 적용한 "
                         "결과다. 대체 여부는 사용자가 정한다")},
    }


def build(*, pre_table=PRE_TABLE, post_table=POST_TABLE) -> dict:
    pre, post = read_table(Path(pre_table)), read_table(Path(post_table))
    comparison = compare(pre, post)
    rows = comparison["per_input"]
    drifted = [r["input"] for r in rows
               if r["surrogate"]["within_spread"] is False]
    return {
        "stage": "f3_gap_rejudge", "registered": "D178 · D207",
        "tables": {"pre_reshoot": str(pre_table), "registered": str(post_table)},
        "n_runs": {"pre": pre.get("n_runs"), "post": post.get("n_runs")},
        "only_calibration_changed": {
            "mark": "[확실]" if not drifted else "[불확실]",
            "surrogate_drift_limit": SURROGATE_DRIFT_LIMIT,
            "inputs_that_drifted": drifted,
            "why": ("대리 쪽은 **같은 표**(`f3_closed_loop_records.json`)를 썼으므로 "
                    "거의 그대로여야 한다. 넘는 입력이 있으면 '보정만 바꿨다'를 "
                    "그대로 쓸 수 없다 - 그 입력을 적는다 (D209)")},
        "per_input": rows,
        "order": comparison["order"],
        "verdict": verdict(rows, registered_verdict=pre.get("gap_verdict")),
        "note": ("[확실] 학습 없음 - 같은 체크포인트를 같은 시드로 다시 쟀고 "
                 "**보정만** 바꿨다. 대리 쪽 표와 규모는 그대로다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D178 간격 재판정 (D207)")
    parser.add_argument("--pre-table", dest="pre_table", default=str(PRE_TABLE))
    parser.add_argument("--post-table", dest="post_table", default=str(POST_TABLE))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(pre_table=Path(args.pre_table),
                    post_table=Path(args.post_table))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"{'입력':<30s}{'대리 전→후':>22s}{'폐루프 전→후':>22s}{'간격 전→후':>22s}")
    for row in payload["per_input"]:
        sur, loop, gap = row["surrogate"], row["closed_loop"], row["gap"]
        print(f"  {row['input']:<28s}"
              f"{str(sur['pre'])+' → '+str(sur['post']):>20s}"
              f"{str(loop['pre'])+' → '+str(loop['post']):>22s}"
              f"{str(gap['pre'])+' → '+str(gap['post']):>22s}"
              f"  {'초과' if gap['post_over'] else '이내' if gap['post_over'] is not None else '없음'}")
    v = payload["verdict"]
    print(f"[재판정] D178 발동 {v['triggered']} - {v['reason']}")
    print(f"  보존: D199 발동 {v['d199_preserved']['triggered']} "
          f"({v['d199_preserved']['mark']})")
    order = payload["order"]
    print(f"  순서 같음 {order['same']}: {' > '.join(order['post']) or '없음'}")
    oc = payload["only_calibration_changed"]
    print(f"  보정만 바뀜 {oc['mark']} (틀어진 입력 {oc['inputs_that_drifted']})")
    print(f"[gap-rejudge] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
