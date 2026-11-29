"""검증 기준 (D171) — 가중치 고르기와 체크포인트 고르기에 **같은 규칙**을 쓴다.

사용자 지시(2026-10-22): 가중치 선택 기준을 **쓸기 실행 전에 커밋**하고, 체크포인트
선택도 같은 검증 규칙으로 하며, 고른 값은 **일곱 입력에 동일 적용**한다.

규칙 (두 단계):

1. **균형 걸러내기** — 검증 에피소드에서 **방위 + 와 방위 − 회피율의 95 % 구간이
   서로 겹치는** 후보만 남긴다. 이것이 고치려는 증상(한쪽 쏠림)의 직접 지표다.
   1b. **퇴화 걸러내기** (D184, 사용자 지시 2026-10-22) — 방위 ± **각각의** 회피율
   구간 **하한**이 `FLOOR_CEILING`(⑤b 하한 관문의 구간 **상한** 0.0045)보다 높아야
   한다. 1단계만으로는 **두 쪽이 다 0인** 정책이 "균형"을 통과한다 - 쏠림이 해소된
   것이 아니라 **아무것도 피하지 않아서** 좌우가 같은 것이다(D183에서 실제로 그런
   체크포인트가 골라졌다). 이 조건은 **퇴화 정책만** 걸러낸다: 과제를 조금이라도
   푸는 정책은 하한이 0.0045보다 한참 높다.
2. **보상 최대** — 남은 후보 중 검증 **평균 보상**이 가장 높은 것을 고른다.
   같으면 **먼저 나온 것**(작은 가중치 · 이른 체크포인트)을 고른다 - 개입이 적은 쪽이다.
3. 1단계를 통과한 후보가 **없으면 고르지 않고 보고한다**. 가중치를 더 키우거나
   기준을 바꾸는 것은 **새 결정**이다.

검증 에피소드는 평가와 **다른 난수 흐름**을 쓴다(`VALIDATION_SEED_OFFSET`). 주 결과를
내는 평가 집합과 겹치지 않으며, **test 분할과는 무관하다**(규칙 11).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

#: 검증 에피소드의 시드 오프셋 - 평가 집합과 난수 흐름을 가른다
VALIDATION_SEED_OFFSET = 10_000
#: 퇴화 후보를 가르는 값 (D184) = **⑤b 하한 관문**의 95 % 구간 상한.
#: `f3_main_batch.GATE_FLOOR_CI["constant_silent"][1]`과 **같은 값**이어야 한다
#: (시험으로 고정한다). 새로 재는 ⑤b가 아니라 **이미 커밋된 관문 8차 값**을 쓴다 -
#: 선택을 측정 순서에 의존하지 않게 하고 일곱 입력에 같은 수를 적용하기 위해서다.
FLOOR_CEILING = 0.0045


def overlaps(first: Sequence[float], second: Sequence[float]) -> bool:
    """두 95 % 구간이 겹치는가."""
    a_lo, a_hi = float(first[0]), float(first[1])
    b_lo, b_hi = float(second[0]), float(second[1])
    return not (b_lo > a_hi or a_lo > b_hi)


def balanced(row: Mapping[str, Any]) -> bool:
    """방위 + 와 − 회피율의 구간이 겹치는가 (= 쏠림이 해소됐는가)."""
    plus, minus = row.get("ci_plus"), row.get("ci_minus")
    if not plus or not minus:
        return False
    return overlaps(plus, minus)


def above_floor(row: Mapping[str, Any], ceiling: float = FLOOR_CEILING) -> bool:
    """방위 ± **각각**의 구간 하한이 ⑤b 하한 관문 상한보다 높은가 (D184).

    **퇴화 정책만** 걸러낸다: 두 쪽이 다 0에 붙은 정책은 1단계(균형)를 통과하지만
    과제를 푸는 것이 아니다. 조금이라도 피하는 정책은 하한이 0.0045보다 한참 높다.
    """
    plus, minus = row.get("ci_plus"), row.get("ci_minus")
    if not plus or not minus:
        return False
    return float(plus[0]) > float(ceiling) and float(minus[0]) > float(ceiling)


def qualifies(row: Mapping[str, Any], ceiling: float = FLOOR_CEILING) -> bool:
    """1단계 전체 (균형 + 퇴화 제외, D171 + D184)."""
    return balanced(row) and above_floor(row, ceiling)


def pick(rows: Sequence[Mapping[str, Any]], *, what: str = "후보",
         ceiling: float = FLOOR_CEILING, legacy: bool = False) -> dict:
    """사전 등록한 두 단계로 하나를 고른다 (없으면 고르지 않는다).

    `legacy=True`는 **D184 이전 규칙**(균형만)이다 - 규칙 변경 전/후를 병기하는
    `[탐색]` 용도이고 주 결과에는 쓰지 않는다.
    """
    ordered = list(rows)
    keep = balanced if legacy else (lambda row: qualifies(row, ceiling))
    passed = [(index, row) for index, row in enumerate(ordered) if keep(row)]
    report = {
        "what": what,
        "n_candidates": len(ordered),
        "balanced": [str(row.get("label")) for row in ordered if balanced(row)],
        "above_floor": [str(row.get("label")) for row in ordered
                        if above_floor(row, ceiling)],
        "qualified": [str(row.get("label")) for _, row in passed],
        "rule": ("1) 방위 ± 구간 겹침 1b) 방위 ± 각각의 구간 하한 > "
                 f"{ceiling} (⑤b 하한 관문 상한, D184) 2) 검증 평균 보상 최대 "
                 "3) 같으면 먼저 나온 것"),
        "floor_ceiling": float(ceiling),
        "legacy_rule": bool(legacy),
        "validation_seed_offset": VALIDATION_SEED_OFFSET,
    }
    if legacy:
        report["rule"] = ("[탐색] D184 이전 규칙: 1) 방위 ± 구간 겹침 "
                          "2) 검증 평균 보상 최대 3) 같으면 먼저 나온 것")
    if not passed:
        report.update({"chosen": None,
                       "reason": f"1단계를 통과한 {what}가 없다 - 고르지 않고 보고한다"
                                 " (기준을 바꾸거나 가중치를 더 키우는 것은 새 "
                                 "결정이다)"})
        return report
    best_index, best_row = max(
        passed, key=lambda pair: (float(pair[1].get("reward", float("-inf"))),
                                  -pair[0]))
    report.update({"chosen": str(best_row.get("label")),
                   "chosen_index": best_index,
                   "reward": best_row.get("reward"),
                   "ci_plus": list(best_row.get("ci_plus")),
                   "ci_minus": list(best_row.get("ci_minus")),
                   "reason": ("균형을 통과한 것 중 검증 보상이 가장 높다" if legacy
                              else "균형 + 퇴화 제외를 통과한 것 중 검증 보상이 "
                                   "가장 높다")})
    return report


def rejudge(seed_rows: Sequence[Mapping[str, Any]], pooled_ci: Sequence[float],
            floor_ci: Sequence[float], *, rule_ci=(0.907, 0.940)) -> dict:
    """재판정 (D168·D171): 세 기준을 모두 충족해야 본 학습을 재개한다.

    1. ① 시드 묶음의 **합동** 구간이 사람 규칙 구간과 **겹친다**
    2. **세 시드 각각** 방위 ± 구간이 **서로 겹친다** (쏠림 해소)
    3. 같은 설정의 ⑤b 하한과 ①이 **구간 비중첩**이다
    """
    pooled_ok = overlaps(pooled_ci, rule_ci)
    # 기준 2에도 같은 조건을 적용한다 (D184: 일곱 입력·모든 회 동일)
    per_seed = [{"seed": row.get("seed"), "balanced": balanced(row),
                 "above_floor": above_floor(row), "qualifies": qualifies(row)}
                for row in seed_rows]
    balance_ok = bool(per_seed) and all(item["qualifies"] for item in per_seed)
    floor_ok = not overlaps(pooled_ci, floor_ci)
    return {"pooled_ci95": [float(x) for x in pooled_ci],
            "floor_ceiling": FLOOR_CEILING,
            "rule_ci95": [float(x) for x in rule_ci],
            "floor_ci95": [float(x) for x in floor_ci],
            "criterion_1_pooled_overlaps_rule": pooled_ok,
            "criterion_2_each_seed_balanced_and_above_floor": balance_ok,
            "criterion_3_above_floor_non_overlapping": floor_ok,
            "per_seed": per_seed,
            "resume": bool(pooled_ok and balance_ok and floor_ok),
            "note": "하나라도 미달이면 멈추고 보고한다 (설정을 더 바꾸지 않는다)"}
