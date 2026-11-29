"""짝 비교의 **다중 비교 보정** — `[탐색]`이고 등록 판정을 덮지 않는다 (D197).

사용자 지시(2026-10-25): 짝 비교 6건에 Holm(또는 Bonferroni) 보정을 **병기**하고,
보정하면 결론이 바뀌는 비교가 있는지 표시한다. **등록 판정(보정 없음)은 그대로
남는다**(D192의 사전 등록 5항) — 보정은 사후에 더한 읽기이므로 `[탐색]`이다.

여기서 세 가지를 적는다:

1. **Bonferroni 동시 구간** — 같은 부트스트랩 뽑기에서 `1 − α/m` 분위를 읽는다
   (α 0.05 · m 6 → 한쪽 0.4167 %). 등록 구간과 **같은 뽑기**를 쓰므로 둘의 차이는
   분위뿐이다.
2. **Holm 단계적 하강** — 부트스트랩 양측 p를 작은 것부터 `α/(m−i+1)`과 견준다.
   보정 p는 단조로 만든다(앞 단계보다 작아지지 않게).
3. **부호뒤집기 정확 검정** — 시드 5개의 부호를 2⁵ = 32가지로 뒤집어 |평균|을
   견준다. 이것을 함께 적는 까닭 `[확실]`: 시드 전부가 같은 부호면 부트스트랩
   양측 p가 **0으로 떨어진다** — 군집이 5개라 그보다 작은 값을 가릴 분해능이
   없고, 0은 "아주 강하다"가 아니라 "이 방법으로는 더 못 가른다"는 뜻이다.
   정확 검정의 최소 양측 p는 **2/32 = 0.0625**이므로, 시드 5개로는 **보정 전에도**
   0.05에 닿지 못한다. 이것이 이 자료의 다중 비교에서 가장 중요한 한계다.
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Mapping, Sequence

#: 유의수준과 뽑기 설정 (등록 구간과 **같은 흐름**을 써야 비교가 성립한다)
ALPHA = 0.05
BOOTSTRAP_ITERS = 10_000
BOOTSTRAP_SEED = 20271101


def bootstrap_draws(diffs: Sequence[float], *, iters: int = BOOTSTRAP_ITERS,
                    seed: int = BOOTSTRAP_SEED) -> list[float]:
    """시드 군집 부트스트랩 뽑기 — `f3_seed_table.paired_diff`와 **같은 절차**다.

    같은 절차·같은 씨앗이어야 `[확실]` 보정 구간과 등록 구간의 차이가 **분위뿐**이
    된다. 다르게 뽑으면 "보정 때문에 바뀌었다"와 "뽑기가 달라서 바뀌었다"를 가를
    수 없다.
    """
    values = [float(d) for d in diffs]
    if not values:
        return []
    rng = random.Random(seed)
    draws = []
    for _ in range(int(iters)):
        pick = [values[rng.randrange(len(values))] for _ in values]
        draws.append(sum(pick) / len(pick))
    draws.sort()
    return draws


def percentile_interval(draws: Sequence[float], alpha: float) -> list[float] | None:
    """`1 − alpha` 백분위 구간 (양쪽 `alpha/2`)."""
    if not draws:
        return None
    lo_index = int((alpha / 2.0) * (len(draws) - 1))
    hi_index = int((1.0 - alpha / 2.0) * (len(draws) - 1))
    return [round(draws[lo_index], 4), round(draws[hi_index], 4)]


def bootstrap_p(draws: Sequence[float]) -> dict:
    """양측 부트스트랩 p와 그 **분해능 한계**를 함께 적는다."""
    if not draws:
        return {"p": None, "at_resolution_floor": None,
                "reason": "뽑기가 없다 - 0으로 메우지 않는다"}
    n = len(draws)
    below = sum(1 for d in draws if d <= 0.0)
    above = sum(1 for d in draws if d >= 0.0)
    raw = 2.0 * min(below, above) / n
    floor = min(below, above) == 0
    return {"p": round(min(1.0, raw), 6), "n_draws": n,
            "n_at_or_below_zero": below, "n_at_or_above_zero": above,
            "at_resolution_floor": bool(floor),
            "note": ("시드 전부가 같은 부호여서 0을 넘는 뽑기가 없다 - p 0은 "
                     "'더 못 가른다'는 뜻이다 (군집 5개의 한계)"
                     if floor else None)}


def sign_flip_p(diffs: Sequence[float]) -> dict:
    """부호뒤집기 **정확** 검정 (2ⁿ 전부 센다). 통계량은 |평균|."""
    values = [float(d) for d in diffs]
    n = len(values)
    if not n:
        return {"p": None, "n_seeds": 0,
                "reason": "시드가 없다 - 0으로 메우지 않는다"}
    observed = abs(sum(values) / n)
    total = 0
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        total += 1
        mean = sum(s * v for s, v in zip(signs, values)) / n
        if abs(mean) >= observed - 1e-12:
            extreme += 1
    floor = 2.0 / total
    return {"p": round(extreme / total, 6), "n_seeds": n,
            "n_assignments": total,
            "smallest_possible_p": round(floor, 6),
            "can_reach_alpha": bool(floor <= ALPHA),
            "note": (f"시드 {n}개의 정확 검정이 낼 수 있는 가장 작은 양측 p는 "
                     f"{floor:.4f}다"
                     + ("" if floor <= ALPHA else
                        f" - **보정 전에도** {ALPHA}에 닿지 못한다"))}


def holm(ps: Sequence[float | None], *, alpha: float = ALPHA) -> list[dict]:
    """Holm 단계적 하강. 보정 p는 단조로 만들고, 없는 p는 **판정하지 않는다**."""
    m = len(ps)
    order = sorted((i for i in range(m) if ps[i] is not None),
                   key=lambda i: float(ps[i]))
    out: list[dict] = [{"index": i, "p": ps[i], "adjusted_p": None,
                        "reject": None, "rank": None,
                        "threshold": None} for i in range(m)]
    running = 0.0
    still_rejecting = True
    for rank, i in enumerate(order, start=1):
        p = float(ps[i])
        threshold = alpha / (m - rank + 1)
        adjusted = min(1.0, max(running, (m - rank + 1) * p))
        running = adjusted
        if still_rejecting and p > threshold:
            still_rejecting = False
        out[i].update({"rank": rank, "threshold": round(threshold, 6),
                       "adjusted_p": round(adjusted, 6),
                       "reject": bool(still_rejecting)})
    return out


def correct(pairs: Sequence[Mapping[str, Any]], *, alpha: float = ALPHA,
            basis: str = "대리", iters: int = BOOTSTRAP_ITERS,
            seed: int = BOOTSTRAP_SEED) -> dict:
    """짝 비교 묶음에 보정을 입힌다 (`pairs`는 표가 이미 만든 줄들이다).

    등록 판정은 **건드리지 않는다** - 줄마다 등록 구간·등록 판정을 그대로 베껴
    두고 그 옆에 보정 값을 적는다. 결론이 바뀌는 비교는 `changed`에 모은다.
    """
    usable = [p for p in pairs if (p.get("per_seed") or [])]
    m = len(usable)
    rows: list[dict] = []
    for pair in usable:
        diffs = [float(x["diff"]) for x in pair["per_seed"]]
        draws = bootstrap_draws(diffs, iters=iters, seed=seed)
        boot = bootstrap_p(draws)
        rows.append({
            "a": pair.get("a"), "b": pair.get("b"),
            "label_a": pair.get("label_a"), "label_b": pair.get("label_b"),
            "question": pair.get("question"),
            "n_seeds": len(diffs), "point": pair.get("point"),
            "registered_ci95": pair.get("ci95"),
            "registered_excludes_zero": pair.get("excludes_zero"),
            "registered_direction": pair.get("direction"),
            "uncorrected_ci95": percentile_interval(draws, alpha),
            "bonferroni_alpha": round(alpha / max(1, m), 6),
            "bonferroni_ci95": percentile_interval(draws, alpha / max(1, m)),
            "bootstrap_p": boot,
            "sign_flip": sign_flip_p(diffs),
        })
    for row in rows:
        ci = row["bonferroni_ci95"]
        row["bonferroni_excludes_zero"] = (
            None if ci is None else bool(ci[0] > 0.0 or ci[1] < 0.0))
    for row, got in zip(rows, holm([r["bootstrap_p"]["p"] for r in rows],
                                   alpha=alpha)):
        row["holm"] = {k: got[k] for k in ("rank", "threshold", "adjusted_p",
                                           "reject")}
    for row, got in zip(rows, holm([r["sign_flip"]["p"] for r in rows],
                                   alpha=alpha)):
        row["holm_sign_flip"] = {k: got[k] for k in ("rank", "threshold",
                                                     "adjusted_p", "reject")}
    for row in rows:
        registered = bool(row["registered_excludes_zero"])
        bonferroni = row["bonferroni_excludes_zero"]
        holm_reject = (row["holm"] or {}).get("reject")
        sign_reject = (row["holm_sign_flip"] or {}).get("reject")
        # **다중 비교 때문에** 읽기가 바뀌는 경우와, 시드 수가 적어 정확 검정이
        # 애초에 α에 닿지 못하는 경우를 **가른다** `[확실]`: 둘을 한 칸에 담으면
        # "보정하니 결론이 바뀌었다"로 읽히는데, 뒤쪽은 보정과 무관한 한계다.
        changed = []
        if registered and bonferroni is False:
            changed.append("Bonferroni 동시 구간이 0을 포함한다")
        if registered and holm_reject is False:
            changed.append("Holm(부트스트랩 p)에서 기각되지 않는다")
        row["changed_by_correction"] = bool(changed)
        row["changed_how"] = changed or None
        blocked = row["sign_flip"].get("can_reach_alpha") is False
        row["exact_test_blocked_by_seed_count"] = bool(blocked)
        row["exact_test_note"] = (
            None if not blocked else
            (f"부호뒤집기 정확 검정은 시드 {row['n_seeds']}개로 최소 양측 p "
             f"{row['sign_flip']['smallest_possible_p']}를 넘지 못한다 - "
             f"다중 비교와 무관한 **시드 수**의 한계다 "
             f"(Holm 적용 결과: 기각 {sign_reject})"))
    floor_blocked = [r for r in rows
                     if r["sign_flip"].get("can_reach_alpha") is False]
    return {
        "exploratory": True,
        "marking": "[탐색]",
        "registered": ("D192 사전 등록 5항은 **보정 없는** 군집 부트스트랩 구간이고 "
                       "그 판정은 그대로 남는다 (D197: 보정은 병기일 뿐 판정을 "
                       "덮지 않는다)"),
        "basis": basis,
        "alpha": alpha, "n_comparisons": m,
        "method": ("Bonferroni 동시 구간 + Holm 단계적 하강 (부트스트랩 양측 p와 "
                   "부호뒤집기 정확 p 둘 다)"),
        "bootstrap": {"iters": int(iters), "seed": int(seed),
                      "same_draws_as_registered": True},
        "pairs": rows,
        "changed": [{"a": r["a"], "b": r["b"], "label_a": r["label_a"],
                     "label_b": r["label_b"], "how": r["changed_how"]}
                    for r in rows if r["changed_by_correction"]],
        "changed_rule": ("보정(Bonferroni 동시 구간 · Holm) **때문에** 읽기가 "
                         "바뀌는 비교만 모은다. 정확 검정이 시드 수에 막히는 것은 "
                         "`exact_test_blocked`에 따로 적는다"),
        "exact_test_blocked": [{"a": r["a"], "b": r["b"],
                                "label_a": r["label_a"], "label_b": r["label_b"],
                                "smallest_possible_p":
                                    r["sign_flip"]["smallest_possible_p"]}
                               for r in rows
                               if r["exact_test_blocked_by_seed_count"]],
        "limits": [
            ("[확실] 시드가 5개라 부호뒤집기 정확 검정의 최소 양측 p가 0.0625다 - "
             f"보정 전에도 {alpha}에 닿지 못한다. 해당 비교 "
             f"{len(floor_blocked)}/{m}건"),
            ("[확실] 시드 전부가 같은 부호인 비교는 부트스트랩 양측 p가 0으로 "
             "떨어진다 - 분해능의 바닥이지 증거의 세기가 아니다"),
            ("[확실] 이 보정은 **사후**다. 등록 통계는 보정 없는 구간이고, 여기 "
             "값은 '여섯 번 본 것을 셈에 넣으면 어떻게 읽히나'를 보이려고 "
             "덧붙였다"),
        ],
    }
