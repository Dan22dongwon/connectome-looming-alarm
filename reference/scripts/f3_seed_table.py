"""시드 단위 주 분석 (D191, 사용자 결정 2026-10-23).

왜 시드 단위인가 `[확실]`: 재판정에서 같은 설정의 시드 셋이 0.9314 · 0.9028 ·
0.7625로 갈렸고(D190), 마지막 하나는 한쪽 쏠림으로 붕괴해 선택이 모방 초기화로
떨어졌다. 에피소드를 모두 한 통에 넣고 구간을 구하면(합동) **시드 간 분산이
에피소드 수에 묻혀** 구간이 실제보다 좁아진다. 그래서 주 분석은 **시드를 군집으로**
보고 세 가지를 따로 보고한다:

1. **시드별 회피율 분포 + 군집 부트스트랩 구간** (군집 = 시드)
2. **붕괴율** — 체크포인트가 전부 비자격이어서 **모방으로 떨어진 시드의 비율**
3. **RL 기여** — 고른 체크포인트 − 모방 초기화 (검증 보상, 쌍 비교)

붕괴한 시드도 **분모에 남긴다**(규칙 5). 쏠림이 보일 때 그 회를 재시작하는 규칙은
채택하지 않았다(사용자 결정) - 재시작은 선택 편향이 된다.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 사람 규칙 구간 (D135 측정값, 재판정 기준의 비교 대상)
RULE_CI = (0.907, 0.940)
#: 군집 부트스트랩 반복 수와 난수 흐름 (결과가 재현되게 고정한다)
BOOTSTRAP_ITERS = 10_000
BOOTSTRAP_SEED = 20271101


def seed_row(payload: Mapping[str, Any]) -> dict:
    """한 회의 보고서에서 시드 단위 분석에 쓰는 칸만 뽑는다."""
    ev = payload.get("eval") or {}
    bs = ev.get("bearing_sides") or {}
    rc = payload.get("rl_contribution") or {}
    chosen = payload.get("selected_iteration")
    if chosen is None:
        chosen = (payload.get("checkpoint_selection") or {}).get("chosen")
    n_ball = int(ev.get("n_ball") or 0)
    avoid = ev.get("avoid_rate")
    return {
        "seed": payload.get("seed"),
        "signal": payload.get("signal"),
        "avoid_rate": avoid,
        "n_ball": n_ball,
        "n_avoided": (None if avoid is None else round(float(avoid) * n_ball)),
        "selected_iteration": (None if chosen is None else str(chosen)),
        # 붕괴 = 학습 체크포인트가 전부 비자격이어서 모방(it 0)으로 떨어졌거나
        # 아무것도 고르지 못했다 `[확실]`: 둘 다 "RL이 쓸 정책을 못 냈다"는 뜻이다
        "collapsed": (chosen is None or str(chosen) == "0"),
        "rl_reward_delta": rc.get("validation_reward_delta"),
        "ci_plus": (bs.get("plus") or {}).get("ci95"),
        "ci_minus": (bs.get("minus") or {}).get("ci95"),
        "frontal_avoid_rate": (bs.get("frontal") or {}).get("avoid_rate"),
    }


def cluster_bootstrap(rows: Sequence[Mapping[str, Any]], *,
                      iters: int = BOOTSTRAP_ITERS,
                      seed: int = BOOTSTRAP_SEED) -> dict:
    """시드를 **군집으로** 재표집한 95 % 구간 (군집 부트스트랩).

    에피소드를 통으로 재표집하지 않는 이유 `[확실]`: 같은 시드의 에피소드들은
    같은 정책이 낸 것이라 서로 독립이 아니다. 시드를 뽑아야 **실행 간 분산**이
    구간에 들어온다. 시드가 3개면 구간이 거칠다 - 그 한계를 함께 적는다.
    """
    usable = [r for r in rows if r.get("n_ball") and r.get("n_avoided") is not None]
    if not usable:
        return {"n_seeds": 0, "point": None, "ci95": None,
                "reason": "쓸 수 있는 시드가 없다 - 0으로 메우지 않는다"}
    k = sum(int(r["n_avoided"]) for r in usable)
    n = sum(int(r["n_ball"]) for r in usable)
    rng = random.Random(seed)
    draws = []
    for _ in range(int(iters)):
        pick = [usable[rng.randrange(len(usable))] for _ in usable]
        kk = sum(int(r["n_avoided"]) for r in pick)
        nn = sum(int(r["n_ball"]) for r in pick)
        if nn:
            draws.append(kk / nn)
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    return {"n_seeds": len(usable), "point": round(k / n, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "per_seed_rates": [r["avoid_rate"] for r in usable],
            "cluster": "시드", "iters": int(iters), "bootstrap_seed": int(seed),
            "caveat": ("시드 수가 적으면 구간이 거칠다 (군집 부트스트랩의 성질)"
                       if len(usable) < 5 else None)}


def collapse_rate(rows: Sequence[Mapping[str, Any]]) -> dict:
    """붕괴율 = 모방으로 떨어진 시드 / **전체 시드** (붕괴도 분모에 남는다)."""
    total = len(rows)
    collapsed = [r.get("seed") for r in rows if r.get("collapsed")]
    return {"n_seeds": total, "n_collapsed": len(collapsed),
            "rate": (None if not total else round(len(collapsed) / total, 4)),
            "collapsed_seeds": collapsed,
            "note": "붕괴 = 학습 체크포인트가 전부 비자격 → 모방 초기화가 선택됐다"}


def rl_contribution(rows: Sequence[Mapping[str, Any]]) -> dict:
    """RL 기여(선택 − 모방)의 시드별 값과 요약. 없는 값은 세지 않고 적는다."""
    deltas = [(r.get("seed"), r.get("rl_reward_delta")) for r in rows]
    have = [float(d) for _, d in deltas if d is not None]
    return {"per_seed": [{"seed": s, "delta": d} for s, d in deltas],
            "n_with_value": len(have), "n_missing": len(deltas) - len(have),
            "mean": (None if not have else round(sum(have) / len(have), 4)),
            "min": (None if not have else round(min(have), 4)),
            "max": (None if not have else round(max(have), 4))}


def gate_purpose(rows: Sequence[Mapping[str, Any]], *, rule_ci=RULE_CI,
                 min_seeds: int = 2) -> dict:
    """관문의 **목적** 판정 (D191): 시드 단위로 본다.

    목적은 "RL이 신호를 쓰는 법을 **배울 수 있는가**"다. 그래서 시드 3개 중
    `min_seeds` 개 이상이 (1) `qualifies`(균형 + 퇴화 제외)이고 (2) 회피율 구간이
    사람 규칙과 **겹치면** 목적은 충족으로 본다.

    **원래 기준 1(합동)은 불합격으로 그대로 남는다** (D190) - 이 판정이 그것을
    덮어쓰지 않는다. 둘을 함께 적는 것이 이 수정의 조건이었다.
    """
    from scripts import f3_select as sel

    per_seed = []
    for row in rows:
        ok_balance = sel.qualifies(row)
        ci = row.get("avoid_ci95")
        ok_rule = bool(ci) and sel.overlaps(ci, rule_ci)
        per_seed.append({"seed": row.get("seed"), "qualifies": ok_balance,
                         "avoid_ci95": (list(ci) if ci else None),
                         "overlaps_rule": ok_rule,
                         "counts": bool(ok_balance and ok_rule),
                         "collapsed": bool(row.get("collapsed"))})
    passing = [p for p in per_seed if p["counts"]]
    return {"rule_ci95": list(rule_ci), "min_seeds": int(min_seeds),
            "n_seeds": len(per_seed), "n_passing": len(passing),
            "per_seed": per_seed,
            "purpose_met": len(passing) >= int(min_seeds),
            "criterion_1_pooled": ("불합격으로 그대로 남는다 (D190) - 이 판정이 "
                                   "그것을 덮어쓰지 않는다"),
            "note": "목적 = RL이 신호를 쓰는 법을 배울 수 있는가 (시드 단위, D191)"}


def paired_diff(rows_a: Sequence[Mapping[str, Any]],
                rows_b: Sequence[Mapping[str, Any]], *,
                iters: int = BOOTSTRAP_ITERS,
                seed: int = BOOTSTRAP_SEED) -> dict:
    """입력 간 비교의 주 통계 (2단계 사전 등록 5항, D192).

    두 입력이 **같은 시드 다섯 개를 공유**하므로 시드마다 `회피율(A) − 회피율(B)`를
    구하고 그 **평균**을 시드 군집 부트스트랩한다. 구간이 0을 **포함하지 않을
    때만** 순서를 주장한다 - 입력별 구간은 기술용이다.

    짝을 쓰는 근거 `[확실]`: 관문 재실행에서 ②와 ④의 순서가 실행 간에 뒤집혔다
    (D189). 두 입력이 같은 시드를 쓰면 그 실행 간 분산이 차이에서 상쇄된다.

    한쪽에만 있는 시드는 **버리지도 0으로 메우지도 않는다**(규칙 5) -
    `unmatched_a`·`unmatched_b`에 적고 공통 시드 수를 함께 보고한다.
    """
    by_a = {r.get("seed"): r for r in rows_a if r.get("avoid_rate") is not None}
    by_b = {r.get("seed"): r for r in rows_b if r.get("avoid_rate") is not None}
    shared = [s for s in by_a if s in by_b]
    per_seed = [{"seed": s,
                 "diff": round(float(by_a[s]["avoid_rate"])
                               - float(by_b[s]["avoid_rate"]), 6)}
                for s in shared]
    out = {"n_shared_seeds": len(shared),
           "per_seed": per_seed,
           "unmatched_a": [s for s in by_a if s not in by_b],
           "unmatched_b": [s for s in by_b if s not in by_a],
           "cluster": "시드", "iters": int(iters), "bootstrap_seed": int(seed),
           "statistic": "시드별 짝 차이의 평균 (사전 등록 5항, D192)"}
    if not per_seed:
        out.update({"point": None, "ci95": None, "excludes_zero": None,
                    "order_claimable": False, "direction": None,
                    "reason": "공통 시드가 없다 - 0으로 메우지 않는다"})
        return out
    diffs = [p["diff"] for p in per_seed]
    # 결론 문장은 "n/n 시드 같은 방향 + 구간"으로 쓴다 (사용자 지시 2026-10-25):
    # p 값은 시드 5개에서 분해능 바닥에 걸리므로(D197) 방향의 만장일치와 구간이
    # 근거다. 세는 것은 **점추정과 같은 부호인 시드 수**다.
    sign = 1.0 if sum(diffs) >= 0 else -1.0
    same = [d for d in diffs if (d > 0) == (sign > 0) and d != 0]
    rng = random.Random(seed)
    draws = []
    for _ in range(int(iters)):
        pick = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        draws.append(sum(pick) / len(pick))
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    point = sum(diffs) / len(diffs)
    excludes = bool(lo > 0.0 or hi < 0.0)
    out.update({"point": round(point, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "n_seeds_same_direction": len(same),
                "direction_unanimous": len(same) == len(diffs),
                "direction_phrase": (f"{len(same)}/{len(diffs)} 시드 같은 방향"),
                "excludes_zero": excludes,
                "order_claimable": excludes,
                "direction": (None if not excludes
                              else ("A > B" if point > 0 else "A < B")),
                "caveat": ("시드 수가 적으면 구간이 거칠다 (군집 부트스트랩의 성질)"
                           if len(diffs) < 5 else None)})
    return out
