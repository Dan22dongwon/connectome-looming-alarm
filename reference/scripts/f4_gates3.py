"""다음 실험용 **평가 관문 개선안** (D414 §4). 순수 규칙이고 측정을 읽지 않는다.

고쳐야 하는 것 `[확실]`: D412에 등록한 S4(폭주 비율)는 "P0 × 1.10 이하"였다.
P0의 폭주 비율이 **정확히 0**이었으므로 문턱도 0이 되어, 관문이 뜻하지 않게
"절대 0이어야 한다"로 바뀌었다. 나는 같은 함정을 T3에서는 알아보고 절대 기준
(T3a·T3b)을 따로 등록했는데 S4에는 넣지 않았다. **등록된 S4와 그 판정은
그대로 둔다** - 여기 적는 것은 다음 실험을 위한 별도 안이다.

세 가지를 고친다:

1. **바닥 기준선은 상대 마진을 쓰지 못한다.** `floor_guard`가 기준선이 바닥에
   붙은 관문에 절대 문턱이 등록되지 않으면 **거부한다** - 다음에 또 빠뜨릴 수
   없게 코드로 막는다.
2. **물리 안전 한계와 상대 성능 마진을 가른다.** `KIND`의 `physical`은 어떤
   마진으로도 완화되지 않고, `relative`만 마진을 받는다 (지시서 §4).
3. **평균을 판정에 쓰지 않는다.** 발 이동은 천장 없는 누적량이라 꼬리 하나가
   평균을 지배한다 (파일럿 P4: 평균 0.3993 가운데 **0.3628이 환경 9.4 %에서**
   왔고 몸통 중앙값은 0.0305 → 0.0365로 20 %만 올랐다). 판정은 **초과 비율**로
   하고 그 비율에 **정확 신뢰구간**(Clopper-Pearson)을 붙인다.

이 숫자를 언제 정했는가 `[확실]`: **파일럿 결과를 보고** 정했다. 그래서 파일럿에
소급해 적용하지 않으며, 다음 실험의 자료를 **모으기 전에** 등록해야 비로소
사전등록이 된다. 1.10 마진에 대해 지시서가 말한 것과 같은 조건이다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

#: `[확실]` 관문의 두 갈래. `physical`은 마진으로 완화하지 않는다.
KIND = ("physical", "relative")

#: `[확실]` 제안하는 **절대 폭주 비율 상한**. 왜 0.02인가: 등록된 정지 기준 ③은
#: 30 s 창에서 동시 공중 0회·발 이동 ≤ 0.05 m를 요구한다. 그 두 배를 넘는 행진은
#: 눈에 보이는 결함이므로 2 %는 "탐색 단계에서 봐주는 천장"이고 목표가 아니다.
#: 파일럿 실측은 P1 3.1 % · P5 4.3 % · P2 7.8 % · P3 9.0 % · P4 9.4 %로 **전부
#: 이 천장 위**다 - 느슨하게 잡은 천장도 넘지 못했다는 뜻이다.
ABSOLUTE_RUNAWAY_SHARE = 0.02
#: `[확실]` 폭주의 뜻은 D412와 같게 둔다 - 뜻을 바꾸면 과거 수치와 못 견준다.
RUNAWAY_FOOT_TRAVEL_M = 0.1
#: `[확실]` 판정에 쓰는 신뢰수준. 양쪽 5 %이므로 한쪽 상한은 97.5 %다.
CONFIDENCE = 0.95
#: `[확실]` 기준선이 '바닥'인지 보는 눈금. 비율은 0이면 바닥이고, 그 밖의 양은
#: 이 값보다 작으면 바닥으로 본다 (0으로 나누기와 같은 자리).
FLOOR_EPS = 1e-9


# --------------------------------------------------------------------------- #
# 정확 이항 신뢰구간 (scipy 없이)
# --------------------------------------------------------------------------- #

def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X ≤ k). n이 수천이어도 괜찮은 직접 합이다."""
    k, n = int(k), int(n)
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    p = float(p)
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1)
                          - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
    return min(1.0, total)


def clopper_pearson_upper(k: int, n: int,
                          confidence: float = CONFIDENCE) -> float:
    """비율의 **정확 상한**. `k = 0`이면 `1 − (α/2)^(1/n)`과 같다."""
    if n <= 0:
        raise ValueError("n은 1 이상이어야 한다")
    k = int(k)
    if k >= n:
        return 1.0
    alpha = 1.0 - float(confidence)
    target = alpha / 2.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if binomial_cdf(k, n, mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_lower(k: int, n: int,
                          confidence: float = CONFIDENCE) -> float:
    """비율의 정확 하한. `k = 0`이면 0이다."""
    if n <= 0:
        raise ValueError("n은 1 이상이어야 한다")
    k = int(k)
    if k <= 0:
        return 0.0
    alpha = 1.0 - float(confidence)
    target = alpha / 2.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - binomial_cdf(k - 1, n, mid) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def share_interval(k: int, n: int, confidence: float = CONFIDENCE) -> dict:
    return {"k": int(k), "n": int(n),
            "share": None if n <= 0 else round(int(k) / int(n), 6),
            "lower": round(clopper_pearson_lower(k, n, confidence), 6),
            "upper": round(clopper_pearson_upper(k, n, confidence), 6),
            "confidence": confidence}


# --------------------------------------------------------------------------- #
# 표본 수와 검정력
# --------------------------------------------------------------------------- #

def max_pass_count(n: int, ceiling: float = ABSOLUTE_RUNAWAY_SHARE,
                   confidence: float = CONFIDENCE) -> int:
    """`n` 환경에서 **통과로 판정될 수 있는 최대 폭주 개수**. 없으면 −1이다."""
    best = -1
    for k in range(0, int(n) + 1):
        if clopper_pearson_upper(k, n, confidence) <= ceiling:
            best = k
        else:
            break
    return best


def required_envs(ceiling: float = ABSOLUTE_RUNAWAY_SHARE, allowed_count: int = 0,
                  confidence: float = CONFIDENCE, *, cap: int = 20000) -> int | None:
    """`allowed_count`개까지 보이고도 통과하려면 환경이 몇 개 필요한가."""
    n = max(1, int(allowed_count) + 1)
    while n <= cap:
        if clopper_pearson_upper(allowed_count, n, confidence) <= ceiling:
            return n
        n += 1
    return None


def pass_probability(n: int, true_share: float,
                     ceiling: float = ABSOLUTE_RUNAWAY_SHARE,
                     confidence: float = CONFIDENCE) -> float:
    """참 비율이 `true_share`일 때 이 관문을 통과할 확률 (검정력의 짝)."""
    k_max = max_pass_count(n, ceiling, confidence)
    if k_max < 0:
        return 0.0
    return binomial_cdf(k_max, n, true_share)


def sample_size_table(ns: Sequence[int] = (256, 512, 1024, 2048),
                      true_shares: Sequence[float] = (0.0, 0.002, 0.005, 0.01, 0.02,
                                                      0.05),
                      ceiling: float = ABSOLUTE_RUNAWAY_SHARE,
                      confidence: float = CONFIDENCE) -> list[dict]:
    rows = []
    for n in ns:
        k_max = max_pass_count(n, ceiling, confidence)
        rows.append({
            "n_envs": int(n),
            "max_pass_count": k_max,
            "resolution_zero_upper": round(
                clopper_pearson_upper(0, n, confidence), 6),
            "pass_probability": {f"{p:g}": round(
                pass_probability(n, p, ceiling, confidence), 4)
                for p in true_shares},
        })
    return rows


# --------------------------------------------------------------------------- #
# 바닥 기준선 막기 - D412 S4의 빠뜨림을 코드로 못하게 한다
# --------------------------------------------------------------------------- #

def baseline_at_floor(baseline: float | None, *, lower_is_better: bool,
                      eps: float = FLOOR_EPS) -> bool | None:
    """기준선이 더 좋아질 수 없는 **바닥**에 붙었는가. 값이 없으면 `None`이다."""
    if baseline is None:
        return None
    if not lower_is_better:
        return False                 # 클수록 좋은 양에는 '0 바닥' 함정이 없다
    return abs(float(baseline)) <= eps


def resolve_threshold(gate: Mapping[str, Any], baseline: float | None,
                      relative_margin: float) -> dict:
    """관문 하나의 문턱을 정한다.

    규칙 `[확실]`:

    - `kind == "physical"`이면 **등록된 절대 문턱**을 쓴다. 마진을 곱하지 않는다.
    - `kind == "relative"`이고 기준선이 바닥이 아니면 상대 문턱(`기준선 × 마진`)과
      절대 문턱 가운데 **더 엄한 쪽**이 묶는다 - 후보는 기준선보다 10 % 넘게
      나빠져서도 안 되고 절대 천장을 넘어서도 안 된다.
    - `kind == "relative"`인데 기준선이 **바닥**이면 등록된 절대 문턱으로
      **갈아탄다**. 절대 문턱이 없으면 `ValueError`를 낸다 - 이것이 S4에서
      내가 빠뜨린 자리이고, 다음에는 코드가 먼저 멈춘다.
    """
    kind = gate.get("kind")
    if kind not in KIND:
        raise ValueError(f"관문 갈래를 모른다: {kind}")
    absolute = gate.get("absolute")
    lower_is_better = bool(gate.get("lower_is_better", True))
    if kind == "physical":
        if absolute is None:
            raise ValueError(f"{gate.get('id')}: 물리 안전 관문에 절대 문턱이 없다")
        return {"threshold": float(absolute), "basis": "absolute",
                "margin_applied": False}
    floor = baseline_at_floor(baseline, lower_is_better=lower_is_better)
    if floor is None:
        return {"threshold": None, "basis": "기준선이 없다", "margin_applied": False}
    if floor:
        if absolute is None:
            raise ValueError(
                f"{gate.get('id')}: 기준선이 바닥(0)인데 절대 문턱이 등록되지 "
                f"않았다 - 상대 마진 {relative_margin}을 쓰면 문턱이 0이 되어 "
                f"관문의 뜻이 바뀐다 (D412 S4와 같은 자리)")
        return {"threshold": float(absolute), "basis": "absolute (기준선 바닥)",
                "margin_applied": False}
    relative = (float(baseline) * float(relative_margin) if lower_is_better
                else float(baseline) / float(relative_margin))
    if absolute is None:
        return {"threshold": relative, "basis": "relative",
                "margin_applied": True, "threshold_relative": relative,
                "threshold_absolute": None}
    binding = (min(relative, float(absolute)) if lower_is_better
               else max(relative, float(absolute)))
    basis = "relative" if binding == relative else "absolute (더 엄하다)"
    return {"threshold": binding, "basis": basis,
            "margin_applied": binding == relative,
            "threshold_relative": relative,
            "threshold_absolute": float(absolute)}


# --------------------------------------------------------------------------- #
# 평균을 판정에 쓰지 못하게 한다
# --------------------------------------------------------------------------- #

#: `[확실]` 천장 없는 **누적** 양들. 평균을 판정 통계로 쓰면 꼬리가 지배한다.
UNBOUNDED_CUMULATIVE = ("foot_travel_m", "false_alarm_travel_m",
                        "coast_after_release_m")


def statistic_problems(plan: Sequence[Mapping[str, Any]]) -> list[str]:
    """판정 계획이 꼬리에 휘둘리는 통계를 쓰는지."""
    problems: list[str] = []
    for row in plan:
        metric = row.get("metric")
        stat = row.get("statistic")
        if metric in UNBOUNDED_CUMULATIVE and stat == "mean":
            problems.append(
                f"{row.get('id')}: '{metric}'은 천장 없는 누적량이므로 "
                f"평균을 판정에 쓰지 않는다 - 초과 비율이나 중앙값·p95를 쓴다")
        if stat == "share" and row.get("interval") != "clopper_pearson":
            problems.append(
                f"{row.get('id')}: 비율 판정에는 정확 신뢰구간을 붙인다")
    return problems


# --------------------------------------------------------------------------- #
# 제안하는 관문 묶음
# --------------------------------------------------------------------------- #

#: `[확실]` S4를 가름한 두 관문 + 물리 안전 쪽. 값은 **다음 실험 전에** 등록해야
#: 사전등록이 된다. `absolute`가 비어 있는 relative 관문은 `resolve_threshold`가
#: 거부한다.
PROPOSED_GATES: tuple[dict[str, Any], ...] = (
    {"id": "S4a", "kind": "relative", "lower_is_better": True,
     "metric": "runaway_share", "statistic": "share", "interval": "clopper_pearson",
     "absolute": ABSOLUTE_RUNAWAY_SHARE,
     "what": "30 s 정지 창에서 발 경로가 0.1 m를 넘은 환경의 비율",
     "decide_on": "정확 95 % 상한이 문턱 이하",
     "why": ("S4의 자리를 메운다. 기준선이 0이어도 뜻이 바뀌지 않는다 - "
             "바닥이면 절대 문턱 0.02로 갈아탄다")},
    {"id": "S4b", "kind": "relative", "lower_is_better": True,
     "metric": "foot_travel_m", "statistic": "median", "interval": "bootstrap",
     "absolute": 0.05,
     "what": "정지 창 발 경로의 **중앙값**",
     "decide_on": "중앙값이 문턱 이하",
     "why": ("몸통이 나빠졌는지 본다. 꼬리와 몸통을 **따로** 보아야 "
             "'9 %가 평균을 지배'하는 일을 판정이 알아챈다")},
    {"id": "S4c", "kind": "physical", "lower_is_better": True,
     "metric": "fall_rate", "statistic": "share", "interval": "clopper_pearson",
     "absolute": 0.0,
     "what": "정지 창의 낙상 비율",
     "decide_on": "관측 0 (상한은 보고만 한다)",
     "why": "물리 안전이므로 마진으로 완화하지 않는다 (지시서 §4)"},
    {"id": "S4d", "kind": "physical", "lower_is_better": True,
     "metric": "airborne_both_count", "statistic": "count", "interval": "none",
     "absolute": 0.0,
     "what": "정지 창의 동시 공중 횟수",
     "decide_on": "0",
     "why": "등록 기준 ③과 같은 뜻을 유지한다 - 뜻을 바꾸면 과거와 못 견준다"},
)

#: `[확실]` 쓰지 말아야 할 판정 - 파일럿에서 실제로 쓴 꼴이다.
REJECTED_STATISTICS: tuple[dict[str, str], ...] = (
    {"id": "S4(등록판)", "why": "기준선 0에 상대 마진 1.10 → 문턱 0 → 뜻이 바뀐다"},
    {"id": "발 이동 평균", "why": "천장 없는 누적량의 평균은 꼬리가 지배한다"},
    {"id": "발 이동 p95", "why": "폭주 비율이 5 %를 넘나들면 p95가 몸통과 꼬리를 오간다"},
)


def gate_table(baselines: Mapping[str, float | None], relative_margin: float,
               gates: Sequence[Mapping[str, Any]] = PROPOSED_GATES) -> list[dict]:
    """관문마다 문턱이 어떻게 정해지는지. 값 판정은 하지 않는다."""
    rows = []
    for gate in gates:
        baseline = baselines.get(gate["metric"])
        try:
            resolved = resolve_threshold(gate, baseline, relative_margin)
            error = None
        except ValueError as exc:
            resolved = {"threshold": None, "basis": "거부", "margin_applied": False}
            error = str(exc)
        rows.append({**{k: gate[k] for k in ("id", "kind", "metric", "statistic",
                                             "what", "decide_on", "why")},
                     "baseline": baseline, **resolved, "error": error})
    return rows


def judge_share(k: int, n: int, gate: Mapping[str, Any],
                baseline: float | None, relative_margin: float,
                confidence: float = CONFIDENCE) -> dict:
    """비율 관문 하나의 판정. 통과 여부는 **상한**으로 본다."""
    resolved = resolve_threshold(gate, baseline, relative_margin)
    interval = share_interval(k, n, confidence)
    threshold = resolved["threshold"]
    verdict = None if threshold is None else interval["upper"] <= threshold
    return {**interval, **resolved, "verdict": verdict,
            "point_passes": None if threshold is None
            else interval["share"] <= threshold}


# --------------------------------------------------------------------------- #
# 제안서 쓰기
# --------------------------------------------------------------------------- #

#: `[확실]` 파일럿이 쓴 기준선 (P0, 검증 시드 20261119). 제안의 문턱이 어떻게
#: 정해지는지 보이기 위한 **예시 입력**이고, 다음 실험의 기준선은 다시 잰다.
PILOT_BASELINES: dict[str, float | None] = {
    "runaway_share": 0.0,
    "foot_travel_m": 0.0303,
    "fall_rate": 0.0039,
    "airborne_both_count": 0.0,
}
#: `[확실]` 파일럿 실측 폭주 개수 (환경 256개). **사후 적용이고 소급 판정이 아니다.**
PILOT_RUNAWAY_COUNTS: dict[str, int] = {"P0": 0, "P1": 8, "P2": 20, "P3": 23,
                                        "P4": 24, "P5": 11}
#: `[확실]` 다음 실험에 권하는 환경 수. 256으로는 문턱 0.02에서 통과 가능한
#: 폭주 개수가 **0개**라 절대 문턱이 다시 "정확히 0"으로 퇴화한다.
RECOMMENDED_ENVS = 512


def proposal(relative_margin: float = 1.10) -> dict:
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    from scripts import f4_gates2 as g2

    table = gate_table(PILOT_BASELINES, relative_margin)
    for row in table:
        # 기준선이 이 관문을 통과하는가 - 통과하지 못하는 관문은 **선정에 쓰지
        # 못한다**(D411에서 배운 자리). 안전 관문은 그래도 남긴다: 기준선이
        # 떨어진다는 사실 자체가 보고할 내용이다.
        row["baseline_passes"] = g2.gate_discriminates(
            row["baseline"], row["threshold"],
            lower_is_better=bool(row["metric"] != "unused"))
        row["role"] = ("선정관문" if row["baseline_passes"]
                       else "진전관문 (기준선이 떨어진다 - 선정에 쓰지 못한다)"
                       if row["baseline_passes"] is False else "판정 불가")
    applied = {}
    for arm, k in PILOT_RUNAWAY_COUNTS.items():
        applied[arm] = judge_share(k, 256, PROPOSED_GATES[0],
                                   PILOT_BASELINES["runaway_share"],
                                   relative_margin)
    return {
        "stage": "f4_gates3_proposal",
        "registered": "D414 §4 (다음 실험용 제안 - 등록 전이다)",
        "fixes": {
            "problem": ("D412 S4는 '기준선 × 1.10'이었고 기준선이 정확히 0이라 "
                        "문턱도 0이 되었다 - 상대 관문이 절대 관문으로 바뀌었다"),
            "kept": "등록된 S4와 그 판정은 **바꾸지 않는다** (지시서 §4)",
            "guard": ("`resolve_threshold`가 바닥 기준선 + 절대 문턱 없음을 "
                      "`ValueError`로 거부한다 - 같은 빠뜨림을 코드가 막는다"),
            "separation": ("`kind == 'physical'`은 어떤 마진도 받지 않는다. "
                           "상대 마진은 `kind == 'relative'`에만 쓴다"),
            "statistic": ("천장 없는 누적량의 **평균**을 판정에서 뺀다 - "
                          "`statistic_problems`가 거부한다"),
        },
        "absolute_runaway_share": ABSOLUTE_RUNAWAY_SHARE,
        "runaway_definition_m": RUNAWAY_FOOT_TRAVEL_M,
        "confidence": CONFIDENCE,
        "decision_rule": "정확(Clopper-Pearson) 95 % 상한이 문턱 이하일 때만 통과",
        "gates": table,
        "rejected_statistics": [dict(r) for r in REJECTED_STATISTICS],
        "sample_size": sample_size_table(),
        "recommended_envs": RECOMMENDED_ENVS,
        "recommended_envs_why": (
            f"환경 256개에서는 문턱 {ABSOLUTE_RUNAWAY_SHARE}을 통과할 수 있는 폭주 "
            f"개수가 {max_pass_count(256)}개뿐이다 - 절대 문턱이 다시 '정확히 0'으로 "
            f"퇴화한다. 512개면 {max_pass_count(512)}개까지 보이고도 통과할 수 있고, "
            f"참 비율 0.5 %인 조건을 "
            f"{pass_probability(512, 0.005):.0%} 확률로 통과시킨다"),
        "required_envs_by_allowance": {
            str(k): required_envs(allowed_count=k) for k in (0, 1, 2, 4, 8)},
        "applied_to_pilot_post_hoc": applied,
        "post_hoc_note": ("[확실] 이 문턱은 **파일럿 결과를 보고** 정했다. 파일럿에 "
                          "소급해 사전등록된 기준으로 쓰지 않는다 - 위 적용은 "
                          "'새 기준으로 읽으면 어떻게 보이는가'일 뿐이고, "
                          "어느 조건도 통과하지 못한다는 점만 달라지지 않는다"),
        "note": ("[확실] 물리 안전 한계(낙상·동시 공중)는 1.10이든 다른 값이든 "
                 "어떤 상대 마진으로도 완화하지 않는다"),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--margin", type=float, default=1.10)
    args = parser.parse_args(argv)
    payload = proposal(args.margin)
    problems = statistic_problems(PROPOSED_GATES)
    if problems:
        print("제안 자체가 규칙을 어긴다:", problems)
        return 1
    print(f"절대 폭주 비율 상한 {payload['absolute_runaway_share']} · "
          f"{payload['decision_rule']}")
    for row in payload["gates"]:
        print(f"  {row['id']:5} {row['kind']:9} {row['metric']:20} "
              f"기준선 {row['baseline']} → 문턱 {row['threshold']} ({row['basis']})")
    print("\n표본 수")
    for row in payload["sample_size"]:
        print(f"  n={row['n_envs']:5d} 통과 가능 최대 {row['max_pass_count']:3d}개 · "
              f"0관측 상한 {row['resolution_zero_upper']:.5f} · "
              f"참 0.5 %를 통과시킬 확률 {row['pass_probability']['0.005']:.3f}")
    print(f"  권하는 환경 수 {payload['recommended_envs']}")
    print("\n파일럿을 새 기준으로 읽으면 (사후, 소급 아님)")
    for arm, block in payload["applied_to_pilot_post_hoc"].items():
        mark = "통과" if block["verdict"] else "탈락"
        print(f"  {arm}: {block['k']}/{block['n']} = {block['share']:.4f} "
              f"95%CI [{block['lower']:.4f}, {block['upper']:.4f}] → {mark}")
    if args.write:
        out = Path(__file__).resolve().parent.parent / "reports" / "f4" / \
            "f4_gates3_proposal.json"
        out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
