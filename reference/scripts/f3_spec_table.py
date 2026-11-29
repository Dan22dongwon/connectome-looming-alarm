""""GF가 특별한가" 1단계 표 · 짝 비교 · **판정** (D200, 학습 없음).

판정 기준은 **실행 전에** 등록했다 (D200):

- (가) **"GF 특이"** — ⑥이 Q1의 **다른 유형 전부보다 높고**(짝 차이 구간 0 미포함)
  **Q2(섞은 회로의 GF 자리)보다도 높다**.
- (나) **"좁은 판독 효과"** — 좁은 판독(Q1의 다른 유형 + Q3) 중 **과반**이 ⑥과
  **구간이 겹친다**.
- (다) **"배선이 GF 우위를 만든다"** — ⑥ > Q2 (짝 차이 구간 0 미포함).

짝 비교 `[확실]`: 판독마다 **같은 시드·같은 환경·같은 하위 제어기**로 돌았으므로
`(환경, 에피소드 번호)`가 같으면 **같은 공**이다. 그것을 믿지 않고 줄의
`has_ball`·`bearing_deg`로 **확인**하고, 맞지 않는 칸은 **수를 적고 뺀다**(규칙 5).
구간은 군집 부트스트랩이고 **군집은 환경 32개**다 — 절차는 D192(군집 = 시드)와
같고 군집의 정의만 다르다(시험으로 고정).

한계 `[확실]`: 판독마다 **한 번** 돌았으므로 이 구간에는 **실행 간 분산이 들어
있지 않다**. 규칙 정책은 학습이 없어 실행 간 분산이 작지만 0은 아니다.

    python scripts/f3_spec_table.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

GF = "circuit_gf"
#: ③과 **같은 섞기 실현**인 Q2 판독 (D200이 등록한 하나 - [탐색]으로 병기)
SHUFFLED_GF_ONE = "circuit_shuffled_gf"
SPEC_DIR = PROJECT_ROOT / "reports" / "f3_spec"
READOUT_REPORT = PROJECT_ROOT / "reports" / "f3_gf_readouts.json"
BOOTSTRAP_ITERS = 10_000
BOOTSTRAP_SEED = 20271101
#: 같은 공인지 보는 허용 오차 (방위는 소수 둘째 자리까지 적힌다)
BEARING_TOL_DEG = 0.05
ALPHA = 0.05

#: D204가 같은 적합 보고서에 **더한** Q3 섞기 판독은 1단계 표에서 **뺀다**.
#: 왜 `[확실]`: 1단계는 D200·D201이 등록한 22개 판독으로 **끝난 배치**다. 적합
#: 보고서(`f3_gf_readouts.json`)에 D204가 이름 5개를 덧붙였으므로(`--append`),
#: 그대로 다시 모으면 판정 (나)의 분모가 **11 → 16으로 바뀐다** - 끝난 등록이
#: 결과를 본 뒤에 바뀌는 것이다. D204의 판정은 `scripts/f3_q3_wiring.py`가
#: **따로** 낸다(같은 통계, 다른 보고서).
STAGE1_EXCLUDED = ("circuit_pattern_hemi2_s1", "circuit_pattern_hemi2_s2",
                   "circuit_pattern_hemi2_s3", "circuit_pattern_hemi2_s4",
                   "circuit_pattern_hemi2_s5")


def pair_episodes(rows_a: Sequence[Mapping[str, Any]],
                  rows_b: Sequence[Mapping[str, Any]], *,
                  tol: float = BEARING_TOL_DEG) -> dict:
    """`(환경, 에피소드 번호)`로 짝을 맞추고 **같은 공인지 확인**한다."""
    def index(rows):
        out, no_key = {}, 0
        for row in rows:
            if row.get("env_id") is None or row.get("episode_index") is None:
                no_key += 1
                continue
            out[(int(row["env_id"]), int(row["episode_index"]))] = row
        return out, no_key

    by_a, no_key_a = index(rows_a)
    by_b, no_key_b = index(rows_b)
    shared = [k for k in by_a if k in by_b]
    pairs, mismatch, examples = [], 0, []
    null_pairs, missing_outcome = 0, 0
    for key in shared:
        a, b = by_a[key], by_b[key]
        if bool(a.get("has_ball")) != bool(b.get("has_ball")) or (
                bool(a.get("has_ball"))
                and abs(float(a.get("bearing_deg") or 0.0)
                        - float(b.get("bearing_deg") or 0.0)) > tol):
            mismatch += 1
            if len(examples) < 5:
                examples.append({"key": list(key),
                                 "a": {"has_ball": a.get("has_ball"),
                                       "bearing_deg": a.get("bearing_deg")},
                                 "b": {"has_ball": b.get("has_ball"),
                                       "bearing_deg": b.get("bearing_deg")}})
            continue
        if not bool(a.get("has_ball")):
            null_pairs += 1
            continue
        if "hit" not in a or "hit" not in b:
            missing_outcome += 1
            continue
        pairs.append({"env_id": int(key[0]), "episode_index": int(key[1]),
                      "bearing_deg": a.get("bearing_deg"),
                      "avoid_a": 0.0 if bool(a["hit"]) else 1.0,
                      "avoid_b": 0.0 if bool(b["hit"]) else 1.0})
    return {"pairs": pairs, "n_pairs": len(pairs), "n_null_pairs": null_pairs,
            "n_mismatched": mismatch, "mismatch_examples": examples or None,
            "n_missing_outcome": missing_outcome,
            "n_unmatched_a": len([k for k in by_a if k not in by_b]),
            "n_unmatched_b": len([k for k in by_b if k not in by_a]),
            "n_without_key_a": no_key_a, "n_without_key_b": no_key_b,
            "rule": ("같은 시드·같은 환경·같은 에피소드 번호 = 같은 공. "
                     "`has_ball`·`bearing_deg`로 확인하고 맞지 않으면 뺀다")}


def _per_env_diffs(pairs: Sequence[Mapping[str, Any]]) -> list[dict]:
    """환경마다 (회피율 A − 회피율 B). 환경의 처음 나온 순서를 지킨다."""
    order, bucket = [], {}
    for pair in pairs:
        env = int(pair["env_id"])
        if env not in bucket:
            order.append(env)
            bucket[env] = {"a": [], "b": []}
        bucket[env]["a"].append(float(pair["avoid_a"]))
        bucket[env]["b"].append(float(pair["avoid_b"]))
    out = []
    for env in order:
        a, b = bucket[env]["a"], bucket[env]["b"]
        rate_a, rate_b = sum(a) / len(a), sum(b) / len(b)
        out.append({"env_id": env, "n_ball": len(a),
                    "avoid_a": round(rate_a, 6), "avoid_b": round(rate_b, 6),
                    "diff": round(rate_a - rate_b, 6)})
    return out


REPEAT_DIR = PROJECT_ROOT / "runs" / "f3_spec" / "no_pair_keys"


def run_to_run_spread(*, spec_dir=SPEC_DIR, repeat_dir=REPEAT_DIR) -> dict:
    """같은 판독을 **두 번** 돌린 폭 (D202). 없으면 `None`을 적는다.

    1단계는 한 번 돌다가 짝 열 결함(D202)으로 **다시 돌았다**. 그래서 7개 판독의
    회피율이 **두 번** 재어져 있다 - 앞선 실행은 `runs/f3_spec/no_pair_keys/`에
    보존했다. 두 값의 차가 **실행 간 퍼짐**이고, 이보다 작은 판독 간 차이는
    "구별된다"고 말할 수 없다. 퍼짐의 기준값은 **최대 |차|**로 둔다(보수적).
    """
    def rate_of(path) -> float | None:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        row = next((r for r in payload.get("rows", [])
                    if r.get("signal") == "폐루프 (실제 감지기)"), None)
        return None if row is None else row.get("avoid_rate")

    repeats = []
    for first in sorted(Path(repeat_dir).glob("f3_spec_*.json")) if Path(
            repeat_dir).is_dir() else []:
        name = first.name[len("f3_spec_"):-len(".json")]
        before, after = rate_of(first), rate_of(Path(spec_dir) / first.name)
        if before is None or after is None:
            continue
        repeats.append({"readout": name, "first": before, "second": after,
                        "abs_diff": round(abs(after - before), 4)})
    diffs = [r["abs_diff"] for r in repeats]
    return {"n_repeated": len(repeats), "repeats": repeats,
            "max_abs_diff": (max(diffs) if diffs else None),
            "median_abs_diff": (round(sorted(diffs)[len(diffs) // 2], 4)
                                if diffs else None),
            "spread_used": (max(diffs) if diffs else None),
            "rule": ("같은 판독·같은 시드를 두 번 돌린 **최대 |차|**를 실행 간 "
                     "퍼짐으로 쓴다 (D202). 폐루프는 결정적이지 않다 - 감지기가 "
                     "에피소드 길이를 바꾸면 뒤의 공 뽑기가 달라진다"),
            "source": str(repeat_dir)}


def env_rates(rows: Sequence[Mapping[str, Any]]) -> dict[int, dict]:
    """환경마다 (피한 공 수, 공 수). 결과가 없는 줄은 **분모에 남긴다**(규칙 5)."""
    out: dict[int, dict] = {}
    for row in rows:
        if not row.get("has_ball") or row.get("env_id") is None:
            continue
        slot = out.setdefault(int(row["env_id"]), {"n_ball": 0, "n_avoided": 0,
                                                   "n_without_outcome": 0})
        slot["n_ball"] += 1
        hit = row.get("hit")
        if hit is None:
            slot["n_without_outcome"] += 1
        elif not hit:
            slot["n_avoided"] += 1
    return out


def run_diff_by_env(rows_a: Sequence[Mapping[str, Any]],
                    rows_b: Sequence[Mapping[str, Any]], *,
                    iters: int = BOOTSTRAP_ITERS,
                    seed: int = BOOTSTRAP_SEED,
                    run_to_run: float | None = None) -> dict:
    """두 **실행**의 회피율 차이 + 군집 부트스트랩 구간. 군집은 **환경**이다 (D202).

    왜 에피소드 짝이 아닌가 `[확실]`: 폐루프에서는 감지기가 **에피소드의 길이를
    바꾼다** - 피하면 더 오래 산다. 그래서 같은 시드라도 `(환경 · 에피소드 번호)`
    칸에 **다른 공**이 온다. 실측: ⑥ 대 DNp01에서 같은 열쇠 2,226개 중 공 여부가
    맞는 것이 52.9%이고, 둘 다 공인 574칸 중 **방위까지 같은 것은 40칸**이다
    (환경 0에서 0·1번은 같고 2번부터 갈라진다). 에피소드 짝은 **쓸 수 없다**.

    그래서 환경을 **군집**으로 두고 두 실행의 회피율 차이를 잰다: 환경 32개를
    (두 실행에서 **같은 환경 번호끼리**) 다시 뽑아 각 실행의 회피율을 다시 세고
    그 차이의 분포로 구간을 만든다. 이것은 **같은 공의 짝 비교가 아니다** - 환경
    수준에서 맞춘 두 독립 실행의 차이다. 이름과 한계를 그대로 적는다.

    `run_to_run`을 주면 **실행 간 퍼짐**보다 작은 차이는 `separable: False`로
    적는다 - 구간이 0을 비켜도 그 차이는 같은 판독을 두 번 돌린 폭 안에 있다.
    """
    a, b = env_rates(rows_a), env_rates(rows_b)
    shared = sorted(set(a) & set(b))
    out = {"n_envs": len(shared), "cluster": "환경", "iters": int(iters),
           "bootstrap_seed": int(seed),
           "statistic": "두 실행의 회피율 차이 (A − B), 군집 = 환경 (D202)",
           "pairing": "환경 번호로만 맞췄다 - **같은 공의 짝이 아니다**",
           "n_envs_only_a": len(set(a) - set(b)),
           "n_envs_only_b": len(set(b) - set(a)),
           "limit": ("판독마다 **한 번** 돌았다 - 이 구간에 실행 간 분산은 들어 "
                     "있지 않다. `separable`로 따로 적는다")}
    if not shared:
        out.update({"point": None, "ci95": None, "excludes_zero": None,
                    "order_claimable": False, "separable": None,
                    "reason": "두 실행에 같은 환경이 없다 - 0으로 메우지 않는다"})
        return out

    def rate(table, envs) -> float | None:
        n = sum(table[e]["n_ball"] for e in envs)
        if n == 0:
            return None
        return sum(table[e]["n_avoided"] for e in envs) / n

    point_a, point_b = rate(a, shared), rate(b, shared)
    per_env = []
    for env in shared:
        ra = (a[env]["n_avoided"] / a[env]["n_ball"]) if a[env]["n_ball"] else None
        rb = (b[env]["n_avoided"] / b[env]["n_ball"]) if b[env]["n_ball"] else None
        per_env.append({"env_id": env, "rate_a": ra, "rate_b": rb,
                        "n_ball_a": a[env]["n_ball"], "n_ball_b": b[env]["n_ball"],
                        "diff": (None if ra is None or rb is None else
                                 round(ra - rb, 4))})
    rng = random.Random(seed)
    draws = []
    for _ in range(int(iters)):
        pick = [shared[rng.randrange(len(shared))] for _ in shared]
        ra, rb = rate(a, pick), rate(b, pick)
        if ra is not None and rb is not None:
            draws.append(ra - rb)
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    point = point_a - point_b
    excludes = bool(lo > 0.0 or hi < 0.0)
    same = [e for e in per_env if e["diff"] is not None
            and (e["diff"] > 0) == (point > 0) and e["diff"] != 0]
    separable = (None if run_to_run is None
                 else bool(abs(point) > float(run_to_run)))
    out.update({
        "rate_a": round(point_a, 4), "rate_b": round(point_b, 4),
        "point": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "excludes_zero": excludes,
        "n_envs_same_direction": len(same),
        "direction_phrase": f"{len(same)}/{len(per_env)} 환경 같은 방향",
        "run_to_run_spread": run_to_run, "separable": separable,
        "order_claimable": bool(excludes and separable is not False),
        "direction": (None if not excludes else ("A > B" if point > 0 else "A < B")),
        "per_env": per_env,
        "n_without_outcome": sum(a[e]["n_without_outcome"] for e in shared)
                             + sum(b[e]["n_without_outcome"] for e in shared)})
    return out


def paired_diff_by_env(pairs: Sequence[Mapping[str, Any]], *,
                       iters: int = BOOTSTRAP_ITERS,
                       seed: int = BOOTSTRAP_SEED) -> dict:
    """짝 차이의 평균 + 군집 부트스트랩 구간. **군집은 환경**이다.

    절차는 `f3_seed_table.paired_diff`(군집 = 시드)와 **같다** - 군집의 정의만
    다르다(시험으로 고정). 구간이 0을 **포함하지 않을 때만** 순서를 주장한다.
    """
    per_env = _per_env_diffs(pairs)
    out = {"n_envs": len(per_env), "per_env": per_env, "cluster": "환경",
           "iters": int(iters), "bootstrap_seed": int(seed),
           "statistic": "환경별 짝 차이(회피율)의 평균 (D200)",
           "limit": ("판독마다 **한 번** 돌았다 - 이 구간에 실행 간 분산은 "
                     "들어 있지 않다")}
    if not per_env:
        out.update({"point": None, "ci95": None, "excludes_zero": None,
                    "order_claimable": False, "direction": None,
                    "direction_phrase": None,
                    "reason": "짝이 된 공이 없다 - 0으로 메우지 않는다"})
        return out
    diffs = [p["diff"] for p in per_env]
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
    out.update({"point": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)],
                "n_envs_same_direction": len(same),
                "direction_unanimous": len(same) == len(diffs),
                "direction_phrase": f"{len(same)}/{len(diffs)} 환경 같은 방향",
                "excludes_zero": excludes, "order_claimable": excludes,
                "direction": (None if not excludes
                              else ("A > B" if point > 0 else "A < B"))})
    return out


def correct_env(pairs: Sequence[Mapping[str, Any]], *, alpha: float = ALPHA,
                iters: int = BOOTSTRAP_ITERS, seed: int = BOOTSTRAP_SEED) -> dict:
    """다중 비교 보정 `[탐색]` — D197 방식, 군집만 환경이다.

    **부호뒤집기 정확 검정은 쓰지 않는다** `[확실: 산수]`: 군집이 32개면 2³²가지
    배정을 다 셀 수 없다. 대신 같은 뽑기의 부트스트랩 양측 p에 Holm을 적용한다 -
    시드 5개 표(D197)의 0.0625 바닥은 **여기에는 적용되지 않는다**(군집 32개).
    """
    from scripts.f3_multiplicity import (bootstrap_draws, bootstrap_p, holm,
                                         percentile_interval)

    usable = [p for p in pairs if (p.get("diff_rows") or [])]
    m = len(usable)
    rows = []
    for pair in usable:
        diffs = [float(x["diff"]) for x in pair["diff_rows"]]
        draws = bootstrap_draws(diffs, iters=iters, seed=seed)
        rows.append({
            "a": pair.get("a"), "b": pair.get("b"), "question": pair.get("question"),
            "n_envs": len(diffs), "point": pair.get("point"),
            "registered_ci95": pair.get("ci95"),
            "registered_excludes_zero": pair.get("excludes_zero"),
            "uncorrected_ci95": percentile_interval(draws, alpha),
            "bonferroni_alpha": round(alpha / max(1, m), 6),
            "bonferroni_ci95": percentile_interval(draws, alpha / max(1, m)),
            "bootstrap_p": bootstrap_p(draws)})
    for row in rows:
        ci = row["bonferroni_ci95"]
        row["bonferroni_excludes_zero"] = (
            None if ci is None else bool(ci[0] > 0.0 or ci[1] < 0.0))
    for row, got in zip(rows, holm([r["bootstrap_p"]["p"] for r in rows],
                                   alpha=alpha)):
        row["holm"] = {k: got[k] for k in ("rank", "threshold", "adjusted_p",
                                           "reject")}
    for row in rows:
        changed = []
        if row["registered_excludes_zero"] and row["bonferroni_excludes_zero"] is False:
            changed.append("Bonferroni 동시 구간이 0을 포함한다")
        if row["registered_excludes_zero"] and (row["holm"] or {}).get("reject") is False:
            changed.append("Holm(부트스트랩 p)에서 기각되지 않는다")
        row["changed_by_correction"] = bool(changed)
        row["changed_how"] = changed or None
    return {"exploratory": True, "marking": "[탐색]", "alpha": alpha,
            "n_comparisons": m, "cluster": "환경", "pairs": rows,
            "changed": [{"a": r["a"], "b": r["b"], "how": r["changed_how"]}
                        for r in rows if r["changed_by_correction"]],
            "registered": ("D200의 등록 판정은 **보정 없는** 구간이고 그대로 남는다 "
                           "- 보정은 병기이고 `[탐색]`이다"),
            "method": "Bonferroni 동시 구간 + Holm (부트스트랩 양측 p)",
            "no_exact_test": ("군집 32개에서는 부호뒤집기 2³² 배정을 다 셀 수 없다 "
                              "- 정확 검정은 쓰지 않았다. 시드 5개 표의 최소 p "
                              "0.0625 한계(D198)는 이 표에 적용되지 않는다")}


def verdict(table: Sequence[Mapping[str, Any]]) -> dict:
    """D200이 **실행 전에 커밋한** 세 판정. 값이 없으면 판정하지 않는다."""
    from scripts.f3_select import overlaps

    gf = next((e for e in table if e.get("readout") == GF), None)
    others = [e for e in table
              if e.get("readout") != GF and not e.get("same_cells_as_gf")]
    q1 = [e for e in others if e.get("question") == "Q1"]
    q2 = [e for e in others if e.get("question") == "Q2"]
    q3 = [e for e in others if e.get("question") == "Q3"]

    def beaten(entry) -> bool | None:
        """⑥이 이 판독보다 **높다고 말할 수 있는가**.

        D202: 구간이 0을 비켜야 하고(등록) 차이가 **실행 간 퍼짐보다 커야** 한다
        - 같은 판독을 두 번 돌린 폭 안의 차이로는 순서를 주장하지 않는다.
        `separable`이 `None`이면(퍼짐을 모르면) 구간만 본다.
        """
        diff = entry.get("vs_gf")
        if not diff or diff.get("point") is None:
            return None
        if not (diff.get("excludes_zero") and float(diff["point"]) > 0.0):
            return False
        return False if diff.get("separable") is False else True

    if gf is None or gf.get("avoid_rate") is None:
        empty = {"holds": None, "reason": "⑥의 값이 없다 - 판정하지 않는다"}
        return {"registered": "D200 (실행 전 커밋)", "gf_specific": dict(empty),
                "narrow_readout": dict(empty), "wiring_makes_gf": dict(empty)}

    # (가) GF 특이
    not_beaten = [e["readout"] for e in q1 + q2 if beaten(e) is False]
    no_value = [e["readout"] for e in q1 + q2 if beaten(e) is None]
    # Q2는 **섞기 실현 여럿**이다 (D201): 전부보다 높아야 "⑥ > Q2"다
    q2_beaten = (all(beaten(e) for e in q2)
                 if q2 and all(beaten(e) is not None for e in q2) else None)
    if not q2:
        no_value.append("Q2 (실행이 없다)")
    holds_a: bool | None
    if no_value:
        holds_a = False if not_beaten else None
    else:
        holds_a = bool(not not_beaten and q2_beaten)
    gf_specific = {
        "criterion": ("⑥이 Q1의 다른 유형 전부보다 높고(짝 차이 구간 0 미포함) "
                      "Q2의 **섞기 실현 전부**보다도 높다 (D201)"),
        "n_q1_others": len(q1), "n_beaten": len([e for e in q1 if beaten(e)]),
        "not_beaten": not_beaten, "no_value": no_value,
        "q2_beaten": q2_beaten, "holds": holds_a}

    # (나) 좁은 판독 효과 — 좁은 판독 중 **과반**이 ⑥ 구간과 겹친다
    narrow = q1 + q3
    with_ci = [e for e in narrow if e.get("ci95")]
    overlapping = [e["readout"] for e in with_ci
                   if overlaps(e["ci95"], gf["ci95"])]
    n_missing = len(narrow) - len(with_ci)
    # 분모는 **유효한** 좁은 판독 수다 (D201): 적합할 수 없어 폐루프를 돌릴 수
    # 없는 판독은 "겹친다/안 겹친다"를 말할 수 없으므로 분모에서 뺀다. 적합은
    # 됐지만 경보율이 0에 가까운 판독(DNp71 등)은 **값이 있으므로 분모에 든다**
    # (규칙 5 - 회피율 그대로 판정에 들어간다).
    needed = len(with_ci) // 2 + 1 if with_ci else None
    holds_b = (None if not with_ci else bool(len(overlapping) >= needed))
    #: D200이 등록했던 기준(분모 14 · 과반 8)은 **[탐색]으로 병기**한다
    needed_d200 = len(narrow) // 2 + 1 if narrow else None
    exploratory_b = {
        "mark": "[탐색]",
        "criterion": "D200 등록 기준 - 분모 = 좁은 판독 전부",
        "n_narrow": len(narrow), "majority_needed": needed_d200,
        "n_overlapping": len(overlapping),
        "holds": (None if not narrow else
                  True if len(overlapping) >= needed_d200 else
                  False if len(overlapping) + n_missing < needed_d200 else None)}
    narrow_readout = {
        "criterion": ("좁은 판독(Q1의 다른 유형 + Q3) 중 **유효한 것의 과반**이 "
                      "⑥ 구간과 겹친다 (분모 = 값이 있는 판독, D201)"),
        "n_narrow_valid": len(with_ci), "majority_needed": needed,
        "n_narrow_all": len(narrow),
        "n_overlapping": len(overlapping), "overlapping": overlapping,
        "n_without_value": n_missing,
        "exploratory_d200": exploratory_b,
        "n_paired_includes_zero": len([e for e in narrow
                                       if (e.get("vs_gf") or {}).get(
                                           "excludes_zero") is False]),
        "holds": holds_b}

    single = next((e for e in q2 if e.get("readout") == SHUFFLED_GF_ONE), None)
    wiring = {
        "criterion": ("⑥이 Q2의 **섞기 실현 전부**보다 높다 (각 짝 차이 구간 "
                      "0 미포함) - 실현 목록은 등록된 섞기 시드다 (D201)"),
        "n_realisations": len(q2),
        "realisations": [{"readout": e["readout"],
                          "shuffle_seed": (e.get("shuffle_seed")),
                          "avoid_rate": e.get("avoid_rate"),
                          "vs_gf": e.get("vs_gf"), "beaten": beaten(e)}
                         for e in q2],
        "not_beaten": [e["readout"] for e in q2 if beaten(e) is False],
        "no_value": [e["readout"] for e in q2 if beaten(e) is None],
        "holds": q2_beaten,
        "exploratory_single": {
            "mark": "[탐색]",
            "criterion": f"실현 한 개({SHUFFLED_GF_ONE}, ③과 같은 섞기 실현)만 본다",
            "vs_gf": (single.get("vs_gf") if single else None),
            "holds": (beaten(single) if single else None)},
        "reason": (None if q2 else "Q2 실행이 없다 - 판정하지 않는다")}
    return {"registered": "D200 (실행 전 커밋) + D201 (결과 보기 전 수정)",
            "gf_specific": gf_specific,
            "narrow_readout": narrow_readout, "wiring_makes_gf": wiring,
            "note": ("세 판정은 서로 배타적이지 않다. 결과가 어느 쪽이든 그대로 "
                     "보고한다 (D200)")}


# ------------------------------------------------------------------ #
def axes(rows: Sequence[Mapping[str, Any]]) -> dict:
    """경보 시점·방향·헛경보를 **D199와 같은 자**로 잰다 (`f3_gap_cause.summarise`)."""
    from scripts.f3_gap_cause import summarise

    return summarise(list(rows))


def carry_unfittable_specs(fits: Mapping[str, Any], carry_from) -> dict:
    """적합 불가 판독의 **명세만** 옮겨온다 (D215 · 규칙 5·6).

    왜 필요한가 `[확실]`: 등록 보정 묶음은 적합 불가 3개(DNp09·DNp55·DNpe056)를
    **돌리지 않았다** - 두 보정 모두 특징이 상수여서 판독 자체가 불가다. 그 이름이
    적합 보고서에 없다고 표에서 빠지면 (나)의 분모가 **조용히 작아진다**. 그래서
    이름·질문·세포 유형만 옮겨오고 **숫자는 한 칸도 옮기지 않는다**: 캡처 임계값
    ·경보율·회피율은 모두 비운다(옮기면 재촬영 전 숫자가 등록 보정 표에 섞인다).
    """
    try:
        source = json.loads(Path(carry_from).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for name, fit in (source.get("readouts") or {}).items():
        if name in fits or fit.get("alarm") is not None:
            continue
        out[name] = {"spec": fit.get("spec") or {},
                     "alarm_status": fit.get("alarm_status"),
                     "direction_status": fit.get("direction_status"),
                     #: 숫자는 옮기지 않는다 - 빈 칸으로 둬야 `None`이 적힌다
                     "alarm": None, "capture": {}}
    return out


def build(*, spec_dir=SPEC_DIR, readout_report=READOUT_REPORT,
          iters: int = BOOTSTRAP_ITERS, seed: int = BOOTSTRAP_SEED,
          excluded: Sequence[str] = STAGE1_EXCLUDED,
          repeat_dir=REPEAT_DIR, carry_unfittable=None) -> dict:
    """1단계 표를 모은다. 실행이 없는 판독은 **0으로 메우지 않고** 적는다.

    `excluded`는 **나중에 등록된** 판독이다(기본값 `STAGE1_EXCLUDED`): 적합
    보고서에 이름이 더해져도 1단계의 분모는 **등록된 22개 그대로** 둔다.

    `repeat_dir`는 **같은 판독을 두 번 재어 놓은** 폴더다 - 보정을 바꿔 다시 돈
    묶음은 퍼짐도 그 묶음에서 재야 한다(D215). `carry_unfittable`은 적합 불가
    판독의 **명세만** 가져올 다른 적합 보고서다.
    """
    report = json.loads(Path(readout_report).read_text(encoding="utf-8"))
    fits = dict(report["readouts"])
    carried = (carry_unfittable_specs(fits, carry_unfittable)
               if carry_unfittable else {})
    fits.update(carried)
    skip = set(excluded or ())
    names = [GF] + [n for n in fits if n != GF and n not in skip]
    runs, records = {}, {}
    for name in names:
        path = Path(spec_dir) / f"f3_spec_{name}.json"
        rec = Path(spec_dir) / f"records_{name}.json"
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            runs[name] = next((r for r in payload["rows"]
                               if r.get("signal") == "폐루프 (실제 감지기)"), None)
        if rec.is_file():
            records[name] = json.loads(rec.read_text(encoding="utf-8"))["rows"]

    gf_rows = records.get(GF) or []
    spread = run_to_run_spread(spec_dir=spec_dir, repeat_dir=repeat_dir)
    gf_type = (fits.get(GF, {}).get("spec") or {}).get("cell_type")
    table, comparisons = [], []
    for name in names:
        fit = fits[name]
        spec = fit.get("spec") or {}
        row, rows = runs.get(name), records.get(name) or []
        entry: dict[str, Any] = {
            "readout": name, "question": spec.get("question"),
            "label": spec.get("label"), "cell_type": spec.get("cell_type"),
            "n_cells": spec.get("n_cells"), "n_features": spec.get("n_features"),
            "graph": spec.get("graph"),
            "shuffle_seed": spec.get("shuffle_seed"),
            "same_cells_as_gf": bool(name != GF
                                     and spec.get("cell_type") == gf_type
                                     and spec.get("graph") == "intact"),
            "fit": {"alarm_status": fit.get("alarm_status"),
                    "direction_status": fit.get("direction_status"),
                    "dev_cv_alarm": ((fit.get("alarm") or {}).get(
                        "cross_validation") or {}).get("accuracy"),
                    "dev_cv_direction": ((fit.get("direction") or {}).get(
                        "cross_validation") or {}).get("accuracy")},
            "capture": {k: (fit.get("capture") or {}).get(k)
                        for k in ("threshold", "alarm_rate", "false_alarm_rate")},
            "capture_lead_ge_needed": ((fit.get("capture") or {}).get("lead_s")
                                       or {}).get("fraction_ge_needed"),
            "capture_direction": ((fit.get("capture_direction") or {})
                                  .get("accuracy")),
        }
        if row is None:
            entry.update({"avoid_rate": None, "ci95": None, "vs_gf": None,
                          "status": ("폐루프 실행이 없다"
                                     if fit.get("alarm") is not None else
                                     f"적합 불가 - {fit.get('alarm_status')}")})
            table.append(entry)
            continue
        entry.update({
            "avoid_rate": row.get("avoid_rate"), "ci95": row.get("ci95"),
            "n_ball": row.get("n_ball"), "n_null": row.get("n_null"),
            "qualifies": row.get("qualifies"),
            "false_alarm_rate_per_episode": row.get("false_alarm_rate_per_episode"),
            "command_sum_mean": row.get("command_sum_mean"),
            "command_sum_mean_null": row.get("command_sum_mean_null"),
            "side_flips_mean": row.get("side_flips_mean"),
            "axes": (axes(rows) if rows else None),
            "status": "측정",
        })
        if name != GF and rows and gf_rows:
            # 등록된 에피소드 짝(D200)은 폐루프에서 **성립하지 않는다**(D202) -
            # 그래도 시도한 결과를 적는다: 왜 쓸 수 없는지가 그 수에 있다
            pairing = pair_episodes(gf_rows, rows)
            episode_paired = paired_diff_by_env(pairing["pairs"], iters=iters,
                                                seed=seed)
            diff = run_diff_by_env(gf_rows, rows, iters=iters, seed=seed,
                                   run_to_run=spread.get("spread_used"))
            entry["pairing"] = {k: v for k, v in pairing.items() if k != "pairs"}
            entry["episode_paired_failed"] = {
                "mark": "[탐색]",
                "why": ("감지기가 에피소드 길이를 바꾸므로 같은 칸에 다른 공이 "
                        "온다 - 등록된 짝 통계는 쓸 수 없다 (D202)"),
                "n_ball_pairs_kept": pairing.get("n_pairs"),
                "n_mismatched": pairing.get("n_mismatched"),
                "point": episode_paired.get("point"),
                "ci95": episode_paired.get("ci95")}
            entry["vs_gf"] = {k: v for k, v in diff.items() if k != "per_env"}
            if not entry["same_cells_as_gf"]:
                comparisons.append({"a": GF, "b": name,
                                    "question": spec.get("question"),
                                    "point": diff.get("point"),
                                    "ci95": diff.get("ci95"),
                                    "excludes_zero": diff.get("excludes_zero"),
                                    "diff_rows": diff.get("per_env")})
        table.append(entry)

    ranked = sorted([e for e in table if e.get("avoid_rate") is not None],
                    key=lambda e: -float(e["avoid_rate"]))
    return {
        "stage": "f3_spec_table", "registered": "D200 + D201 + D202",
        "excluded_later_readouts": {
            "names": sorted(n for n in skip if n in fits),
            "why": ("[확실] 나중에 등록된 판독(D204)은 1단계의 분모를 바꾸지 "
                    "못한다 - 판정은 `scripts/f3_q3_wiring.py`가 따로 낸다")},
        "run_to_run": spread,
        "carried_unfittable": {
            "names": sorted(carried),
            "source": (str(carry_unfittable) if carry_unfittable else None),
            "why": ("[확실] 적합 불가 판독은 **분모에 남긴다**(규칙 5) - 명세만 "
                    "옮겨오고 숫자는 한 칸도 옮기지 않는다 (D215)")},
        "n_readouts": len(table),
        "n_measured": len([e for e in table if e.get("status") == "측정"]),
        "n_missing": len([e for e in table if e.get("status") != "측정"]),
        "per_readout": table,
        "ranking": [{"rank": i + 1, "readout": e["readout"],
                     "question": e["question"], "avoid_rate": e["avoid_rate"],
                     "ci95": e["ci95"],
                     "vs_gf": (e.get("vs_gf") or {}).get("point")}
                    for i, e in enumerate(ranked)],
        "verdict": verdict(table),
        "multiplicity": correct_env(comparisons, iters=iters, seed=seed),
        "readout_report": str(readout_report), "spec_dir": str(spec_dir),
        "note": ("[확실] 학습 없음 - 사람 규칙을 판독마다 그대로 돌렸다. 짝은 "
                 "(환경 · 에피소드 번호)로 맞추고 같은 공인지 확인했다. 판독마다 "
                 "한 번 돌았으므로 구간에 실행 간 분산은 없다. test 분할은 열지 "
                 "않았다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="GF 특이성 1단계 표 (D200)")
    parser.add_argument("--spec-dir", dest="spec_dir", default=str(SPEC_DIR))
    parser.add_argument("--readout-report", dest="readout_report",
                        default=str(READOUT_REPORT))
    #: 보정을 바꿔 다시 돈 묶음은 **퍼짐도 그 묶음에서** 재야 한다 (D215)
    parser.add_argument("--repeat-dir", dest="repeat_dir", default=str(REPEAT_DIR))
    #: 적합 불가 판독의 명세를 가져올 다른 적합 보고서 (분모를 지킨다, 규칙 5)
    parser.add_argument("--carry-unfittable", dest="carry_unfittable",
                        default=None)
    parser.add_argument("--out",
                        default=str(PROJECT_ROOT / "reports" / "f3_spec_table.json"))
    args = parser.parse_args(argv)

    payload = build(spec_dir=Path(args.spec_dir),
                    readout_report=Path(args.readout_report),
                    repeat_dir=Path(args.repeat_dir),
                    carry_unfittable=(Path(args.carry_unfittable)
                                      if args.carry_unfittable else None))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"판독 {payload['n_readouts']}개 · 측정 {payload['n_measured']} · "
          f"없음 {payload['n_missing']}")
    for item in payload["ranking"]:
        entry = next(e for e in payload["per_readout"]
                     if e["readout"] == item["readout"])
        diff = entry.get("vs_gf") or {}
        print(f"  {item['rank']:>2d}. {item['readout']:<24s} "
              f"{item['question'] or '-':<3s} 회피 {item['avoid_rate']} "
              f"{item['ci95']} | ⑥−이것 "
              f"{diff.get('point')} {diff.get('ci95') or ''} "
              f"{diff.get('direction_phrase') or ''}")
    v = payload["verdict"]
    print(f"[판정] (가) GF 특이 {v['gf_specific']['holds']} · "
          f"(나) 좁은 판독 {v['narrow_readout']['holds']} "
          f"({v['narrow_readout']['n_overlapping']}/"
          f"{v['narrow_readout']['n_narrow_valid']} 겹침, 분모 "
          f"{v['narrow_readout']['n_narrow_valid']}/"
          f"{v['narrow_readout']['n_narrow_all']}) · "
          f"(다) 배선 {v['wiring_makes_gf']['holds']}")
    print(f"[spec-table] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
