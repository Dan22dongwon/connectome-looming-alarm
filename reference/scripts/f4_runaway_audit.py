"""정지 폭주 환경의 사후 감사 (D414 §3). **분석 전용 · 새 측정 없다.**

무엇을 묻는가 `[확실]`: P1~P5에서 30 s 정지 창의 발 이동이 0.1 m를 넘은 환경
8~24개의 **공통된 성질**이 무엇이고, 그렇게 적은 환경이 왜 평균을 수십 배로
밀어 올리는가 (지시서 §3).

쓸 수 있는 자료 `[확실]`: `reports/f4_stand_dodge_*_val20261119.json`의
`rows.stand30`에는 환경 256개가 **낱개로** 남아 있다 - 발 이동, 머리 요동,
몸 속도, 양발 접촉 비율, 동시 공중 최장, 넘어짐, 끝 변위, 2 cm·22 cm·37 cm를
넘은 **시각**, 그리고 `safety`의 토크·무릎·발목·최저 높이·기울기. 여섯 조건이
**같은 평가 시드**를 썼으므로 색인 `i`는 조건 사이에서 같은 초기 상태를 뜻한다.

쓸 수 없는 자료 `[모름]`: 걸음마다의 시계열은 계기가 스칼라로 줄여 버렸다.
그래서 **폭주가 시작된 시각**은 "3 s 안정 창에서는 아직 아니었다"와 "순 변위는
끝까지 2 cm를 넘지 않았다"까지만 말할 수 있고, 정확한 시각은 남지 않았다.

읽은 것 `[확실]`:

- 폭주는 **넘어짐이 아니다**. 넘어진 환경은 86건 가운데 1건뿐이고, 순 변위는
  끝까지 2 cm를 넘지 않는다. 발 경로만 0.7~4.7 m 쌓인다 - **제자리 행진**이다.
- 조건 사이 겹침이 우연보다 훨씬 크다 (`overlap_vs_chance`). 즉 폭주는
  무작위가 아니라 **환경의 성질**이다.
- 그 성질은 P0에서도 이미 보인다: 폭주 소질 환경은 P0에서 **머리 요동이 2배**,
  **발목·무릎 최대각이 크고**, **서 있는 높이가 1.5 mm 낮다**. 세 지표가 모두
  무게가 더 실린 쪽을 가리킨다 (`add_base_mass`는 몸통 질량을 ×0.8~1.25로
  **실행 시작에 한 번** 뽑으므로 환경마다 고정이다).

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_runaway_audit.py --write
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics as st
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f4" / "f4_runaway_audit.json"
EVAL = "reports/f4_stand_dodge_{label}_val20261119.json"

#: `[확실]` 폭주의 뜻. D412 등록의 `RUNAWAY_FOOT_TRAVEL_M`과 같은 값이다 -
#: 등록된 정지 기준(발 이동 ≤ 0.05 m)의 두 배다.
RUNAWAY_FOOT_TRAVEL_M = 0.1
#: `[확실]` 환경별로 남아 있는 칸들. `safety` 아래의 것은 따로 적는다.
ENV_FIELDS = ("foot_travel_m", "head_rate_rms", "base_speed_mean",
              "both_contact_share", "airborne_longest_ms", "last_lateral_m")
SAFETY_FIELDS = ("torque_abs_max_nm", "torque_abs_mean_nm", "knee_abs_max_rad",
                 "ankle_abs_max_rad", "root_z_min_m", "tilt_max_deg",
                 "soft_limit_violation_share")


def runaway_indices(foot_travel: Sequence[float],
                    threshold: float = RUNAWAY_FOOT_TRAVEL_M) -> list[int]:
    """발 이동이 문턱을 넘은 환경 색인. `None`은 **폭주로 세지 않고 남긴다**."""
    return [i for i, v in enumerate(foot_travel)
            if v is not None and float(v) > threshold]


def rank_sum_z(values: Sequence[float], subset: Sequence[int]) -> float | None:
    """부분집합이 나머지보다 큰 쪽에 몰렸는지 (만-휘트니 U의 정규 근사).

    값에 `None`이 있으면 `None`을 돌려준다 - 0으로 바꾸지 않는다 (규칙 5).
    """
    if any(v is None for v in values):
        return None
    n = len(values)
    n1 = len(set(subset))
    if n1 == 0 or n1 == n:
        return None
    order = sorted(range(n), key=lambda i: values[i])
    rank = {i: r + 1 for r, i in enumerate(order)}
    n2 = n - n1
    R = sum(rank[i] for i in set(subset))
    U = R - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    return (U - mu) / sd


def overlap_vs_chance(a: Sequence[int], b: Sequence[int], n: int) -> dict:
    """두 조건의 폭주 집합이 겹치는 정도와, 서로 무관할 때의 기대 겹침."""
    sa, sb = set(a), set(b)
    expected = len(sa) * len(sb) / n if n else None
    return {"observed": len(sa & sb), "expected_if_independent": round(expected, 3)
            if expected is not None else None,
            "size_a": len(sa), "size_b": len(sb)}


def mean_decomposition(values: Sequence[float], subset: Sequence[int]) -> dict:
    """평균을 '꼬리 몫 + 몸통 몫'으로 쪼갠다.

    왜 `[확실]`: 발 이동은 30 s 창의 **누적 경로 길이**라 천장이 없다. 행진하는
    환경 하나가 4 m를 쌓고 가만히 선 환경은 0.03 m를 쌓으므로, 8 %만 행진해도
    평균은 10배가 된다. 중앙값은 거의 안 움직인다 - 그래서 평균을 판정에 쓰면
    안 된다 (D414 §4).
    """
    if any(v is None for v in values):
        return {"mean": None, "note": "값에 None이 있어 평균을 내지 않는다 (규칙 5)"}
    sub = set(subset)
    tail = [float(values[i]) for i in sorted(sub)]
    body = [float(values[i]) for i in range(len(values)) if i not in sub]
    n = len(values)
    share = len(tail) / n
    return {
        "n": n,
        "runaway_share": round(share, 6),
        "mean": round(st.mean(float(v) for v in values), 6),
        "median": round(st.median(float(v) for v in values), 6),
        "tail_median": round(st.median(tail), 6) if tail else None,
        "body_median": round(st.median(body), 6) if body else None,
        "tail_contribution_to_mean": round(
            sum(tail) / n, 6) if tail else 0.0,
        "body_contribution_to_mean": round(sum(body) / n, 6) if body else 0.0,
    }


def load(label: str) -> dict:
    path = PROJECT_ROOT / EVAL.format(label=label)
    return json.loads(path.read_text(encoding="utf-8"))


def build(arms: Sequence[str] = ("P0", "P1", "P2", "P3", "P4", "P5"),
          baseline: str = "P0") -> dict:
    rows = {a: load(a) for a in arms}
    stand = {a: rows[a]["rows"]["stand30"] for a in arms}
    settle = {a: rows[a]["rows"]["settle"] for a in arms}
    n_envs = stand[baseline]["n_envs"]
    sets = {a: runaway_indices(stand[a]["foot_travel_m"]) for a in arms}
    union = sorted(set().union(*[set(sets[a]) for a in arms if a != baseline]))

    multiplicity: dict[int, int] = {}
    for env in union:
        count = sum(1 for a in arms if a != baseline and env in set(sets[a]))
        multiplicity[count] = multiplicity.get(count, 0) + 1

    overlaps = {}
    for a, b in itertools.combinations([a for a in arms if sets[a]], 2):
        overlaps[f"{a}&{b}"] = overlap_vs_chance(sets[a], sets[b], n_envs)

    # 기준선에서 이미 갈라지는가
    predisposition = []
    for field in ENV_FIELDS:
        values = stand[baseline][field]
        z = rank_sum_z(values, union)
        if z is None:
            predisposition.append({"field": field, "rank_sum_z": None,
                                   "note": "값에 None이 있다"})
            continue
        predisposition.append({
            "field": field, "rank_sum_z": round(z, 3),
            "runaway_prone_median": round(st.median(
                [values[i] for i in union]), 6),
            "other_median": round(st.median(
                [values[i] for i in range(n_envs) if i not in set(union)]), 6),
        })
    for field in SAFETY_FIELDS:
        values = stand[baseline]["safety"][field]
        z = rank_sum_z(values, union)
        predisposition.append({
            "field": f"safety.{field}",
            "rank_sum_z": None if z is None else round(z, 3),
            "runaway_prone_median": round(st.median(
                [values[i] for i in union]), 6),
            "other_median": round(st.median(
                [values[i] for i in range(n_envs) if i not in set(union)]), 6),
        })

    per_arm = {}
    for arm in arms:
        idx = sets[arm]
        other = [i for i in range(n_envs) if i not in set(idx)]
        crossings = stand[arm]["crossings"]
        profile = {}
        for field in ENV_FIELDS:
            values = stand[arm][field]
            profile[field] = {
                "runaway_median": round(st.median([values[i] for i in idx]), 6)
                if idx else None,
                "other_median": round(st.median([values[i] for i in other]), 6),
            }
        for field in SAFETY_FIELDS:
            values = stand[arm]["safety"][field]
            profile[f"safety.{field}"] = {
                "runaway_median": round(st.median([values[i] for i in idx]), 6)
                if idx else None,
                "other_median": round(st.median([values[i] for i in other]), 6),
            }
        per_arm[arm] = {
            "runaway_envs": idx,
            "n_runaway": len(idx),
            "n_envs": n_envs,
            "fell_among_runaway": sum(1 for i in idx if stand[arm]["fell"][i]),
            "fell_among_other": sum(1 for i in other if stand[arm]["fell"][i]),
            "crossed_2cm_among_runaway": sum(
                1 for i in idx if crossings["0.02"][i] is not None),
            "crossed_22cm_among_runaway": sum(
                1 for i in idx if crossings["0.22"][i] is not None),
            "settle_foot_travel_median_runaway": round(st.median(
                [settle[arm]["foot_travel_m"][i] for i in idx]), 6) if idx else None,
            "settle_foot_travel_median_other": round(st.median(
                [settle[arm]["foot_travel_m"][i] for i in other]), 6),
            "standstill_fail_rate": rows[arm]["metrics"]["정지"][
                "standstill_reached_s"]["fail_rate"],
            "standstill_n_fail": rows[arm]["metrics"]["정지"][
                "standstill_reached_s"]["n_fail"],
            "mean_decomposition": mean_decomposition(
                stand[arm]["foot_travel_m"], idx),
            "profile": profile,
        }

    return {
        "stage": "f4_runaway_audit",
        "registered": "D414 (파일럿 2차 사후 감사 - 분석 전용, 학습 없다)",
        "seed": rows[baseline]["setup"]["seed"],
        "threshold_m": RUNAWAY_FOOT_TRAVEL_M,
        "baseline": baseline,
        "n_envs": n_envs,
        "union_runaway_envs": union,
        "n_union": len(union),
        "multiplicity": {str(k): v for k, v in sorted(multiplicity.items())},
        "always_runaway": [e for e in union
                           if all(e in set(sets[a]) for a in arms if a != baseline)],
        "overlaps": overlaps,
        "predisposition_in_baseline": predisposition,
        "per_arm": per_arm,
        "onset": {
            "settle_window_s": 3.0,
            "verdict": ("3 s 안정 창의 스칼라로는 폭주 환경과 정상 환경이 **갈리지 "
                        "않는다** - 발 이동 중앙값과 양발 접촉 비율이 겹친다. 다만 "
                        "정지 도달 실패 수(2·10·11·11·5)가 폭주 수의 절반쯤이므로, "
                        "**절반은 정지에 한 번 이른 뒤 잃고 절반은 끝까지 이르지 "
                        "못한다**. 뒤쪽은 안정 창 안에서 시작했을 수 있는데 3 s 창의 "
                        "스칼라가 초기 정착 이동(모두 ~0.06 m)에 묻혀 가리지 못한다"),
            "exact_time": "[모름] 계기가 환경별 시계열을 스칼라로 줄여 저장하지 않는다",
            "net_displacement": ("폭주 86건(8+20+23+24+11) 가운데 **하나도** 순 변위 2 cm를 "
                                 "넘지 않았다 - 제자리 행진이고 어디로 가는 것이 아니다"),
        },
        "randomisation": {
            "add_base_mass": ("몸통 질량 ×[0.8, 1.25] 로그균일, mode='startup' - "
                              "환경마다 **실행 내내 고정**이고 시드가 같으면 조건 사이에 같다"),
            "base_com": "G1 설정에서 None (껐다)",
            "reset_base": "위치 x·y ±0.5 m · yaw ±π · 속도 x·y·z ±0.5 m/s · 각속도 ±0.5 rad/s",
            "reset_robot_joints": "G1은 position_range (1.0, 1.0) - 관절 초기각은 **무작위가 아니다**",
            "recorded": False,
            "note": ("[모름] 환경별 질량·초기 속도 값은 어느 보고에도 남지 않았다. "
                     "그래서 '무게가 더 실린 환경'은 세 대리 지표(낮은 높이·큰 발목각·"
                     "큰 머리 요동)가 한 방향을 가리킨다는 `[추정]`이다"),
        },
        "note": ("[확실] 같은 평가 시드 · 같은 환경 수이므로 색인은 조건 사이에서 "
                 "같은 초기 상태를 뜻한다. 통계는 1시드 안의 환경 간 비교이고 "
                 "시드 간 일반화를 뜻하지 않는다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()

    print(f"폭주 문턱 {payload['threshold_m']} m · 환경 {payload['n_envs']}개 · "
          f"시드 {payload['seed']}")
    for arm, block in payload["per_arm"].items():
        print(f"  {arm}: 폭주 {block['n_runaway']:2d} · 넘어짐 "
              f"{block['fell_among_runaway']}/{block['n_runaway']} · "
              f"순변위 2 cm 넘김 {block['crossed_2cm_among_runaway']}/{block['n_runaway']} · "
              f"정지 도달 실패 {block['standstill_n_fail']}")
    print(f"\n적어도 한 조건에서 폭주한 환경 {payload['n_union']}개 · "
          f"조건 수별 분포 {payload['multiplicity']} · "
          f"다섯 조건 전부 {payload['always_runaway']}")
    print("겹침 (관측 대 무관할 때의 기대):")
    for key, block in payload["overlaps"].items():
        print(f"  {key:8} {block['observed']:3d} 대 "
              f"{block['expected_if_independent']:6.2f}")
    print("\n기준선 P0에서 폭주 소질 환경이 이미 다른가 (순위합 z)")
    for row in payload["predisposition_in_baseline"]:
        if row["rank_sum_z"] is None:
            continue
        print(f"  {row['field']:30} z={row['rank_sum_z']:+6.2f}  "
              f"소질 {row['runaway_prone_median']:.5f} / 나머지 {row['other_median']:.5f}")
    print("\n평균이 왜 무너지는가 (발 이동)")
    for arm, block in payload["per_arm"].items():
        md = block["mean_decomposition"]
        print(f"  {arm}: 평균 {md['mean']:.4f} = 꼬리 {md['tail_contribution_to_mean']:.4f} "
              f"+ 몸통 {md['body_contribution_to_mean']:.4f} · 중앙값 {md['median']:.4f} · "
              f"꼬리 비율 {md['runaway_share']:.4f}")
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
