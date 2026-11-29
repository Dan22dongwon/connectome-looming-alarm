"""D221 — Q1 판독을 **입력 유형**으로 묶어 비교 `[탐색]` (GPU 0 · 새 실행 없음).

**분류의 유일한 출처는 그래프 v0.3.0 추출값이다** `[확실]`(규칙 2):
`data/derived/v0.3.0/edges.parquet`에서 `pre_type ∈ {LC4, LPLC2}`인 간선의
`synapse_count`를 `post_type`별로 더한다(등록된 1차 임계 5시냅스).

**주 규칙** (D221): 소수 입력 비율 = min(LC4, LPLC2)/(LC4+LPLC2) >= **0.20**이면
**혼합**, 아니면 많은 쪽의 **전용**. **부 규칙**: 소수 입력 > **0**이면 혼합.
둘 다 적는다 - 경계를 바꾸면 어떤 유형이 옮겨 가는지가 결론의 일부다.

**치우침을 미리 적었다** `[확실]`: **DNp01은 ⑥ GF와 같은 세포다**. 혼합 묶음에
GF가 들어가므로 "혼합이 가장 잘 피한다"는 "GF가 잘 피한다"와 부분적으로 같은
말이 된다 - 혼합 묶음을 **DNp01 포함·제외 두 가지로** 적는다.

**구간을 주장하지 않는다** `[확실]`: 묶음의 표본은 **판독 3·3·5개**이고 판독마다
한 번 돌았다. 묶음 평균에 구간을 붙이지 않고, 판독별 값과 최소·중앙·최대, 그리고
묶음 안 모든 공을 합친 비율을 적는다. 점 11개의 상관도 **구간 없이** 값만 적는다.

    python scripts/f3_input_groups.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_cause_cells as cc                    # noqa: E402

#: D221이 등록한 주 규칙의 경계 (측정된 11유형의 소수비가 0.0645 아래와 0.3692
#: 이상으로 갈라지므로 0.07~0.36 어느 값을 써도 같은 묶음이 된다)
MINORITY_SHARE = 0.20
SEED_TYPES = ("LC4", "LPLC2")
GRAPH_DIR = PROJECT_ROOT / "data" / "derived" / "v0.3.0"
DN_PREFIX = "circuit_dn_"
#: ⑥ GF와 **같은 세포**인 Q1 판독 (혼합 묶음의 치우침, D221)
GF_CELL_READOUT = "circuit_dn_DNp01"
OUT = PROJECT_ROOT / "reports" / "f3_input_groups.json"
GROUPS = ("혼합", "LC4 전용", "LPLC2 전용")
#: 지표는 D199와 **같은 자**로 잰다 (`f3_gap_cause.summarise`)
METRICS = (("avoid_rate", "폐루프 회피율"),
           ("lead_share_at_or_above", "이른 경보 비율 (>= 0.43 s, 분모 = 경보한 공)"),
           ("direction_correct_share", "방향 정답률 (분모 = 경보한 공)"),
           ("false_alarm_rate_per_episode", "에피소드당 헛경보 (분모 = 공 없는 회)"))


def classify(edges, *, minority_share: float = MINORITY_SHARE) -> dict:
    """`post_type`마다 LC4·LPLC2 입력 시냅스 합과 묶음. v0.3.0 간선만 읽는다."""
    kept = edges[edges["pre_type"].isin(SEED_TYPES)]
    out: dict[str, dict] = {}
    for post, part in kept.groupby("post_type"):
        lc4 = int(part.loc[part["pre_type"] == "LC4", "synapse_count"].sum())
        lplc2 = int(part.loc[part["pre_type"] == "LPLC2", "synapse_count"].sum())
        total = lc4 + lplc2
        if total <= 0:
            continue
        minority = min(lc4, lplc2) / total
        bigger = "LC4" if lc4 >= lplc2 else "LPLC2"
        out[str(post)] = {
            "syn_lc4": lc4, "syn_lplc2": lplc2, "total": total,
            "lc4_share": round(lc4 / total, 4),
            "minority_share": round(minority, 4),
            #: 주 규칙 (D221)
            "group": ("혼합" if minority >= float(minority_share)
                      else f"{bigger} 전용"),
            #: 부 규칙 - 소수 입력이 **하나라도** 있으면 혼합
            "group_any": ("혼합" if min(lc4, lplc2) > 0 else f"{bigger} 전용"),
            "rule": (f"소수비 >= {minority_share} → 혼합 (주) · "
                     "소수 입력 > 0 → 혼합 (부)")}
    return out


def _median(values: Sequence[float]) -> float | None:
    """가운데 값. 짝수 개면 가운데 둘의 평균이다."""
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    mid = len(xs) // 2
    return round(xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2.0, 4)


def group_summary(rows: Sequence[Mapping[str, Any]], *,
                  key: str = "avoid_rate") -> dict:
    """묶음의 값들. **구간을 붙이지 않는다** (표본 = 판독 몇 개, D221)."""
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    n_ball = sum(int(r.get("n_ball") or 0) for r in rows)
    n_avoided = sum(int(r.get("n_avoided") or 0) for r in rows)
    values_sorted = sorted(values)
    return {
        "n_readouts": len(rows), "n_with_value": len(values),
        "readouts": [r.get("readout") for r in rows],
        "values": values,
        "min": (values_sorted[0] if values_sorted else None),
        "max": (values_sorted[-1] if values_sorted else None),
        #: 짝수 개면 **가운데 둘의 평균**이다 - DNp01을 뺀 혼합 묶음이 2개가
        #: 되므로 위쪽 값을 택하면 묶음이 작아질 때 값이 뛴다
        "median": (_median(values_sorted) if values_sorted else None),
        "mean": (round(sum(values) / len(values), 4) if values else None),
        "pooled": (round(n_avoided / n_ball, 4) if n_ball else None),
        "n_ball": n_ball,
        "no_interval": ("묶음 표본은 판독 몇 개이고 판독마다 한 번 돌았다 - "
                        "묶음 값에 **구간을 붙이지 않는다** (D221 · 규칙 6)"),
    }


def mixed_group_both_ways(rows: Mapping[str, Mapping[str, Any]],
                          names: Sequence[str], *,
                          gf_cell_readout: str = GF_CELL_READOUT) -> dict:
    """혼합 묶음을 **DNp01 포함·제외** 두 가지로 적는다 (D221의 치우침)."""
    def pack(picked):
        return group_summary([{"readout": n, **dict(rows[n])} for n in picked
                              if n in rows])

    kept = [n for n in names if n != gf_cell_readout]
    return {"with_gf_cells": pack(names), "without_gf_cells": pack(kept),
            "excluded": [n for n in names if n == gf_cell_readout],
            "why": ("DNp01은 ⑥ GF와 **같은 세포**다 - 혼합 묶음에 넣으면 "
                    "\"혼합이 잘 피한다\"가 \"GF가 잘 피한다\"와 부분적으로 "
                    "같은 말이 된다 (D221, 결과 보기 전 적었다)")}


#: 점 11개에서 보는 짝 (D221: 입력 시냅스 수·비율 대 회피율)
RELATION_PAIRS = (("syn_lc4", "avoid_rate"), ("syn_lplc2", "avoid_rate"),
                  ("total", "avoid_rate"), ("minority_share", "avoid_rate"))


def relation(points: Sequence[Mapping[str, Any]]) -> dict:
    """입력 시냅스 수와 회피율의 관계 `[탐색]`. **구간 없이** 값만 (D221)."""
    pairs = []
    for a, b in RELATION_PAIRS:
        usable = [(float(p[a]), float(p[b])) for p in points
                  if p.get(a) is not None and p.get(b) is not None]
        xs = [x for x, _ in usable]
        ys = [y for _, y in usable]
        pairs.append({"x": a, "y": b, "n_usable": len(usable),
                      "pearson": cc._pearson(xs, ys),
                      "spearman": cc._spearman(xs, ys)})
    return {"mark": "[탐색]", "n_points": len(points), "points": list(points),
            "pairs": pairs,
            "no_interval": ("점 11개에 상관계수의 구간을 붙이지 않는다 - 값과 "
                            "순서만 적고 판정에는 쓰지 않는다 (D221 · 규칙 6)")}


def _axes(spec_dir: Path, name: str) -> dict | None:
    from scripts.f3_gap_cause import summarise

    rows = cc._records(Path(spec_dir) / f"records_{name}.json")
    return summarise(rows) if rows else None


def build(*, graph_dir=GRAPH_DIR, spec_dirs=None,
          minority_share: float = MINORITY_SHARE) -> dict:
    """등록 보정과 재촬영 전을 나란히. 기록이 없는 판독은 **적어 둔다**(규칙 5)."""
    import pandas as pd

    dirs = dict(spec_dirs or {"등록 보정": cc.SPEC_DIR,
                              "재촬영 전": cc.PRE_SPEC_DIR})
    edges = pd.read_parquet(Path(graph_dir) / "edges.parquet")
    table = classify(edges, minority_share=minority_share)

    per_calibration = {}
    for tag, spec_dir in dirs.items():
        per_type, missing = {}, []
        for cell_type, info in table.items():
            name = DN_PREFIX + cell_type
            axes = _axes(Path(spec_dir), name)
            if axes is None:
                missing.append(cell_type)
                continue
            per_type[cell_type] = {
                "readout": name, **{k: info[k] for k in
                                    ("syn_lc4", "syn_lplc2", "total",
                                     "lc4_share", "minority_share", "group",
                                     "group_any")},
                "n_ball": axes.get("n_ball"),
                "n_avoided": round((axes.get("avoid_rate") or 0.0)
                                   * (axes.get("n_ball") or 0)),
                **{k: axes.get(k) for k, _ in METRICS}}

        groups = {}
        for rule_key, rule_name in (("group", "주 규칙 (소수비 0.20)"),
                                    ("group_any", "부 규칙 (소수 입력 > 0)")):
            per_group = {}
            for group in GROUPS:
                picked = [dict(v, readout=v["readout"])
                          for v in per_type.values() if v[rule_key] == group]
                per_group[group] = {
                    metric: group_summary(picked, key=metric)
                    for metric, _ in METRICS}
                per_group[group]["types"] = sorted(
                    k for k, v in per_type.items() if v[rule_key] == group)
            mixed_names = [v["readout"] for v in per_type.values()
                           if v[rule_key] == "혼합"]
            per_group["혼합"]["gf_cell_bias"] = mixed_group_both_ways(
                {v["readout"]: v for v in per_type.values()}, mixed_names)
            groups[rule_key] = {"rule": rule_name, "per_group": per_group}

        points = [{"readout": v["readout"], "cell_type": k,
                   "syn_lc4": v["syn_lc4"], "syn_lplc2": v["syn_lplc2"],
                   "total": v["total"], "minority_share": v["minority_share"],
                   "group": v["group"], "avoid_rate": v["avoid_rate"]}
                  for k, v in sorted(per_type.items())]
        per_calibration[tag] = {
            "spec_dir": str(spec_dir), "n_types": len(per_type),
            "per_type": per_type,
            "types_without_records": sorted(missing),
            "why_missing": ("폐루프 기록이 없다 - 적합 불가이거나 아직 안 돌았다. "
                            "0으로 메우지 않는다 (규칙 5)"),
            "groups": groups, "relation": relation(points)}

    return {
        "stage": "f3_input_groups", "registered": "D221 (문안을 결과 보기 전 커밋)",
        "mark": "[탐색]", "no_gpu": True,
        "classification": {
            "source": str(Path(graph_dir) / "edges.parquet"),
            "graph_version": "v0.3.0",
            "seed_cell_types": list(SEED_TYPES),
            "minority_share_threshold": float(minority_share),
            "per_type": table,
            "why_this_threshold": ("측정된 유형의 소수비가 0.0645 아래와 0.3692 "
                                   "이상으로 갈라진다 - 0.07~0.36 어느 값을 써도 "
                                   "같은 묶음이고 D61이 적어 둔 묶음과 일치한다"),
            "rule": "규칙 2 - 분류와 시냅스 수는 v0.3.0 추출값만 쓴다"},
        "hypothesis": {
            "mark": "[추정]",
            "text": ("두 입력(LC4 + LPLC2)을 함께 받는 DN이 가장 잘 피한다 - "
                     "GF의 각속도 + 크기 합산 설명(D60·D61)과 맞물린다"),
            "prediction": "혼합 묶음의 회피율 중앙이 두 전용 묶음보다 높다",
            "committed_before": ("묶음 규칙·가설 문안·통계 한계를 묶음 비교를 "
                                 "계산하기 전에 고정했다. 판독별 회피율은 D220에서 "
                                 "이미 봤으므로 **가린 사전 등록이 아니다**")},
        "per_calibration": per_calibration,
        "note": ("[확실] 학습 없음 · 새 실행 없음 · GPU 0. 묶음 값에 구간을 붙이지 "
                 "않았다(표본 = 판독 3·3·5개). test 분할은 열지 않았다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D221 입력 유형 묶음 [탐색]")
    parser.add_argument("--graph-dir", dest="graph_dir", default=str(GRAPH_DIR))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(graph_dir=Path(args.graph_dir))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    for tag, got in payload["per_calibration"].items():
        print(f"\n=== {tag} (유형 {got['n_types']}개"
              + (f", 기록 없음 {got['types_without_records']}"
                 if got["types_without_records"] else "") + ") ===")
        for rule_key, block in got["groups"].items():
            print(f"  [{block['rule']}]")
            for group in GROUPS:
                g = block["per_group"][group]
                avoid = g["avoid_rate"]
                print(f"    {group:<11} 판독 {avoid['n_readouts']} "
                      f"{','.join(block['per_group'][group]['types']):<34} "
                      f"회피 중앙 {avoid['median']} (최소 {avoid['min']} · "
                      f"최대 {avoid['max']} · 합산 {avoid['pooled']})")
            bias = block["per_group"]["혼합"]["gf_cell_bias"]
            print(f"      혼합에서 DNp01 빼면: 판독 "
                  f"{bias['without_gf_cells']['n_readouts']} 회피 중앙 "
                  f"{bias['without_gf_cells']['median']}")
        rel = got["relation"]
        print(f"  [관계] {rel['mark']} 점 {rel['n_points']}개")
        for pair in rel["pairs"]:
            print(f"    {pair['x']:<15} 대 {pair['y']}: Pearson "
                  f"{pair['pearson']} · Spearman {pair['spearman']}")
    print(f"\n[input-groups] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
