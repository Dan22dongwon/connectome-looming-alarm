"""(c)1 원인 분해 — **4칸**과 섞기 실현의 동측 비율 (D216, 학습 없음 · GPU 0).

이미 돈 폐루프 기록만 읽는다. 새 실행은 없다.

**칸 정의는 D216이 등록한 글자 그대로** `[확실]`:

- **이른** = `remaining_s >= 0.43` (`f3_alarm_timing.NEEDED_S`, 등록된 반응 여유)
- **늦은** = `remaining_s < 0.43` **또는 경보 없음**
- **맞음/틀림** = `direction_correct`
- **회피** = `has_ball and not hit`

분모는 **공 있는 에피소드 전부**다. 경보가 없거나 `remaining_s`가 없는
에피소드는 '늦은'에 넣되 **따로 센다**(규칙 5) - 버리지도, 0으로 메우지도 않는다.

**한계** `[확실]`: 칸은 **결과를 갈라 본 것**이고 개입이 아니다. "이른 경보가
회피를 만든다"고 말할 수 없다 - 같은 에피소드에서 경보 시점·방향·회피가 함께
정해진다. 인과를 보려면 신호를 바꿔치기해야 하고 그것이 (c)2다 (D216).

    python scripts/f3_cause_cells.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_alarm_timing as at                   # noqa: E402
from scripts import f3_readouts as ro                       # noqa: E402

#: ⑥ 판독 이름 (출처: `f3_readouts.READOUTS`의 열쇠)
GF = "circuit_gf"

#: 이른/늦은의 경계 - **등록된 반응 여유**를 그대로 가져온다 (출처를 둘로 두지 않는다)
EARLY_S = at.NEEDED_S
SPEC_DIR = PROJECT_ROOT / "reports" / "f3_spec_coincide"
PRE_SPEC_DIR = PROJECT_ROOT / "reports" / "f3_spec"
GRAPH_DIR = PROJECT_ROOT / "data" / "derived" / "v0.3.0"
OUT = PROJECT_ROOT / "reports" / "f3_cause_cells.json"
CELLS = ("이른·맞음", "이른·틀림", "늦은·맞음", "늦은·틀림")


def _share(num: int, den: int) -> float | None:
    """비율. 분모가 0이면 **`None`**이다 - 0으로 메우지 않는다 (규칙 5)."""
    return None if den <= 0 else round(num / den, 4)


def four_cells(rows: Sequence[Mapping[str, Any]], *,
               early_s: float = EARLY_S) -> dict:
    """공 있는 에피소드를 **4칸**으로 나눠 비율과 회피율을 적는다 (D216)."""
    ball = [r for r in rows if r.get("has_ball")]
    null = [r for r in rows if not r.get("has_ball")]
    buckets: dict[str, list] = {name: [] for name in CELLS}
    n_no_alarm = n_no_remaining = 0
    for row in ball:
        remaining = row.get("remaining_s")
        if not row.get("alarmed"):
            n_no_alarm += 1
        if remaining is None:
            n_no_remaining += 1
        early = remaining is not None and float(remaining) >= float(early_s)
        right = bool(row.get("direction_correct"))
        name = f"{'이른' if early else '늦은'}·{'맞음' if right else '틀림'}"
        buckets[name].append(row)

    cells = {}
    for name in CELLS:
        got = buckets[name]
        cells[name] = {
            "n": len(got), "share": _share(len(got), len(ball)),
            "n_avoided": sum(1 for r in got if not r.get("hit")),
            "avoid_rate": _share(sum(1 for r in got if not r.get("hit")),
                                 len(got))}
    return {
        "n_episodes": len(rows), "n_ball": len(ball), "n_null": len(null),
        "early_threshold_s": float(early_s),
        "cells": cells,
        "n_no_alarm": n_no_alarm, "n_no_remaining": n_no_remaining,
        "where_no_alarm_went": ("'늦은'에 들어간다 - 따로 센다 (D216 · 규칙 5)"),
        "avoid_rate_all": _share(sum(1 for r in ball if not r.get("hit")),
                                 len(ball)),
        "limit": ("칸은 결과를 갈라 본 것이고 **개입이 아니다** - 인과는 (c)2의 "
                  "신호 바꿔치기가 본다"),
    }


def reported_side_share(rows: Sequence[Mapping[str, Any]]) -> dict:
    """D216이 적은 **동측 비율**: `reported_side`가 참 방위와 같은 비율.

    분모는 공 있는 에피소드 **전부**다 - 경보가 없어 쪽이 0인 에피소드도
    '같지 않다'로 세고 그 수를 따로 적는다(규칙 5).
    """
    ball = [r for r in rows if r.get("has_ball")]
    same = n_no_side = 0
    for row in ball:
        side = float(row.get("reported_side") or 0.0)
        bearing = float(row.get("bearing_deg") or 0.0)
        if side == 0.0:
            n_no_side += 1
            continue
        if (side > 0) == (bearing > 0):
            same += 1
    return {"n_ball": len(ball), "n_same_side": same, "n_no_side": n_no_side,
            "share": _share(same, len(ball)),
            "rule": ("`reported_side`의 부호가 `bearing_deg`의 부호와 같은 "
                     "비율 · 분모 = 공 있는 에피소드 전부 (D216)")}


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0.0 or sy == 0.0:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy), 4)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = mean_rank
        i = j + 1
    return out


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


#: 점이 적은 산점에서 **보는 짝** (D216: 동측 비율 대 방향 정답률·회피율)
RELATION_PAIRS = (("ipsilateral_fraction", "direction_correct_share"),
                  ("ipsilateral_fraction", "avoid_rate"),
                  ("direction_correct_share", "avoid_rate"))


def relation(points: Sequence[Mapping[str, Any]]) -> dict:
    """점 몇 개의 관계 `[탐색]`. **구간을 붙이지 않는다** (D216 · 규칙 6).

    왜 구간이 없는가 `[확실]`: 점이 섞기 실현 6개뿐이고 각 실현은 **한 번** 돌았다.
    상관계수의 구간을 적으면 6점에서 정밀도가 있는 것처럼 읽힌다 - 값과 순서만
    적고, 판정에는 쓰지 않는다.
    """
    pairs = []
    for a, b in RELATION_PAIRS:
        xs = [p.get(a) for p in points]
        ys = [p.get(b) for p in points]
        usable = [(float(x), float(y)) for x, y in zip(xs, ys)
                  if x is not None and y is not None]
        xv = [x for x, _ in usable]
        yv = [y for _, y in usable]
        pairs.append({"x": a, "y": b, "n_usable": len(usable),
                      "pearson": _pearson(xv, yv),
                      "spearman": _spearman(xv, yv)})
    spans = {}
    for key, _ in RELATION_PAIRS:
        vals = [p.get(key) for p in points if p.get(key) is not None]
        spans[key] = ({"min": round(min(vals), 4), "max": round(max(vals), 4),
                       "span": round(max(vals) - min(vals), 4)}
                      if vals else None)
    return {"mark": "[탐색]", "n_points": len(points), "points": list(points),
            "pairs": pairs, "spans": spans,
            "span_warning": ("가로축이 거의 움직이지 않으면 이 산점으로는 관계를 "
                             "볼 수 없다 - 상관값이 아니라 **폭**을 먼저 읽어야 "
                             "한다 (규칙 6)"),
            "reason": ("점이 모자란다 - 상관을 적지 않는다"
                       if len(points) < 3 else
                       "점이 적다 - 값과 순서만 적고 구간은 붙이지 않는다"),
            "no_interval": ("점 6개에 상관계수의 구간을 붙이지 않는다 "
                            "(D216 · 규칙 6)")}


def graph_laterality(seeds: Sequence[int], *, graph_dir=GRAPH_DIR) -> dict:
    """섞기 실현마다 **그래프의 동측 간선 비율**. 진짜 그래프는 전부 동측이다.

    왜 둘을 다 적는가 `[확실]`: D216이 등록한 "동측 비율"은 **기록 쪽**
    정의(`reported_side`가 참 방위와 같은 비율)다. 배선 쪽 동측 비율은 섞기가
    좌우 정보를 얼마나 없앴는지를 직접 재는 값이므로 **함께** 적는다 - 둘은
    다른 양이고 이름을 구별해 쓴다.
    """
    import pandas as pd

    from src.connectome import shuffle as shuf
    from src.eval.compare import laterality

    neurons = pd.read_parquet(Path(graph_dir) / "neurons.parquet")
    edges = pd.read_parquet(Path(graph_dir) / "edges.parquet")
    intact = laterality(neurons, edges)
    out = {"graph_dir": str(graph_dir), "intact": intact, "per_seed": {}}
    for seed in seeds:
        shuffled, report = shuf.shuffle_edges(edges, seed=int(seed))
        got = laterality(neurons, shuffled)
        got["edges_changed_fraction"] = report.edges_changed_fraction
        got["degree_preserved"] = report.degree_preserved
        out["per_seed"][str(seed)] = got
    return out


def resolve_shuffle_seed(spec: Mapping[str, Any], *, pilot_config) -> int | None:
    """섞기 실현의 시드. 접미사 없는 `shuffled`는 **파일럿 설정의 `seed`**다.

    왜 코드에 숫자를 적지 않는가 `[확실]`(규칙 2): 적합은
    `int(ctx.pilot["seed"])`로 섞는다(`f3_gf_specificity.py:218`). 같은 값을 여기에
    또 적으면 설정이 바뀔 때 **조용히 어긋난다** - 보고서가 가리키는 설정 파일에서
    읽고, 못 읽으면 `None`으로 둔다(0으로 메우지 않는다, 규칙 5).
    """
    seed = spec.get("shuffle_seed")
    if seed is not None:
        return int(seed)
    if str(spec.get("graph_key") or "") != "shuffled":
        return None
    try:
        import yaml

        got = yaml.safe_load(Path(pilot_config).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = (got or {}).get("seed")
    return None if value is None else int(value)


def _records(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        return []


def build(*, spec_dir=SPEC_DIR, readout_report=None, graph_dir=GRAPH_DIR) -> dict:
    """판독별 4칸 + 섞기 실현의 동측 비율 관계. 기록이 없으면 **적어 둔다**."""
    report_path = Path(readout_report or (PROJECT_ROOT / "reports"
                                          / "f3_gf_readouts_coincide.json"))
    fits = json.loads(report_path.read_text(encoding="utf-8"))["readouts"]

    per_readout = {}
    for name in fits:
        rows = _records(Path(spec_dir) / f"records_{name}.json")
        if not rows:
            per_readout[name] = {"status": "폐루프 기록이 없다", "cells": None}
            continue
        spec = fits[name].get("spec") or {}
        per_readout[name] = {
            "status": "측정", "question": spec.get("question"),
            "cell_type": spec.get("cell_type"), "graph": spec.get("graph"),
            "shuffle_seed": spec.get("shuffle_seed"),
            **four_cells(rows),
            "reported_side": reported_side_share(rows)}

    pilot_config = (json.loads(report_path.read_text(encoding="utf-8"))
                    .get("pilot_config"))
    shuffles = ro.gf_shuffle_readouts()
    seeds = {}
    for name in shuffles:
        spec = (fits.get(name) or {}).get("spec") or {}
        seeds[name] = resolve_shuffle_seed(spec, pilot_config=pilot_config)
        per_readout.setdefault(name, {})["shuffle_seed_resolved"] = seeds[name]
    lateral = graph_laterality([s for s in seeds.values() if s is not None],
                               graph_dir=graph_dir)
    lateral["pilot_config"] = pilot_config
    lateral["seed_of_plain_shuffle"] = seeds.get(ro.SHUFFLED_GF)
    points = []
    for name in shuffles:
        got = per_readout.get(name) or {}
        if got.get("status") != "측정":
            continue
        seed = seeds.get(name)
        wiring = (lateral["per_seed"].get(str(seed)) or {})
        points.append({
            "readout": name, "shuffle_seed": seed,
            "ipsilateral_fraction": wiring.get("ipsilateral_fraction"),
            "reported_side_share": (got.get("reported_side") or {}).get("share"),
            "direction_correct_share": _share(
                sum(c["n"] for k, c in got["cells"].items() if "맞음" in k),
                got["n_ball"]),
            "avoid_rate": got.get("avoid_rate_all")})
    return {
        "stage": "f3_cause_cells", "registered": "D216 ((c)1, 실행 전 커밋)",
        "mark": "[탐색]", "no_gpu": True, "spec_dir": str(spec_dir),
        "readout_report": str(report_path),
        "early_threshold_s": float(EARLY_S),
        "early_threshold_source": "scripts/f3_alarm_timing.py NEEDED_S",
        "per_readout": per_readout,
        "shuffle_laterality": lateral,
        "relation": relation(points),
        #: 섞기 6개는 **다 같은 정도로** 좌우를 무너뜨린다 - 진짜 회로를 참고점으로
        #: 나란히 적는다(상관에는 **넣지 않는다**: 1점 대 6점은 상관이 아니다)
        "reference_intact": {
            "readout": GF,
            "ipsilateral_fraction": (lateral.get("intact") or {}).get(
                "ipsilateral_fraction"),
            "direction_correct_share": _share(
                sum(c["n"] for k, c in
                    ((per_readout.get(GF) or {}).get("cells") or {}).items()
                    if "맞음" in k),
                (per_readout.get(GF) or {}).get("n_ball") or 0),
            "reported_side_share": ((per_readout.get(GF) or {})
                                    .get("reported_side") or {}).get("share"),
            "avoid_rate": (per_readout.get(GF) or {}).get("avoid_rate_all"),
            "why_not_in_the_correlation": ("점 1개는 상관에 넣을 수 없다 - 참고점"
                                           "으로만 적는다 (규칙 6)")},
        "note": ("[확실] 학습 없음 · 새 실행 없음 - 이미 돈 폐루프 기록만 읽었다. "
                 "칸은 결과를 갈라 본 것이고 개입이 아니다. test 분할은 열지 "
                 "않았다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="(c)1 4칸 분해 (D216)")
    parser.add_argument("--spec-dir", dest="spec_dir", default=str(SPEC_DIR))
    parser.add_argument("--readout-report", dest="readout_report", default=None)
    parser.add_argument("--graph-dir", dest="graph_dir", default=str(GRAPH_DIR))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(spec_dir=Path(args.spec_dir),
                    readout_report=args.readout_report,
                    graph_dir=Path(args.graph_dir))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    rows = [(n, e) for n, e in payload["per_readout"].items()
            if e.get("status") == "측정"]
    rows.sort(key=lambda kv: -(kv[1].get("avoid_rate_all") or 0.0))
    print(f"{'판독':26} {'회피':>7} {'이른·맞음':>18} {'이른·틀림':>18} "
          f"{'늦은·맞음':>18} {'늦은·틀림':>18}")
    for name, got in rows:
        cells = got["cells"]
        parts = []
        for key in CELLS:
            c = cells[key]
            rate = c["avoid_rate"]
            shown = "-" if rate is None else format(rate, ".3f")
            parts.append(format(c["share"], ".3f") + "/" + shown)
        print(f"{name:26} {got['avoid_rate_all']:7.4f} "
              + " ".join(f"{p:>18}" for p in parts))
    rel = payload["relation"]
    print(f"\n[관계] {rel['mark']} 점 {rel['n_points']}개")
    for pair in rel["pairs"]:
        print(f"  {pair['x']} 대 {pair['y']}: Pearson {pair['pearson']} · "
              f"Spearman {pair['spearman']} (점 {pair['n_usable']})")
    print(f"[cause-cells] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
