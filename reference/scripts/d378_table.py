"""D378 표 (D379 등록): ⑥에 **가장 불리한** 헛경보 맞춤에서도 거리 의존 뒤집힘이 남는가.

묻는 것은 하나다 `[확실]`(D378): ④는 임계를 바닥까지 내려도 캡처 헛경보가 0.000이라
맞출 수 있는 쪽이 ⑥뿐이고 그 방향은 ⑥에 불리하다. 그래서 이것은 **공정성 개선이 아니라
단방향 민감도 시험**이고, **기존 D331 판정은 바꾸지 않는다** — 나란히 적는다.

- 칸마다 ⑥ − ④를 다시 내고, **등록 보정(D331)의 같은 칸 값과 함께** 적는다.
- 거리 의존 뒤집힘(가까이 ⑥ · 7.4 m ④)이 **남았는가**를 칸 부호로만 적는다.
- 없는 칸은 0으로 메우지 않고 빼고 적는다(규칙 5).

    python scripts/d378_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import (                     # noqa: E402
    CELLS, FLOOR, cell_flags, diff_stats, null_alarm_rate, wilson,
)

REPORTS = PROJECT_ROOT / "reports"
RESULTS = PROJECT_ROOT / "results"
OUT = REPORTS / "f3_d378_tables.json"
GF, ENG = "circuit_gf", "engineered"
#: D331이 등록 보정에서 낸 칸별 ⑥ − ④ (방향 비교용 참조값)
D331 = RESULTS / "f3_v2" / "f3_d331_gf_eng_distance.json"
THRESHOLD = REPORTS / "f3_d378_threshold.json"


def registered_cells() -> dict:
    """D331의 칸별 ⑥ − ④ (있으면)."""
    if not D331.is_file():
        return {}
    payload = json.loads(D331.read_text(encoding="utf-8"))
    out = {}
    for tag, got in (payload.get("cells") or {}).items():
        if isinstance(got, dict):
            out[tag] = {k: got.get(k) for k in ("cell_mean", "diff", "point")
                        if got.get(k) is not None}
    return out


def build() -> dict:
    cells = [c for c in CELLS if c not in FLOOR]
    flags, per_cell, missing, nulls = {}, {}, [], {}
    for cell in CELLS:
        tag = f"d{cell[0]}_off{cell[1]}"
        path = REPORTS / f"f3_d378_records_{tag}.json"
        if not path.is_file():
            missing.append(f"{tag}: D378 기록 없음")
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        for detector in (GF, ENG):
            got = cell_flags(rows, detector)
            if not got:
                missing.append(f"{tag}: {detector} 공 없음")
                continue
            if cell not in FLOOR:
                flags[(cell, detector)] = got
            k = sum(got)
            per_cell.setdefault(tag, {})[detector] = {
                "n_ball": len(got), "avoid": round(k / len(got), 4),
                "avoid_ci95": wilson(k, len(got))}
            rate, n_null = null_alarm_rate(rows, detector)
            nulls.setdefault(tag, {})[detector] = {"null_alarm": rate, "n_null": n_null}
        if tag in per_cell and len(per_cell[tag]) == 2:
            a = per_cell[tag][GF]["avoid"]
            b = per_cell[tag][ENG]["avoid"]
            per_cell[tag]["gf_minus_eng"] = round(a - b, 4)

    usable = [c for c in cells if (c, GF) in flags and (c, ENG) in flags]
    pair = diff_stats(flags, GF, ENG, usable) if usable else None
    by_distance = {}
    for cell in usable:
        tag = f"d{cell[0]}_off{cell[1]}"
        by_distance[tag] = per_cell[tag]["gf_minus_eng"]
    flip = None
    if len(by_distance) == len(cells):
        near = [v for t, v in by_distance.items() if t.startswith(("d4p4", "d5p4"))]
        far = [v for t, v in by_distance.items() if t.startswith("d7p4")]
        flip = {"near_all_positive": all(v > 0 for v in near),
                "far_all_negative": all(v < 0 for v in far),
                "survived": bool(near and far and all(v > 0 for v in near)
                                 and all(v < 0 for v in far)),
                "reading": ("[탐색] ⑥에 가장 불리한 맞춤에서도 가까운 칸은 ⑥이, "
                            "7.4 m는 ④가 앞선다 - 거리 의존이 남았다"
                            if (near and far and all(v > 0 for v in near)
                                and all(v < 0 for v in far))
                            else "[탐색] 맞춤 뒤에는 거리 의존이 그대로 남지 않는다 - "
                                 "칸 부호를 그대로 적는다")}
    threshold = (json.loads(THRESHOLD.read_text(encoding="utf-8"))
                 if THRESHOLD.is_file() else None)
    return {
        "stage": "f3_d378_tables", "registered": "D378 · D379",
        "status": "탐색 (사후 등록이 아니라 사전 등록된 단방향 민감도 시험)",
        "threshold_change": threshold, "cells": per_cell,
        "null_alarm": nulls, "judged_cells": [f"d{c[0]}_off{c[1]}" for c in usable],
        "pair_gf_minus_eng": pair, "by_cell": by_distance,
        "distance_flip": flip, "registered_reference": registered_cells(),
        "missing": missing,
        "note": "[확실] ⑥의 임계만 FA <= 0.03으로 바꿨고 ④는 그대로다(D378). 기존 "
                "D331 판정은 **바꾸지 않는다** - 이 표는 나란히 둔다. 구간은 등록대로 "
                "독립 표본 부트스트랩이다(D314). 없는 칸은 빼고 적는다(규칙 5)",
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D378 헛경보 맞춤 표")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    report = build()
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    pair = report["pair_gf_minus_eng"]
    if pair:
        print(f"[D378] ⑥ − ④ 칸 평균 {pair['cell_mean']} {pair['cell_mean_ci95']} "
              f"({pair['cells']}칸)")
    for tag, value in report["by_cell"].items():
        print(f"  {tag}: {value}")
    if report["distance_flip"]:
        print(f"[D378] 거리 의존 {report['distance_flip']['survived']} - "
              f"{report['distance_flip']['reading']}")
    if report["missing"]:
        print(f"[D378] 없는 것 {len(report['missing'])}건")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
