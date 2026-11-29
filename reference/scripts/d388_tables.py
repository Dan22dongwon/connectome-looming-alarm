"""D388 표: **가중치 보존 전역 섞기**(좌우 분리만 깨진다)를 기존 전역 섞기와 나란히 둔다.

판정 (D388, 결과 보기 전에 등록) `[확실]`: 실현마다 ⑥ − 섞기의 95 % 구간을
**'0 위' · '0 아래' · '0 포함'**으로 분류한 뒤 —

- **(ㄱ)** 다섯 전부 **'0 위'** → "**좌우 분리 붕괴만으로 손실이 생긴다**"
- **(ㄴ)** 다섯 전부 **'0 포함' 또는 '0 아래'** → "**기존 손실은 가중치 순열 몫이 크다**"
- **(ㄷ)** 그 밖 → "**실현에 따라 갈린다**"

크기도 함께 적는다 — 새 짝의 차를 **기존 전역 섞기(가중치 순열 포함)의 차와 나란히**
두어 두 축의 몫을 비교한다. 구간은 등록대로 **독립 표본 부트스트랩**이다(D314 · D327).

    python scripts/d388_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.d327_tables import capture_fa_gaps, gf_input_sums     # noqa: E402
from scripts.d376_tables import classify                          # noqa: E402
from scripts.f3_expC_table import (                               # noqa: E402
    CELLS, FLOOR, cell_flags, diff_stats, wilson,
)

REPORTS = PROJECT_ROOT / "reports"
RESULTS = PROJECT_ROOT / "results"
OUT = REPORTS / "f3_d388_tables.json"
GF = "circuit_gf"
KEEPW = [f"circuit_keepw_gf_s{s}" for s in (1, 2, 3, 4, 5)]
GLOBAL = [f"circuit_shuffled_gf_s{s}" for s in (1, 2, 3, 4, 5)]
RECORDS_GF = "f3_expC_records_{}.json"
RECORDS_KEEPW = "f3_d388_keepw_records_{}.json"
READOUT_KEEPW = RESULTS / "f3_v2" / "f3_gf_readouts_d388.json"
#: 기존 전역 섞기(가중치 순열 포함)의 주 판독 칸 평균 - 나란히 두는 참조값
GLOBAL_REF = RESULTS / "f3_v2" / "f3_d327_tables_main.json"


def load_rows(name: str):
    path = REPORTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def build() -> dict:
    cells = [c for c in CELLS if c not in FLOOR]
    flags, per_cell, missing = {}, {}, []
    for cell in cells:
        tag = f"d{cell[0]}_off{cell[1]}"
        gf_rows = load_rows(RECORDS_GF.format(tag))
        keepw_rows = load_rows(RECORDS_KEEPW.format(tag))
        if gf_rows is None or keepw_rows is None:
            missing.append(f"{tag}: 기록 없음")
            continue
        here = {GF: cell_flags(gf_rows, GF)}
        for name in KEEPW:
            got = cell_flags(keepw_rows, name)
            if got:
                here[name] = got
            else:
                missing.append(f"{tag}: {name} 공 없음")
        for name, got in here.items():
            flags[(cell, name)] = got
            k = sum(got)
            per_cell.setdefault(name, {})[tag] = {
                "n_ball": len(got), "avoid": round(k / len(got), 4) if got else None,
                "avoid_ci95": wilson(k, len(got))}

    usable = [c for c in cells if (c, GF) in flags]
    pairs, classes = {}, {}
    for name in KEEPW:
        got = [c for c in usable if (c, name) in flags]
        if len(got) != len(usable) or not got:
            continue
        pairs[name] = diff_stats(flags, GF, name, got)
        classes[name] = classify(pairs[name]["cell_mean_ci95"])

    ref = json.loads(GLOBAL_REF.read_text(encoding="utf-8")) if GLOBAL_REF.is_file() else {}
    side_by_side = {}
    for i, name in enumerate(KEEPW):
        old = ((ref.get("pairs") or {}).get(GLOBAL[i]) or {})
        if name in pairs and old:
            side_by_side[f"s{i + 1}"] = {
                "keepw_cell_mean": pairs[name]["cell_mean"],
                "keepw_ci95": pairs[name]["cell_mean_ci95"],
                "keepw_class": classes[name],
                "global_cell_mean": old.get("cell_mean"),
                "global_ci95": old.get("cell_mean_ci95"),
                "share_of_global": (round(pairs[name]["cell_mean"] / old["cell_mean"], 4)
                                    if old.get("cell_mean") else None),
            }

    done = [n for n in KEEPW if n in classes]
    if len(done) < len(KEEPW):
        verdict = {"branch": "미완", "n_measured": len(done),
                   "missing": [n for n in KEEPW if n not in classes],
                   "reading": "다섯 실현을 다 재지 못했다 - 갈래를 고르지 않는다 (규칙 5)"}
    elif all(classes[n] == "0 위" for n in KEEPW):
        verdict = {"branch": "(ㄱ)",
                   "reading": "좌우 분리 붕괴만으로 손실이 생긴다"}
    elif all(classes[n] in ("0 포함", "0 아래") for n in KEEPW):
        verdict = {"branch": "(ㄴ)",
                   "reading": "기존 손실은 가중치 순열 몫이 크다"}
    else:
        verdict = {"branch": "(ㄷ)", "reading": "실현에 따라 갈린다"}
    verdict["classes"] = classes

    alignment_path = PROJECT_ROOT / "runs" / "d388" / "plan_start_alignment.json"
    alignment = (json.loads(alignment_path.read_text(encoding="utf-8"))["cells"]
                 if alignment_path.is_file() else {})
    return {
        "stage": "f3_d388_tables", "registered": "D388",
        "reading": "main", "cells": [f"d{c[0]}_off{c[1]}" for c in usable],
        "per_cell": per_cell, "pairs": pairs, "verdict_f": verdict,
        "side_by_side": side_by_side,
        "capture_fa": capture_fa_gaps(readouts=READOUT_KEEPW),
        "input_sums": gf_input_sums(KEEPW),
        "plan_start_alignment": alignment, "missing": missing,
        "note": ("[확실] 이 섞기는 기존 전역 섞기와 **같은 이중 간선 교환**이고 "
                 "`permute_weights=False`인 것만 다르다 - 좌우 분리는 깨지고 가중치는 "
                 "자기 간선을 따라 움직인다(D387이 가른 두 축). 구간은 등록대로 독립 "
                 "표본 부트스트랩이고(D314 · D327) 계획 번호는 ⑥에 맞췄다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D388 가중치 보존 섞기 표")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    report = build()
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    v = report["verdict_f"]
    print(f"[D388] 칸 {len(report['cells'])} · 실현 {len(report['pairs'])}/5")
    for key, row in report["side_by_side"].items():
        print(f"  {key}: 가중치보존 {row['keepw_cell_mean']} {row['keepw_ci95']} "
              f"({row['keepw_class']}) · 기존 전역 {row['global_cell_mean']} · "
              f"몫 {row['share_of_global']}")
    print(f"[D388] 갈래 {v['branch']} - {v['reading']}")
    if report["missing"]:
        print(f"[D388] 없는 것 {len(report['missing'])}건")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
