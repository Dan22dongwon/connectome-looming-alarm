"""실험 C 짝 비교의 **두 민감도**를 파일로 남긴다 (D316 · D320의 값).

왜 있는가 `[확실]`: 두 값이 결정 기록에만 있어 논문이 가리킬 파일이 없었다.

1. **판독** (D320): 주 판독(dev 적합 해독기)과 보조 판독(로봇 적합 해독기)을 **둘 다
   돈 4칸**(6.4 · 7.4 m × 두 조준)에서 맞댄다. `f3_expC_table_main.json`의 짝 값은
   **판정 7칸**이라 보조의 4칸과 칸 묶음이 달라 그대로 맞댈 수 없다.
2. **정면 띠** (D315 · D316): 판정 7칸에서 `|방위| < 5°` 공을 **빼고** 같은 짝을
   다시 센다. 그 띠에서는 쪽을 알 수 없어 규칙의 방향이 우연 수준이고(D309 0.455),
   ③이 8칸 중 7칸에서 그 공을 가장 많이 받았다(D315).

새로 돌리는 것이 없다 `[확실]`: 에피소드 기록을 다시 읽고, 통계는
`f3_expC_table.diff_stats`를 **그대로** 쓴다(독립 표본 부트스트랩 10,000회 · 씨 고정,
D314). 칸 평균과 공 합산을 함께 적는다.

    python scripts/f3_expC_pair_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR, MARK, cell_flags, diff_stats  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f3_expC_pair_sensitivity.json"
#: 정면 띠 경계 (D301 · D309: 이 안에서는 쪽을 알 수 없다)
FRONTAL_DEG = 5.0
#: 보조 판독이 돈 칸만 (주 판독은 8칸을 돌았다, D304)
SEC_RECORDS = "f3_expC_sec_records_{}.json"
MAIN_RECORDS = "f3_expC_records_{}.json"
#: 짝. ④·⑦은 D317 표시가 걸려 있어 여기서 다루지 않는다 (판독 비교는 ⑥·②·③)
PAIRS = (("circuit_pattern", "circuit_shuffled", "H2 (② − ③)"),
         ("circuit_gf", "circuit_shuffled", "⑥ − ③"))


def _excludes_zero(ci: tuple[float, float] | list[float]) -> bool:
    """구간이 0을 **포함하지 않는가**. 끝이 0이면 포함으로 본다 (보수적)."""
    low, high = float(ci[0]), float(ci[1])
    return low > 0.0 or high < 0.0


def shared_cells() -> list[tuple[str, str]]:
    """두 판독이 **둘 다 돈** 칸. 바닥 칸은 판정에서 뺀다 (D311)."""
    return [c for c in CELLS if c not in FLOOR
            and (REPORTS / MAIN_RECORDS.format(f"d{c[0]}_off{c[1]}")).is_file()
            and (REPORTS / SEC_RECORDS.format(f"d{c[0]}_off{c[1]}")).is_file()]


def flags_for(pattern: str, cells, *, outside_frontal: bool = False) -> dict:
    """칸·감지기마다 공별 회피(1)/피격(0). `outside_frontal`이면 정면 띠 공을 뺀다."""
    out = {}
    for cell in cells:
        tag = f"d{cell[0]}_off{cell[1]}"
        rows = json.loads((REPORTS / pattern.format(tag)).read_text(encoding="utf-8"))["rows"]
        if outside_frontal:
            rows = [r for r in rows
                    if abs(float(r.get("bearing_deg") or 0.0)) >= FRONTAL_DEG]
        for detector in {d for pair in PAIRS for d in pair[:2]}:
            out[(cell, detector)] = cell_flags(rows, detector)
    return out


def judge_cells() -> list[tuple[str, str]]:
    """주 판독의 **판정 7칸** (바닥 칸 제외, D311 · D316과 같은 묶음)."""
    return [c for c in CELLS if c not in FLOOR
            and (REPORTS / MAIN_RECORDS.format(f"d{c[0]}_off{c[1]}")).is_file()]


def frontal_band_block() -> dict:
    """판정 7칸에서 정면 띠를 넣은 값과 뺀 값 (D315 · D316 민감도)."""
    cells = judge_cells()
    out = {}
    for name, outside in (("with_frontal", False), ("outside_frontal", True)):
        flags = flags_for(MAIN_RECORDS, cells, outside_frontal=outside)
        out[name] = {f"{a}-{b}": {"label": label, **diff_stats(flags, a, b, cells)}
                     for a, b, label in PAIRS}
    shrink = {}
    for key in out["with_frontal"]:
        full, cut = out["with_frontal"][key], out["outside_frontal"][key]
        shrink[key] = {
            "label": full["label"],
            "with_frontal": full["cell_mean"], "with_frontal_ci95": full["cell_mean_ci95"],
            "outside_frontal": cut["cell_mean"], "outside_frontal_ci95": cut["cell_mean_ci95"],
            "same_sign": (full["cell_mean"] > 0) == (cut["cell_mean"] > 0),
            "both_exclude_zero": _excludes_zero(full["cell_mean_ci95"])
            and _excludes_zero(cut["cell_mean_ci95"]),
            "size_ratio_outside_over_with": (round(cut["cell_mean"] / full["cell_mean"], 2)
                                             if full["cell_mean"] else None),
        }
    return {"cells": [f"d{c[0]}_off{c[1]}" for c in cells], "frontal_deg": FRONTAL_DEG,
            "pairs": out, "comparison": shrink,
            "note": ("[확실] 주 판독 판정 7칸만. 정면 띠를 빼면 공이 줄므로 구간이 "
                     "넓어지는 몫도 섞인다 - 크기 비는 그만큼 거칠게 읽는다")}


def build() -> dict:
    cells = shared_cells()
    readings = {"main": MAIN_RECORDS, "secondary": SEC_RECORDS}
    pairs: dict[str, dict] = {}
    avoid: dict[str, dict] = {}
    for name, pattern in readings.items():
        flags = flags_for(pattern, cells)
        avoid[name] = {
            f"d{c[0]}_off{c[1]}": {
                detector: (round(sum(flags[(c, detector)]) / len(flags[(c, detector)]), 4)
                           if flags[(c, detector)] else None)
                for detector in sorted({d for pair in PAIRS for d in pair[:2]})}
            for c in cells}
        pairs[name] = {f"{a}-{b}": {"label": label, **diff_stats(flags, a, b, cells)}
                       for a, b, label in PAIRS}
    comparison = {}
    for key in pairs["main"]:
        main, sec = pairs["main"][key], pairs["secondary"][key]
        comparison[key] = {
            "label": main["label"],
            "main_cell_mean": main["cell_mean"], "main_ci95": main["cell_mean_ci95"],
            "secondary_cell_mean": sec["cell_mean"], "secondary_ci95": sec["cell_mean_ci95"],
            "same_sign": (main["cell_mean"] > 0) == (sec["cell_mean"] > 0),
            "both_exclude_zero": _excludes_zero(main["cell_mean_ci95"])
            and _excludes_zero(sec["cell_mean_ci95"]),
            "ratio_main_over_secondary": (round(main["cell_mean"] / sec["cell_mean"], 2)
                                          if sec["cell_mean"] else None),
        }
    return {"stage": "f3_expC_pair_sensitivity",
            "registered": "D295 · D304 · D315 · D316 · D320",
            "cells": [f"d{c[0]}_off{c[1]}" for c in cells],
            "marks": MARK, "avoid_by_cell": avoid, "pairs": pairs,
            "readout_comparison": comparison,
            "frontal_band": frontal_band_block(),
            "note": ("[확실] 새로 돌린 것이 없다 - 같은 4칸의 두 판독 기록을 다시 읽어 "
                     "`f3_expC_table.diff_stats`로 쟀다. 주 판독의 **판정 7칸** 값은 "
                     "`f3_expC_table_main.json`에 그대로 있고 이 파일은 **보조와 같은 "
                     "4칸**만 센다. ④·⑦은 D317 표시 대상이라 이 표에 없다")}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="실험 C 짝 비교의 두 민감도 - 판독(D320) · 정면 띠(D316)")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    payload = build()
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    print(f"[판독 비교] 칸 {len(payload['cells'])}: {', '.join(payload['cells'])}")
    for key, got in payload["readout_comparison"].items():
        print(f"  {got['label']:<12} 주 {got['main_cell_mean']} {got['main_ci95']}"
              f"  →  보조 {got['secondary_cell_mean']} {got['secondary_ci95']}"
              f"   같은 부호 {got['same_sign']} · 배수 {got['ratio_main_over_secondary']}")
    band = payload["frontal_band"]
    print(f"[정면 띠] 판정 {len(band['cells'])}칸 · |방위| < {band['frontal_deg']}° 제외")
    for key, got in band["comparison"].items():
        print(f"  {got['label']:<12} 포함 {got['with_frontal']} {got['with_frontal_ci95']}"
              f"  →  제외 {got['outside_frontal']} {got['outside_frontal_ci95']}"
              f"   크기 비 {got['size_ratio_outside_over_with']}")
    print(f"[적었다] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
