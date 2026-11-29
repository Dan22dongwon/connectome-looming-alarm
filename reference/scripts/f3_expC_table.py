"""실험 C 표 (D311 · D314): 칸 × 감지기 회피율과 H2(②−③).

**짝 맞춤 결함(D314)** 때문에 감지기끼리 같은 공을 보지 않았다 - 폐루프 실행기가
환경 하나를 다섯 감지기에 이어 써서 짝 계획의 에피소드 번호가 감지기마다 이어졌다.
그래서 구간은 **독립 표본**(칸·감지기마다 공을 따로 재표집)으로 낸다.

H2 점추정 = 판정 칸들의 (② − ③) **칸 평균**(D311 계산과 같은 가중). 공 합산 값도
같이 적는다. 바닥 칸은 표에 '제외(바닥)'으로 싣고 판정에서 뺀다 (D287·D311).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ORDER = ("circuit_gf", "circuit_pattern", "circuit_shuffled", "engineered", "ttc_integrator")
MARK = {"circuit_gf": "⑥", "circuit_pattern": "②", "circuit_shuffled": "③",
        "engineered": "④", "ttc_integrator": "⑦"}
CELLS = [(d, a) for a in ("0p15", "0p00") for d in ("4p4", "5p4", "6p4", "7p4")]

#: D315·D317 결함 표시. 값은 지우지 않고 **표시만** 한다.
DEFECT_AZIMUTH = "방위 누적합 미초기화 결함(D315)"
DEFECT_TTC = "온라인/오프라인 적분기 불일치(D315)"


def defect_mark(detector: str, aim_tag: str) -> dict:
    """④·⑦ 값의 결함 표시. 중앙 조준 칸(오프셋 0)은 어느 쪽으로 비켜도 되므로
    **방향 결함이 회피에 닿지 않는다** - ④는 그 칸에서 '방향 결함 무관'이다 (D317).
    ⑦은 헛경보 결함이 있어 중앙 칸도 무효다."""
    if detector == "engineered":
        if aim_tag == "0p00":
            return {"defect": None, "defect_note": "방향 결함 무관 (중앙 조준, D317)",
                    "usable": True}
        return {"defect": DEFECT_AZIMUTH, "defect_note": "[불확실] 재측정 전 판정에 쓰지 않는다",
                "usable": False}
    if detector == "ttc_integrator":
        return {"defect": f"{DEFECT_AZIMUTH} + {DEFECT_TTC}",
                "defect_note": "[불확실] 중앙 칸 포함 무효 - 판정에 쓰지 않는다 (D315·D317)",
                "usable": False}
    return {"defect": None, "defect_note": None, "usable": True}
FLOOR = {("4p4", "0p00")}


def wilson(k: int, n: int):
    if not n:
        return None
    z, p = 1.96, k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def cell_flags(records, detector):
    """한 칸·감지기의 공별 회피(1) / 피격(0). 회피 = 맞지 않음 (`aggregate`와 같다)."""
    return [0 if r["hit"] else 1 for r in records
            if r["detector"] == detector and r["has_ball"]]


def null_alarm_rate(records, detector):
    nulls = [r for r in records if r["detector"] == detector and not r["has_ball"]]
    if not nulls:
        return None, 0
    return round(sum(1 for r in nulls if r["alarmed"]) / len(nulls), 4), len(nulls)


def diff_stats(flags, a, b, cells, *, iters=10_000, seed=20291101):
    """칸 평균 차와 공 합산 차, 독립 표본 부트스트랩 95 % 구간."""
    import numpy as np

    rng = np.random.default_rng(seed)
    arrays = {(c, d): np.asarray(flags[(c, d)], dtype=float) for c in cells for d in (a, b)}
    point_cell = float(np.mean([arrays[(c, a)].mean() - arrays[(c, b)].mean() for c in cells]))
    na = sum(arrays[(c, a)].size for c in cells)
    nb = sum(arrays[(c, b)].size for c in cells)
    point_pool = (sum(arrays[(c, a)].sum() for c in cells) / na
                  - sum(arrays[(c, b)].sum() for c in cells) / nb)
    boots_cell, boots_pool = [], []
    for _ in range(iters):
        means_a, means_b, sa, sb = [], [], 0.0, 0.0
        for c in cells:
            xa = rng.choice(arrays[(c, a)], arrays[(c, a)].size)
            xb = rng.choice(arrays[(c, b)], arrays[(c, b)].size)
            means_a.append(xa.mean()); means_b.append(xb.mean())
            sa += xa.sum(); sb += xb.sum()
        boots_cell.append(float(np.mean(np.subtract(means_a, means_b))))
        boots_pool.append(sa / na - sb / nb)
    q = lambda v: (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4))
    return {"cell_mean": round(point_cell, 4), "cell_mean_ci95": q(boots_cell),
            "pooled": round(point_pool, 4), "pooled_ci95": q(boots_pool),
            "n_a": na, "n_b": nb, "cells": len(cells), "iters": iters,
            "method": "독립 표본 부트스트랩 (칸·감지기마다 공을 따로 재표집, D314)"}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="실험 C 표 (D311·D314)")
    parser.add_argument("--prefix", default="main", help="main 또는 sec")
    parser.add_argument("--timing", default="reports/f3_alarm_timing_v5c_pooled_fa010.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    rec_name = "f3_expC_records_{}.json" if args.prefix == "main" else "f3_expC_sec_records_{}.json"
    cells = [c for c in CELLS
             if (PROJECT_ROOT / "reports" / rec_name.format(f"d{c[0]}_off{c[1]}")).is_file()]
    timing = json.loads((PROJECT_ROOT / args.timing).read_text(encoding="utf-8"))
    capture_fa = {r["detector"]: r["false_alarm_rate"] for r in timing["rows"]
                  if r.get("dataset") == "capture" and r.get("reading") == "해독기 확률"}
    flags, table = {}, []
    for c in cells:
        tag = f"d{c[0]}_off{c[1]}"
        records = json.loads((PROJECT_ROOT / "reports" / rec_name.format(tag))
                             .read_text(encoding="utf-8"))["rows"]
        for det in ORDER:
            f = cell_flags(records, det)
            flags[(c, det)] = f
            fa, n_null = null_alarm_rate(records, det)
            table.append({"cell": tag, "floor": c in FLOOR, "detector": det,
                          "n_ball": len(f), "avoid": round(sum(f) / len(f), 4) if f else None,
                          "avoid_ci95": wilson(sum(f), len(f)),
                          "closed_loop_null_alarm": fa, "n_null": n_null,
                          "capture_fa": capture_fa.get(det),
                          **defect_mark(det, c[1])})
    judged = [c for c in cells if c not in FLOOR]
    out = {"stage": "f3_expC_table", "prefix": args.prefix, "registered": "D311 · D314",
           "cells": [f"d{c[0]}_off{c[1]}" for c in cells],
           "judged_cells": [f"d{c[0]}_off{c[1]}" for c in judged],
           "rows": table,
           "h2_pattern_minus_shuffled": diff_stats(flags, "circuit_pattern", "circuit_shuffled", judged),
           "gf_minus_shuffled": diff_stats(flags, "circuit_gf", "circuit_shuffled", judged),
           "capture_fa_gap_pattern_shuffled": (round(abs(capture_fa["circuit_pattern"]
                                                         - capture_fa["circuit_shuffled"]), 4)
                                               if capture_fa else None),
           "note": "[확실] 짝이 깨져 독립 표본 구간이다 (D314). 회피 = 맞지 않음. "
                   "바닥 칸은 표에 싣고 판정에서 뺐다 (규칙 5)"}
    path = Path(args.out or PROJECT_ROOT / "reports" / f"f3_expC_table_{args.prefix}.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[expC] {args.prefix}: 칸 {len(cells)} (판정 {len(judged)}) → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
