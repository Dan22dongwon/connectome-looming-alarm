"""C1 표 (D375 · D379): 2차 실험 C 칸의 **바닥선과 천장선**을 한 표로 모은다.

**판정에 쓰지 않는다** `[확실]`(D375): 이 표는 "감지기 칸 값이 무엇 사이에 있는가"만
보여 준다. 가설(H1 · H2 · (다) · (e))에는 쓰지 않는다.

- ⑤a는 **고정 쪽**으로 늘 비킨다(D379) — 투수가 선행 조준을 하므로 미리 움직이면 공이
  따라온다. ⑤b는 움직이지 않는다. ①은 선행 **0.54 s**(4.4 m에서는 발사 순간으로 깎인다).
- 비교용으로 ⑥(실험 C 주 판독)과 고친 ④(D321)의 칸 값을 같은 표에 나란히 둔다.
- 없는 칸은 **0으로 메우지 않고** 빼고 적는다(규칙 5).

    python scripts/c1_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR          # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
RESULTS = PROJECT_ROOT / "results"
OUT = REPORTS / "f3_c1_table.json"
ARMS = ("constant_alarm", "constant_silent", "oracle_lead")
LABELS = {"constant_alarm": "⑤a 항상 경보", "constant_silent": "⑤b 항상 침묵",
          "oracle_lead": "① 정답 경보 (선행 0.54 s)"}


def reference_cells() -> dict:
    """⑥과 고친 ④의 칸 값 (비교용, 이미 보관된 결과에서 읽는다)."""
    out: dict = {}
    expc = RESULTS / "f3_v2" / "f3_expC_table_main.json"
    if expc.is_file():
        for row in json.loads(expc.read_text(encoding="utf-8"))["rows"]:
            if row["detector"] == "circuit_gf":
                out.setdefault(row["cell"], {})["circuit_gf"] = {
                    "avoid": row["avoid"], "ci95": row["avoid_ci95"],
                    "n_ball": row["n_ball"]}
    d321 = RESULTS / "f3_v2" / "f3_d321_tables.json"
    if d321.is_file():
        for cell, got in json.loads(d321.read_text(encoding="utf-8"))["main"].items():
            eng = got.get("engineered")
            if eng:
                out.setdefault(cell, {})["engineered"] = {
                    "avoid": eng["avoid"], "ci95": eng["avoid_ci95"],
                    "n_ball": eng["n_ball"]}
    return out


def build() -> dict:
    cells, missing = {}, []
    for cell in CELLS:
        tag = f"d{cell[0]}_off{cell[1]}"
        path = REPORTS / f"f3_c1_{tag}.json"
        if not path.is_file():
            missing.append(f"{tag}: C1 기록 없음")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = {r["arm"]: r for r in payload["rows"]}
        cells[tag] = {
            "floor": cell in FLOOR,
            "distance_m": payload["distance_m"], "aim_offset_m": payload["aim_offset_m"],
            "oracle_lead_clamped_to_launch": payload["oracle_lead_clamped_to_launch"],
            "arms": {arm: {k: rows[arm][k] for k in
                           ("avoid_rate", "ci95", "n_ball", "n_null",
                            "command_sum_mean", "command_sum_mean_null")}
                     for arm in ARMS if arm in rows},
        }
        for arm in ARMS:
            if arm not in rows:
                missing.append(f"{tag}: {arm} 줄 없음")
    judged = [t for t, got in cells.items() if not got["floor"]]
    band = {}
    for arm in ARMS:
        vals = [cells[t]["arms"][arm]["avoid_rate"] for t in judged
                if arm in cells[t]["arms"] and cells[t]["arms"][arm]["avoid_rate"] is not None]
        band[arm] = ({"n_cells": len(vals), "min": min(vals), "max": max(vals),
                      "cell_mean": round(sum(vals) / len(vals), 4)} if vals
                     else {"n_cells": 0})
    return {
        "stage": "f3_c1_table", "registered": "D375 · D379",
        "labels": LABELS, "cells": cells, "judged_cells": judged,
        "cell_mean_band": band, "reference": reference_cells(),
        "missing": missing,
        "use": "[확실] 바닥선·천장선 서술에만 쓴다 - 가설 판정에 쓰지 않는다 (D375)",
        "note": "[확실] 감지기 없는 세 팔이다(보정·해독기·학습 없음). ⑤a의 쪽은 1차 "
                "구현 그대로 고정 쪽이다(D379). 4.4 m에서는 선행 0.54 s가 비행 0.44 s "
                "보다 길어 경보가 **발사 순간**으로 깎인다 - 그 칸의 천장은 몸이 아니라 "
                "발사 시각이 정한다. 없는 칸은 빼고 적는다(규칙 5)",
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="C1 바닥선·천장선 표")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    report = build()
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"[C1] 칸 {len(report['cells'])} (판정 {len(report['judged_cells'])})")
    for arm, got in report["cell_mean_band"].items():
        if got.get("n_cells"):
            print(f"  {LABELS[arm]}: 칸 평균 {got['cell_mean']} "
                  f"(최저 {got['min']} · 최고 {got['max']}, {got['n_cells']}칸)")
    if report["missing"]:
        print(f"[C1] 없는 것 {len(report['missing'])}건")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
