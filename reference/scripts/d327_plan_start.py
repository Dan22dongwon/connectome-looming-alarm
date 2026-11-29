"""D327: 새 판독이 **⑥과 같은 계획 번호 묶음**에서 시작하게 할 표를 만든다.

왜 필요한가 `[확실]`: ⑥의 원 실행은 **결함 실행기**(D314)로 돌아 감지기마다 계획
번호가 이어졌다 — ⑥은 환경마다 48·41·48… 번부터 봤다. 고친 실행기(D321)는 감지기마다
0에서 시작하므로, ⑥과 **같은 장면**을 보게 하려면 그 시작 번호를 지정해야 한다
(`f3_rule_gate.py --plan-start`).

시작 번호는 **기록에서 되살린다** `[확실]`: `f3_expC_audit.cell_audit`가 결정적인 짝
계획(`f3_logic.episode_plan_for`)에 기록을 맞대어 환경마다 어긋남을 찾는다. 맞추지
못한 환경은 **0으로 메우지 않고 빼고**, 몇 개를 못 맞췄는지 적는다(규칙 5).

짝이 되더라도 **주 판정은 독립 표본**이다(D327): 같은 공 계획에도 결과가 27~36 %
뒤집히고(D322 4) ⑥의 원 실행은 칸마다 에피소드 수가 조금 다르다.

    python scripts/d327_plan_start.py --reading main
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_audit import cell_audit            # noqa: E402
from scripts.f3_expC_table import CELLS                 # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
#: ⑥의 계획 번호를 베낀다 - 짝이 될 상대가 ⑥이다
SOURCE_DETECTOR = "circuit_gf"
#: D327이 등록한 판독 7개
READOUTS = ([f"circuit_shuffled_gf_s{s}" for s in (1, 2, 3, 4, 5)]
            + ["circuit_hemi_gf_s3", "circuit_hemi_gf_s2"])
RECORDS = {"main": "f3_expC_records_{}.json", "sec": "f3_expC_sec_records_{}.json"}


def starts_for_cell(tag: str, distance: float, *, reading: str = "main") -> dict:
    """한 칸의 환경별 ⑥ 시작 번호와 못 맞춘 환경 수."""
    path = REPORTS / RECORDS[reading].format(tag)
    if not path.is_file():
        raise SystemExit(f"기록이 없다: {path}")
    audit = cell_audit(path, distance)
    offsets = audit["offsets"].get(SOURCE_DETECTOR) or {}
    failed = int(audit["aligned"].get((SOURCE_DETECTOR, "실패"), 0))
    return {"offsets": {str(env): int(off) for env, off in sorted(offsets.items())},
            "n_aligned": len(offsets), "n_failed": failed}


def build(cells=CELLS, *, reading: str = "main", readouts=READOUTS) -> dict:
    out = {}
    for distance_tag, aim in cells:
        tag = f"d{distance_tag}_off{aim}"
        distance = float(distance_tag.replace("p", "."))
        got = starts_for_cell(tag, distance, reading=reading)
        out[tag] = {"source": SOURCE_DETECTOR, "distance_m": distance,
                    "n_aligned": got["n_aligned"], "n_failed": got["n_failed"],
                    "plan_start": {name: got["offsets"] for name in readouts}}
    return out


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D327 계획 시작 번호 표")
    parser.add_argument("--reading", default="main", choices=sorted(RECORDS))
    parser.add_argument("--out-dir", dest="out_dir",
                        default=str(PROJECT_ROOT / "runs" / "d327"))
    args = parser.parse_args(argv)
    cells = CELLS if args.reading == "main" else [c for c in CELLS
                                                 if c[0] in ("6p4", "7p4")]
    table = build(cells, reading=args.reading)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag, got in table.items():
        path = out_dir / f"plan_start_{args.reading}_{tag}.json"
        path.write_text(json.dumps(got["plan_start"], ensure_ascii=False, indent=1),
                        encoding="utf-8")
        print(f"  {tag}: ⑥ 맞춘 환경 {got['n_aligned']} · 못 맞춘 {got['n_failed']}"
              f" → {path.name}")
    summary = out_dir / f"plan_start_{args.reading}_summary.json"
    summary.write_text(json.dumps(
        {"stage": "d327_plan_start", "registered": "D327", "reading": args.reading,
         "source_detector": SOURCE_DETECTOR, "readouts": list(READOUTS),
         "cells": {t: {k: v for k, v in g.items() if k != "plan_start"}
                   for t, g in table.items()},
         "note": "[확실] ⑥의 계획 번호를 기록에서 되살렸다. 못 맞춘 환경은 0으로 "
                 "메우지 않고 뺐다 - 그 환경은 새 실행에서 0부터 시작한다"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[적었다] {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
