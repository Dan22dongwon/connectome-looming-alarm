"""C1 · C2: 새 팔이 **⑥과 같은 공 계획**에서 시작하게 할 표를 만든다 (D375 · D376 · D379).

`scripts/d327_plan_start.build`를 그대로 쓰고 **이름만** 바꾼다 — 시작 번호는 판독이나
팔과 무관하게 **⑥의 것**이기 때문이다(D327). 맞추지 못한 환경은 **0으로 메우지 않고**
수를 적는다(규칙 5). 그 수가 0이 아닌 칸은 결과 표에 표시한다.

    python scripts/c_plan_start.py --names circuit_hemi_gf_s1,... --out-dir runs/d376
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.d327_plan_start import build                 # noqa: E402
from scripts.f3_expC_table import CELLS                   # noqa: E402


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="C1 · C2 계획 시작 번호 표")
    parser.add_argument("--names", required=True,
                        help="팔·판독 이름 (쉼표로 나눈다)")
    parser.add_argument("--out-dir", dest="out_dir", required=True)
    args = parser.parse_args(argv)
    names = [n for n in args.names.split(",") if n]
    table = build(CELLS, reading="main", readouts=names)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alignment = {}
    for tag, got in table.items():
        (out_dir / f"plan_start_main_{tag}.json").write_text(
            json.dumps(got["plan_start"], ensure_ascii=False, indent=1), encoding="utf-8")
        alignment[tag] = {"n_aligned": got["n_aligned"], "n_failed": got["n_failed"]}
        print(f"  {tag}: ⑥ 맞춘 환경 {got['n_aligned']} · 못 맞춘 {got['n_failed']}")
    (out_dir / "plan_start_alignment.json").write_text(json.dumps(
        {"stage": "c_plan_start", "registered": "D375 · D376 · D379",
         "source_detector": "circuit_gf", "names": names, "cells": alignment,
         "note": "[확실] 시작 번호는 ⑥의 것이다. 맞추지 못한 환경은 0으로 메우지 "
                 "않고 수만 적는다 (규칙 5) - 0이 아닌 칸은 결과 표에 표시한다"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out_dir}/plan_start_alignment.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
