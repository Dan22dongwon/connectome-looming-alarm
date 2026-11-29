"""C2 표 (D376 · D379): 반구 보존 **다섯 실현 전부**를 등록 문안대로 판정한다.

판정 (D379, 결과 보기 전에 등록) `[확실]`

1. 실현마다(s1~s5, **기존 s2·s3 포함**) ⑥ − 섞기의 95 % 구간을 **'0 위' · '0 아래' ·
   '0 포함'** 셋 중 하나로 분류한다.
2. **(ㄱ)** 다섯 전부 '0 위' → "좌우 분리를 넘는 배선 구조도 기여한다"
   **(ㄴ)** 다섯 전부 '0 아래' → "반구 안 배선을 흩으면 회피가 올라간다 — GF 입력 합이
   고정되지 않았으므로 **구조 효과로 읽지 않는다**"
   **(ㄷ)** 그 밖 전부 → "반구 보존 대조는 **실현에 따라 갈린다** — (e)는 어느 방향으로도
   주장하지 않는다"
3. **(ㄱ)은 등록 시점에 이미 불가능했다**: 기존 s2·s3가 둘 다 '0 아래'였다. 그 사실을
   `branch_a_possible: false`로 적어 둔다.

표본 처리는 다섯 실현이 **같다** `[확실]`: 전부 ⑥의 계획 번호에서 시작하고(`--plan-start`)
구간은 등록대로 **독립 표본 부트스트랩**이다(D314 · D327). 없는 실현은 **0으로 메우지
않고** 빼고 적는다(규칙 5).

    python scripts/d376_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.d327_tables import (                       # noqa: E402
    capture_fa_gaps, excludes_zero, gf_input_sums, mark_for, quality_marks,
)
from scripts.f3_expC_table import (                     # noqa: E402
    CELLS, FLOOR, cell_flags, diff_stats, wilson,
)

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f3_d376_tables.json"
GF = "circuit_gf"
#: 다섯 실현 - 기존 둘(D327)과 새 셋(D376)을 **한 표**에 넣는다
HEMI = [f"circuit_hemi_gf_s{s}" for s in (1, 2, 3, 4, 5)]
OLD = {"circuit_hemi_gf_s2", "circuit_hemi_gf_s3"}
#: 어느 기록 파일에서 오는가
RECORDS_OLD = "f3_d327_hemi_records_{}.json"
RECORDS_NEW = "f3_d376_hemi_records_{}.json"
RECORDS_GF = "f3_expC_records_{}.json"
#: 새 판독의 캡처 보정 (C2 (ㄱ))
READOUT_NEW = REPORTS / "f3_gf_readouts_d376.json"
READOUT_OLD = REPORTS / "f3_gf_readouts_v5c.json"
#: 1차 값 (등록 보정, `results/f3_spec/f3_hemi_table.json`) - 방향만 맞댄다 (D220 · D279)
V1_DIFF = {"circuit_hemi_gf_s1": -0.0553, "circuit_hemi_gf_s2": -0.1152,
           "circuit_hemi_gf_s3": -0.0468, "circuit_hemi_gf_s4": -0.1113,
           "circuit_hemi_gf_s5": -0.0576}
V1_EXCLUDES_ZERO = {"circuit_hemi_gf_s1": True, "circuit_hemi_gf_s2": True,
                    "circuit_hemi_gf_s3": False, "circuit_hemi_gf_s4": True,
                    "circuit_hemi_gf_s5": True}


def classify(ci) -> str:
    """구간을 '0 위' · '0 아래' · '0 포함' 셋 중 하나로 (끝이 0이면 포함, 보수적)."""
    low, high = float(ci[0]), float(ci[1])
    if low > 0:
        return "0 위"
    if high < 0:
        return "0 아래"
    return "0 포함"


def records_for(readout: str, tag: str) -> str:
    return (RECORDS_OLD if readout in OLD else RECORDS_NEW).format(tag)


def load_rows(name: str):
    path = REPORTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def alignment() -> dict:
    """칸마다 ⑥에 맞추지 못한 환경 수 (0이 아니면 표에 표시한다)."""
    out = {}
    for run in ("d375", "d376"):
        path = PROJECT_ROOT / "runs" / run / "plan_start_alignment.json"
        if path.is_file():
            out[run] = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return out


def build() -> dict:
    cells = [c for c in CELLS if c not in FLOOR]
    flags, per_cell, missing = {}, {}, []
    for cell in cells:
        tag = f"d{cell[0]}_off{cell[1]}"
        gf_rows = load_rows(RECORDS_GF.format(tag))
        if gf_rows is None:
            missing.append(f"{tag}: ⑥ 기록 없음")
            continue
        here = {GF: cell_flags(gf_rows, GF)}
        for readout in HEMI:
            rows = load_rows(records_for(readout, tag))
            got = cell_flags(rows, readout) if rows else []
            if got:
                here[readout] = got
            else:
                missing.append(f"{tag}: {readout} 기록 없음")
        for readout, got in here.items():
            flags[(cell, readout)] = got
            k = sum(got)
            per_cell.setdefault(readout, {})[tag] = {
                "n_ball": len(got), "avoid": round(k / len(got), 4) if got else None,
                "avoid_ci95": wilson(k, len(got))}

    usable = [c for c in cells if (c, GF) in flags]
    pairs, classes = {}, {}
    for readout in HEMI:
        got = [c for c in usable if (c, readout) in flags]
        if len(got) != len(usable) or not got:
            continue
        stats = diff_stats(flags, GF, readout, got)
        pairs[readout] = stats
        classes[readout] = classify(stats["cell_mean_ci95"])

    fa_old = capture_fa_gaps(readouts=READOUT_OLD)
    fa_new = capture_fa_gaps(readouts=READOUT_NEW)
    quality = {**quality_marks(READOUT_OLD), **quality_marks(READOUT_NEW)}
    marks = {}
    for readout in HEMI:
        fa = fa_old if readout in OLD else fa_new
        marks[readout] = {"mark": mark_for(readout, fa, quality),
                          "capture_fa_gap": (fa.get("gaps") or {}).get(readout)}

    done = [r for r in HEMI if r in classes]
    if len(done) < len(HEMI):
        verdict = {"branch": "미완", "n_measured": len(done),
                   "missing": [r for r in HEMI if r not in classes],
                   "reading": "다섯 실현을 다 재지 못했다 - 갈래를 고르지 않는다 (규칙 5)"}
    elif all(classes[r] == "0 위" for r in HEMI):
        verdict = {"branch": "(ㄱ)", "reading": "좌우 분리를 넘는 배선 구조도 기여한다"}
    elif all(classes[r] == "0 아래" for r in HEMI):
        verdict = {"branch": "(ㄴ)", "reading": "반구 안 배선을 흩으면 회피가 올라간다 "
                                                "— GF 입력 합이 고정되지 않았으므로 "
                                                "구조 효과로 읽지 않는다 (D231 · D234)"}
    else:
        verdict = {"branch": "(ㄷ)", "reading": "반구 보존 대조는 실현에 따라 갈린다 "
                                                "— (e)는 어느 방향으로도 주장하지 않는다"}
    verdict["classes"] = classes
    verdict["branch_a_possible"] = False
    verdict["branch_a_note"] = ("[확실] 등록 시점에 기존 s2·s3가 둘 다 '0 아래'였으므로 "
                                "(ㄱ)은 이미 불가능했다 (D379)")
    v1 = {r: {"v1_diff": V1_DIFF[r], "v1_excludes_zero": V1_EXCLUDES_ZERO[r],
              "v2_class": classes.get(r),
              "same_sign": (None if r not in pairs else
                            (V1_DIFF[r] < 0) == (pairs[r]["cell_mean"] < 0))}
          for r in HEMI}
    return {
        "stage": "f3_d376_tables", "registered": "D376 · D379",
        "reading": "main", "cells": [f"d{c[0]}_off{c[1]}" for c in usable],
        "per_cell": per_cell, "pairs": pairs, "verdict_e_v2": verdict,
        "marks": marks, "capture_fa": {"old": fa_old, "new": fa_new},
        "quality_gate": quality, "input_sums": gf_input_sums(HEMI),
        "v1_comparison": v1, "plan_start_alignment": alignment(),
        "missing": missing,
        "note": "[확실] 다섯 실현 전부를 **같은 방식**으로 냈다 - ⑥의 계획 번호에서 "
                "시작하고(--plan-start) 구간은 독립 표본 부트스트랩이다(D314 · D327). "
                "없는 실현은 0으로 메우지 않고 빼고 적는다(규칙 5). 1차와는 **방향만** "
                "맞댄다 - 1차는 재고 체크포인트 기하 캡처 보정이다(D220 · D279)",
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="C2 반구 보존 다섯 실현 표")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    report = build()
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    v = report["verdict_e_v2"]
    print(f"[C2] 칸 {len(report['cells'])} · 실현 {len(report['pairs'])}/5")
    for name, stats in report["pairs"].items():
        mark = report["marks"][name]["mark"]
        print(f"  {name}: {stats['cell_mean']} {stats['cell_mean_ci95']} "
              f"→ {v['classes'].get(name)} {mark}")
    print(f"[C2] 갈래 {v['branch']} - {v['reading']}")
    if report["missing"]:
        print(f"[C2] 없는 것 {len(report['missing'])}건: {report['missing'][:3]} ...")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
