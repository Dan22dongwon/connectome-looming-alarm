"""재현성 검증: 보관된 **에피소드 기록**에서 논문의 칸별 회피율을 다시 센다.

왜 있는가 `[확실]`: "숫자가 결과 파일과 같다"는 검사(`check_paper_numbers.py`)는
**색인표와 결과 파일**을 맞댄다. 그 결과 파일 자체가 원시 기록에서 제대로 나왔는지는
보지 않는다. 이 스크립트는 한 단계 더 내려가 `reports/f3_*_records_*.json`(에피소드
한 줄씩)에서 회피율을 **다시 세어** `results/f3_v2/*.json`의 칸 값과 맞댄다.

회피 = 공이 있던 에피소드 가운데 **맞지 않은** 것 (`f3_expC_table.cell_flags`와 같은
정의를 그 모듈에서 **가져다 쓴다** - 베끼지 않는다).

새 측정 없음 `[확실]`. 기존 파일은 고치지 않는다.

    python scripts/p0_reproduce_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, cell_flags, wilson  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
RESULTS = PROJECT_ROOT / "results" / "f3_v2"
OUT = PROJECT_ROOT / "reports" / "p0" / "reproduce_check.json"
TOLERANCE = 1e-4

#: 바닥 칸(4.4 m·중앙)은 판정에서 빠져 표에도 없다 - 빠짐으로 세고 넘어간다.
#: (논문 표 파일, 그 표의 `per_cell` 안 팔 이름, 기록 파일 꼴)
TARGETS = [
    ("f3_d327_tables_main.json", f"circuit_shuffled_gf_s{s}",
     "f3_d327_global_records_{}.json") for s in (1, 2, 3, 4, 5)
] + [
    ("f3_d388_tables.json", f"circuit_keepw_gf_s{s}",
     "f3_d388_keepw_records_{}.json") for s in (1, 2, 3, 4, 5)
] + [
    ("f3_d376_tables.json", f"circuit_hemi_gf_s{s}",
     ("f3_d327_hemi_records_{}.json" if s in (2, 3)
      else "f3_d376_hemi_records_{}.json")) for s in (1, 2, 3, 4, 5)
]


def published_cell(table: dict, arm: str, tag: str):
    """논문 표의 한 칸 값. 표 모양이 파일마다 조금 달라 둘 다 받는다."""
    per_cell = table.get("per_cell") or {}
    #: 꼴 (가): {칸: {팔: {...}}}
    row = (per_cell.get(tag) or {}).get(arm)
    if isinstance(row, dict):
        return row
    #: 꼴 (나): {팔: {칸: {...}}}
    row = (per_cell.get(arm) or {}).get(tag)
    return row if isinstance(row, dict) else None


def main() -> int:
    checked, mismatched, missing = [], [], []
    for fname, arm, rec_pattern in TARGETS:
        table = json.loads((RESULTS / fname).read_text(encoding="utf-8"))
        for distance, aim in CELLS:
            tag = f"d{distance}_off{aim}"
            rec_path = REPORTS / rec_pattern.format(tag)
            pub = published_cell(table, arm, tag)
            if pub is None or not rec_path.is_file():
                missing.append({"file": fname, "arm": arm, "cell": tag,
                                "published_found": pub is not None,
                                "records_found": rec_path.is_file()})
                continue
            rows = json.loads(rec_path.read_text(encoding="utf-8"))["rows"]
            flags = cell_flags(rows, arm)
            if not flags:
                missing.append({"file": fname, "arm": arm, "cell": tag,
                                "why": "기록에 그 팔의 공 에피소드가 없다"})
                continue
            recomputed = round(sum(flags) / len(flags), 4)
            pub_value = pub.get("avoid", pub.get("avoid_rate", pub.get("dodge_rate")))
            same = (pub_value is not None
                    and abs(float(pub_value) - recomputed) <= TOLERANCE)
            entry = {"file": fname, "arm": arm, "cell": tag,
                     "published": pub_value, "recomputed": recomputed,
                     "n_balls_published": pub.get("n_ball"),
                     "n_balls_recomputed": len(flags),
                     "wilson_recomputed": wilson(sum(flags), len(flags)),
                     "same": bool(same)}
            checked.append(entry)
            if not same:
                mismatched.append(entry)

    payload = {
        "stage": "p0_reproduce_check", "date": "2026-11-16",
        "tolerance": TOLERANCE,
        "n_checked": len(checked), "n_mismatched": len(mismatched),
        "n_missing": len(missing),
        "verdict": ("[확실] 보관된 에피소드 기록에서 다시 센 칸 회피율이 논문 표의 "
                    "값과 모두 같다" if not mismatched else
                    "[확실] 어긋난 칸이 있다 - 아래 목록을 본다"),
        "mismatched": mismatched, "missing": missing, "checked": checked,
        "note": "[확실] 새 측정 없음. 회피 정의는 `f3_expC_table.cell_flags`를 "
                "그대로 가져다 썼다 (공 있는 에피소드 가운데 맞지 않은 것)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"검사한 칸 {len(checked)}개 · 어긋남 {len(mismatched)}개 · "
          f"빠짐 {len(missing)}개")
    for row in mismatched[:10]:
        print(f"  어긋남 {row['arm']} {row['cell']}: 논문 {row['published']} vs "
              f"재계산 {row['recomputed']}")
    for row in missing[:5]:
        print(f"  빠짐 {row}")
    print(f"→ {OUT}")
    return 0 if not mismatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
