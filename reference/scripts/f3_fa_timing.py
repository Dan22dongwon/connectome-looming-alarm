"""쓸기에서 **헛경보 기준점 하나**를 골라 폐루프가 읽는 임계 파일로 만든다 (D292).

왜 `[확실]`: 실험 C의 주 판독은 **FA ≤ 0.10**이다(D292). 폐루프(`f3_rule_gate --timing`)는
`rows`에서 (dataset, detector, reading='해독기 확률')을 찾아 `threshold`를 읽으므로
(`f3_closed_loop.alarm_threshold`), 쓸기의 그 기준점 줄만 **그 꼴로** 옮긴다.

감지기가 하나라도 빠지거나 그 기준점을 쓸지 않았으면 **멈춘다** - 조용히 다른 임계로
떨어지면 그 감지기만 다른 작동점에서 재어진다(D206에서 실제로 일어난 일이다).

    python scripts/f3_fa_timing.py --sweep reports/f3_alarm_timing_v1c_sweep.json \
        --fa-level 0.10 --out reports/f3_alarm_timing_v1c_fa010.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DETECTORS = ("engineered", "circuit_gf", "circuit_pattern", "circuit_shuffled",
             "ttc_integrator")
READING = "해독기 확률"


def rows_at_level(sweeps, level: float, detectors, *, dataset: str = "capture") -> list[dict]:
    picked = []
    for detector in detectors:
        hit = [r for r in sweeps
               if r.get("detector") == detector and r.get("reading") == READING
               and r.get("dataset", dataset) == dataset
               and abs(float(r.get("fa_level", -1)) - level) < 1e-9]
        if not hit:
            raise SystemExit(
                f"{detector}: 기준점 {level:.2f}의 '{READING}' 줄이 쓸기에 없다 - "
                f"멈춘다 (조용히 다른 임계로 떨어지지 않는다, D206·D292)")
        row = dict(hit[0])
        row["reading"] = READING
        row["dataset"] = dataset
        picked.append(row)
    return picked


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="기준점 하나의 임계 파일 (D292)")
    parser.add_argument("--sweep", required=True, help="`--fa-levels`로 낸 쓸기 파일")
    parser.add_argument("--fa-level", dest="fa_level", type=float, required=True)
    parser.add_argument("--detectors", default=",".join(DETECTORS))
    parser.add_argument("--dataset", default="capture")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.sweep).read_text(encoding="utf-8"))
    sweeps = payload.get("fa_sweeps") or []
    if not sweeps:
        raise SystemExit(f"{args.sweep}에 `fa_sweeps`가 없다 - `--fa-levels`로 다시 돌린다")
    detectors = [d for d in args.detectors.split(",") if d]
    rows = rows_at_level(sweeps, float(args.fa_level), detectors, dataset=args.dataset)
    report = {
        "stage": "f3_alarm_timing (기준점 선택본)",
        "source_sweep": str(args.sweep),
        "fa_level": float(args.fa_level),
        "registered": "D292",
        "needed_s": payload.get("needed_s"),
        "rows": rows,
        "note": "[확실] 새로 적합하지 않았다 - 쓸기에서 그 기준점 줄만 옮겼다. "
                "`false_alarm_rate`는 **실현값**이고 기준점과 다를 수 있다 (D292 (1)(3): "
                "표에 그대로 적고 기준점은 바꾸지 않는다)",
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    for row in rows:
        print(f"{row['detector']:>18s} 임계 {row['threshold']:.6f} · 실현 헛경보 "
              f"{row.get('false_alarm_rate')} · 경보율 {row.get('alarm_rate')}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
