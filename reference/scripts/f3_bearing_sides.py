"""방위 부호별 회피율과 **균형 판정** (D171 기준 2의 재료).

왜 따로 있는가 `[확실]`: 한쪽 쏠림은 전체 회피율로는 보이지 않는다 - 1회차 ①은
전체 0.5134인데 방위 + 0.1325 · 방위 − 0.9137이었다. 재판정 기준 2는 **세 시드 각각**
방위 ± 구간이 겹치는지를 묻고, 그 값은 에피소드 기록에서만 나온다.

에피소드 기록은 `results/`로 복사할 때 떼어내므로(`collect_results.TRIM_KEYS`) 여기서
**요약을 따로 남겨** 논문 색인이 가리킬 수 있게 한다. 재계산이 아니라 같은 기록의 집계다.

    python scripts/f3_bearing_sides.py reports/f3_main_oracle_seed20271101.json ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FRONTAL_DEG = 5.0


def bearing_sides(records, *, frontal_deg: float = FRONTAL_DEG) -> dict:
    """방위 +/−/정면 띠별 회피율과 95 % 구간, 그리고 균형 여부.

    정면 띠(|방위| < 5°)는 화면으로 맞을 쪽을 알 수 없어 따로 센다(D112).
    """
    from scripts.f1_logic import _wilson
    from scripts.f3_select import balanced

    ball = [r for r in records if r.get("has_ball")]
    buckets = {
        "plus": [r for r in ball if float(r.get("bearing_deg", 0.0)) >= frontal_deg],
        "minus": [r for r in ball if float(r.get("bearing_deg", 0.0)) <= -frontal_deg],
        "frontal": [r for r in ball
                    if abs(float(r.get("bearing_deg", 0.0))) < frontal_deg],
    }
    out = {"n_ball": len(ball), "frontal_deg": float(frontal_deg)}
    for name, rows in buckets.items():
        if not rows:
            out[name] = {"n": 0, "avoid_rate": None, "ci95": None}
            continue
        hits = sum(1 for r in rows if r.get("hit"))
        low, high = sorted(1 - x for x in _wilson(hits, len(rows)))
        out[name] = {"n": len(rows), "avoid_rate": round(1 - hits / len(rows), 4),
                     "ci95": [round(low, 4), round(high, 4)]}
    out["balanced"] = balanced({"ci_plus": out["plus"]["ci95"],
                                "ci_minus": out["minus"]["ci95"]})
    out["gap"] = (round(abs(out["plus"]["avoid_rate"] - out["minus"]["avoid_rate"]), 4)
                  if out["plus"]["ci95"] and out["minus"]["ci95"] else None)
    return out


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="방위 부호별 회피율 요약")
    parser.add_argument("payloads", nargs="+", help="f3_train 결과 JSON 경로")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports"
                                             / "f3_bearing_sides.json"))
    args = parser.parse_args(argv)

    rows = []
    for name in args.payloads:
        path = Path(name)
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("episodes") or []
        if not records:
            print(f"  {path.name}: 에피소드 기록이 없다 - 건너뛴다", flush=True)
            continue
        summary = bearing_sides(records)
        summary.update({"file": path.name, "signal": payload.get("signal"),
                        "seed": payload.get("seed"),
                        "iterations": payload.get("iterations"),
                        "avoid_rate": (payload.get("eval") or {}).get("avoid_rate")})
        rows.append(summary)
        print(f"  {path.stem}: 전체 {summary['avoid_rate']} | 방위 + "
              f"{summary['plus']['avoid_rate']} {summary['plus']['ci95']} | − "
              f"{summary['minus']['avoid_rate']} {summary['minus']['ci95']} | 균형 "
              f"{summary['balanced']} (차이 {summary['gap']})", flush=True)
    payload = {"stage": "f3_bearing_sides", "rows": rows,
               "note": "[확실] 같은 에피소드 기록의 집계다(재계산 아님). 균형 판정은 "
                       "D171의 기준 2와 같은 규칙(방위 ± 95 % 구간 겹침)이다"}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[bearing] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
