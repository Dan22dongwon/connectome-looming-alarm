"""참경보의 **선행 시간**이 ⑥ 우위를 설명하는가 (D193, 분석만 · 새로 돌리는 것 없음).

사용자 지시(2026-10-23): 오프라인 로봇 캡처의 "**≥0.43 s 비율**"이 폐루프 순서와 같다
(⑥ 0.677 > ④ 0.397 > ② 0.304 > ⑦ 0.270). 그래서 관문이 남긴 **폐루프 기록**에서
입력별로 (1) 참경보의 선행 시간 분포 (2) 참경보 안에서 "선행 ≥ 0.43 s 여부"로 나눈
회피율을 낸다. 34절의 후보 1(헛경보)·2(쪽 안정성)가 순서를 설명하지 못했으므로(D189)
남은 후보는 **참경보의 시점**이다.

재는 것은 관문 기록뿐이다 `[확실]`: `remaining_s`는 경보가 켜진 순간부터 도착까지 남은
시간이고, 결과(`hit`)는 환경이 준 값이다(D174의 합치기). 새로 돌리는 것이 없다.

읽을 때 주의 `[확실]`: 이 표는 **사람 규칙 정책 아래**의 폐루프다. 규칙은 경보가 켜지면
곧 움직이므로 선행 시간이 곧 "반응할 시간"이다. 학습된 정책에서는 달라질 수 있다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 사용자가 준 기준값 - 오프라인 캡처에서 순서를 재현한 경계 (D193)
LEAD_THRESHOLD_S = 0.43
#: 오프라인 캡처의 ≥0.43 s 비율 (사용자 지시 2026-10-23, 대조용으로만 적는다)
OFFLINE_SHARE = {"circuit_gf": 0.677, "engineered": 0.397,
                 "circuit_pattern": 0.304, "ttc_integrator": 0.270}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def quantiles(values: Sequence[float]) -> dict:
    """분포 요약. 값이 없으면 `None`을 적고 0으로 메우지 않는다 (규칙 5)."""
    xs = sorted(float(v) for v in values)
    if not xs:
        return {"n": 0, "median": None, "p25": None, "p75": None,
                "min": None, "max": None, "mean": None}

    def q(frac: float) -> float:
        return round(xs[min(len(xs) - 1, int(frac * (len(xs) - 1) + 0.5))], 4)

    return {"n": len(xs), "median": q(0.5), "p25": q(0.25), "p75": q(0.75),
            "min": round(xs[0], 4), "max": round(xs[-1], 4),
            "mean": round(sum(xs) / len(xs), 4)}


def split_by_lead(rows: Sequence[Mapping[str, Any]], *,
                  threshold: float = LEAD_THRESHOLD_S) -> dict:
    """한 감지기의 줄에서 참경보를 선행 시간으로 가르고 회피율을 낸다.

    참경보 = 공이 있고 경보가 켰고 **발사 뒤**(`pre_launch` 거짓)이며 `remaining_s`가
    있는 줄. 결과가 없는 줄은 **세지 않고 분모에 적는다**(규칙 5).
    """
    true_alarms, missing = [], 0
    for row in rows:
        if not row.get("has_ball") or not row.get("alarmed"):
            continue
        if row.get("pre_launch") or row.get("remaining_s") is None:
            continue
        if "hit" not in row:
            missing += 1
            continue
        true_alarms.append(row)
    early = [r for r in true_alarms if float(r["remaining_s"]) >= threshold]
    late = [r for r in true_alarms if float(r["remaining_s"]) < threshold]

    def bucket(items):
        n = len(items)
        avoided = sum(1 for r in items if not r.get("hit"))
        return {"n": n, "avoid_rate": (None if not n else round(avoided / n, 4)),
                "ci95": wilson(avoided, n)}

    n_true = len(true_alarms)
    return {"threshold_s": float(threshold),
            "n_true_alarms": n_true, "n_without_outcome": missing,
            "lead_s": quantiles([float(r["remaining_s"]) for r in true_alarms]),
            "share_at_or_above": (None if not n_true
                                  else round(len(early) / n_true, 4)),
            "share_ci95": wilson(len(early), n_true),
            "early": bucket(early), "late": bucket(late),
            "note": ("참경보만 본다 (발사 전 경보 = 설익음은 제외). 결과 없는 줄은 "
                     "분모에 적는다")}


def build(records_path, detectors: Sequence[str], *,
          threshold: float = LEAD_THRESHOLD_S) -> dict:
    payload = json.loads(Path(records_path).read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    out = {}
    for detector in detectors:
        mine = [r for r in rows if r.get("detector") == detector]
        out[detector] = split_by_lead(mine, threshold=threshold)
    order_lead = sorted(out, key=lambda d: -(out[d]["share_at_or_above"] or 0.0))
    order_offline = sorted([d for d in out if d in OFFLINE_SHARE],
                           key=lambda d: -OFFLINE_SHARE[d])
    return {"stage": "f3_lead_table", "registered": "D193",
            "records": str(records_path), "threshold_s": float(threshold),
            "per_detector": out,
            "order_by_lead_share": order_lead,
            "order_offline_capture": order_offline,
            "offline_share": OFFLINE_SHARE,
            "lead_share_matches_offline": [d for d in order_lead
                                           if d in OFFLINE_SHARE] == order_offline,
            "note": ("[확실] 새로 돌린 것이 없다 - 관문의 폐루프 기록을 다시 읽었다. "
                     "사람 규칙 정책 아래의 값이다")}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="참경보 선행 시간 표 (D193)")
    parser.add_argument("--records", default=str(PROJECT_ROOT / "reports"
                                                 / "f3_closed_loop_records.json"))
    parser.add_argument("--detectors",
                        default="circuit_gf,circuit_pattern,engineered,"
                                "circuit_shuffled,ttc_integrator")
    parser.add_argument("--threshold", type=float, default=LEAD_THRESHOLD_S)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports"
                                            / "f3_lead_table.json"))
    args = parser.parse_args(argv)
    payload = build(args.records, [d for d in args.detectors.split(",") if d],
                    threshold=args.threshold)
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[lead] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
