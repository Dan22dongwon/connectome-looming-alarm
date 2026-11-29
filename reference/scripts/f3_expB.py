"""실험 B: **필요조건 표** (D271 · 사용자 지시로 '피격 기준 몸 한계'를 쓴다).

두 부분이다.

1. **계산표** - 속도마다 `d_req = v · (몸 한계 + τ_res)`. 몸 한계는 실험 A의
   **피격 기준 몸 한계**(D303·D308: 필요 0.22 m에서 0.58 s · 필요 0.37 m에서 0.54 s)이고
   비움 T90(D309: 0.40 / 0.52 s)을 **같은 표에 병기**한다. `τ_res`는 관측→명령 지연
   `f3_logic.RESPONSE_LAG_S = 0.04 s`다.
2. **실측 두 칸** - 그 속도에서 감지기가 **실제로 경보를 울리는 거리**(= v × 남은 시간)와
   **경보 시 각크기**. 네 헛경보 기준점(D292) 전부를 적고 실현 헛경보를 같이 싣는다.

경보 거리는 등속 비행이므로 남은 시간에서 바로 나오고, 각크기는
`2·atan(R / 거리)`다(R = 0.12 m). **1.7°에 닿는 거리 8.088 m**(D264 d\\*)와 발사 거리를
표의 두 천장으로 같이 적는다 - 그보다 멀리서는 **어느 감지기도** 볼 것이 없다.

필요조건이다 `[확실]`: 이 표는 "시간이 모자라면 못 피한다"만 말한다. 헛경보 비용·방향
정답률·폐루프 결합·넘어짐은 **실험 C**에서 본다 (D271).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as f1  # noqa: E402
from scripts import f3_logic as f3  # noqa: E402
from scripts.f3_detect import at_false_alarm  # noqa: E402

#: 네 헛경보 기준점 (D292).
FA_LEVELS = (0.0, 0.05, 0.10, 0.20)

#: 몸 한계 - 실험 A의 **피격 기준**(D308)과 **비움 T90**(D309, 보수적 동반값).
BODY_LIMIT_S = {0.22: 0.58, 0.37: 0.54}
CLEAR_T90_S = {0.22: 0.40, 0.37: 0.52}

#: 각크기 1.7°에 닿는 거리 - 그보다 멀면 화면에 덩어리가 없다 (D110 · D264).
FIRST_DETECT_DEG = 1.7


def angular_size_deg(distance_m: float) -> float:
    """정면 공의 각크기. 거리 0 이하는 값이 없다."""
    if distance_m <= 0:
        raise ValueError("거리가 0 이하다")
    return math.degrees(2.0 * math.atan(f1.BALL_RADIUS_M / distance_m))


def distance_for_size(size_deg: float) -> float:
    """그 각크기가 되는 거리 (1.7° → 8.088 m)."""
    return f1.BALL_RADIUS_M / math.tan(math.radians(size_deg) / 2.0)


def required_distance_m(speed_m_s: float, limit_s: float,
                        tau_s: float = f3.RESPONSE_LAG_S) -> float:
    """`d_req = v · (몸 한계 + τ_res)` - 이보다 가까이서 경보가 오면 시간이 모자란다."""
    return speed_m_s * (limit_s + tau_s)


def calc_rows(speeds, *, tau_s: float = f3.RESPONSE_LAG_S,
              launch_distance_m: float | None = None) -> list[dict]:
    """계산표. 두 기준(피격 한계 · 비움 T90)을 **같은 줄에** 싣는다."""
    visible = distance_for_size(FIRST_DETECT_DEG)
    rows = []
    for speed in speeds:
        for need, limit in sorted(BODY_LIMIT_S.items()):
            d_req = required_distance_m(speed, limit, tau_s)
            d_t90 = required_distance_m(speed, CLEAR_T90_S[need], tau_s)
            row = {
                "speed_m_s": float(speed),
                "required_displacement_m": need,
                "body_limit_s": limit,
                "clear_t90_s": CLEAR_T90_S[need],
                "tau_res_s": tau_s,
                "d_req_m": round(d_req, 3),
                "d_req_t90_m": round(d_t90, 3),
                "size_at_d_req_deg": round(angular_size_deg(d_req), 3),
                "visible_distance_m": round(visible, 3),
                "within_visible": bool(d_req <= visible),
                "basis": "[확실] D308 피격 기준 몸 한계 · D309 비움 T90 · "
                         "f3_logic.RESPONSE_LAG_S",
            }
            if launch_distance_m is not None:
                row["launch_distance_m"] = float(launch_distance_m)
                row["within_launch"] = bool(d_req <= float(launch_distance_m))
            rows.append(row)
    return rows


def measured_rows(detect_report: dict, *, levels=FA_LEVELS,
                  launch_distance_m: float | None = None) -> list[dict]:
    """감지기별·기준점별 실측: 경보 거리(= v × 남은 시간)와 경보 시 각크기.

    기준점에 **도달하지 못하면** `reached: False`로 적고 빈 칸을 만들지 않는다 (규칙 5).
    """
    rows = []
    for sweep in detect_report.get("sweeps") or []:
        speed = float(sweep["speed_m_s"])
        for level in levels:
            point = at_false_alarm(sweep.get("curve") or [], float(level))
            row = {"speed_m_s": speed, "detector": sweep["detector"],
                   "fa_level": float(level)}
            if point is None:
                row.update({"reached": False, "note": "[확실] 그 천장에 도달할 수 없다"})
                rows.append(row)
                continue
            remaining = point.get("remaining_median_s")
            row.update({
                "reached": True,
                "threshold": point["threshold"],
                "realized_fa": point["fa_rate"],
                "alarm_rate": point["alarm_rate"],
                "remaining_median_s": remaining,
                "fraction_ge_needed": point.get("fraction_ge_needed"),
            })
            if remaining is not None and remaining > 0:
                distance = speed * float(remaining)
                row["alarm_distance_m"] = round(distance, 3)
                row["size_at_alarm_deg"] = round(angular_size_deg(distance), 3)
                if launch_distance_m is not None:
                    row["at_launch"] = bool(distance >= float(launch_distance_m) - 1e-9)
            else:
                row["alarm_distance_m"] = None
                row["size_at_alarm_deg"] = None
            rows.append(row)
    return rows


def verdicts(calc, measured) -> list[dict]:
    """실측 경보 거리가 `d_req`를 넘는가 - 속도·감지기·기준점·조준 조건마다."""
    by_speed = {}
    for row in calc:
        by_speed.setdefault(row["speed_m_s"], []).append(row)
    out = []
    for row in measured:
        if not row.get("reached") or row.get("alarm_distance_m") is None:
            continue
        for need_row in by_speed.get(row["speed_m_s"], []):
            out.append({
                "speed_m_s": row["speed_m_s"],
                "detector": row["detector"],
                "fa_level": row["fa_level"],
                "required_displacement_m": need_row["required_displacement_m"],
                "alarm_distance_m": row["alarm_distance_m"],
                "d_req_m": need_row["d_req_m"],
                "margin_m": round(row["alarm_distance_m"] - need_row["d_req_m"], 3),
                "time_enough": bool(row["alarm_distance_m"] >= need_row["d_req_m"]),
            })
    return out


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="실험 B 필요조건 표 (D271)")
    parser.add_argument("--detect-reports", dest="reports", required=True,
                        help="속도별 f3_detect 보고 (쉼표)")
    parser.add_argument("--speeds", default="5,7,10,12")
    parser.add_argument("--launch-distance", dest="launch", type=float, default=7.4)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_expB.json"))
    args = parser.parse_args(argv)

    speeds = [float(s) for s in args.speeds.split(",") if s.strip()]
    measured, sources = [], []
    for path in (p.strip() for p in args.reports.split(",") if p.strip()):
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        measured += measured_rows(report, launch_distance_m=args.launch)
        sources.append({"path": path, "capture_dir": report.get("capture_dir"),
                        "fa_levels": report.get("fa_levels")})
    seen = sorted({row["speed_m_s"] for row in measured})
    missing = [s for s in speeds if s not in seen]
    if missing:
        raise SystemExit(f"실측이 없는 속도가 있다: {missing} - 빈 칸을 만들지 않는다")
    calc = calc_rows(speeds, launch_distance_m=args.launch)
    out = {
        "stage": "f3_expB",
        "registered": "D271 · D303 · D308 · D309",
        "speeds_m_s": speeds,
        "launch_distance_m": args.launch,
        "tau_res_s": f3.RESPONSE_LAG_S,
        "body_limit_s": BODY_LIMIT_S,
        "clear_t90_s": CLEAR_T90_S,
        "ball_radius_m": f1.BALL_RADIUS_M,
        "visible_distance_m": round(distance_for_size(FIRST_DETECT_DEG), 3),
        "calc_rows": calc,
        "measured_rows": measured,
        "verdicts": verdicts(calc, measured),
        "sources": sources,
        "note": "[확실] 필요조건 표다. 학습 없음. 경보 거리는 등속 비행에서 "
                "v × 남은 시간이고 각크기는 2·atan(R/거리)다. 헛경보 비용·방향 "
                "정답률·폐루프 결합은 실험 C에서 본다 (D271)",
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"[expB] 계산 {len(calc)}줄 · 실측 {len(measured)}줄 → {args.out}")
    for row in calc:
        print(f"  {row['speed_m_s']:>4.0f} m/s · 필요 {row['required_displacement_m']} m: "
              f"d_req {row['d_req_m']:.2f} m (각크기 {row['size_at_d_req_deg']:.2f}°) "
              f"· T90 기준 {row['d_req_t90_m']:.2f} m "
              f"· 볼 수 있는 거리 안? {'예' if row['within_visible'] else '아니오'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
