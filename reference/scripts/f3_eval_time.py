#!/usr/bin/env python3
"""폐루프 평가 시간 환산 — **카메라 입력 4종** 기준 (D118의 3종 표기 정정).

왜 다시 계산하는가 `[확실]`: `f3_circuit_cost.json`의 환산은 **회로를 돌리는 입력 3종**
(②DN 패턴 · ③섞은 회로 · ⑥GF 단독)만 셌다. 폐루프 평가 대상은 **카메라 입력 4종**이고
④공학식도 **인코더 비용**을 낸다(회로는 없다). 또 회로 입력도 인코더를 함께 돌린다.

측정값(`results/f3_design/f3_circuit_cost.json`)만 쓰고 아무것도 다시 돌리지 않는다.
환산은 **직렬 1환경 기준**이므로 `[추정]`이다 - 환경을 병렬로 돌려도 Brian2는 단일
프로세스라 회로 시간은 그대로 들어간다.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COST = PROJECT_ROOT / "results" / "f3_design" / "f3_circuit_cost.json"

#: 폐루프 평가 대상: 카메라를 쓰는 입력 4종. 회로를 돌리는 것은 그 중 3종이다 (D151 4번)
CAMERA_INPUTS = (
    ("circuit_pattern", "② DN 집단 패턴", True),
    ("circuit_gf", "⑥ GF 단독", True),
    ("circuit_shuffled", "③ 섞은 회로", True),
    ("engineered", "④ 공학식", False),
)
#: 감지기가 없어 카메라 경로를 아예 쓰지 않는 입력 (시간에 들어가지 않는다)
NO_CAMERA_INPUTS = ("oracle", "constant")


def episodes_per_input(projection: dict) -> int:
    return int(projection["seeds"]) * int(projection["conditions"]) * int(projection["episodes_per_cell"])


def recompute(cost: dict, graph_version: str = "v0.3.0") -> dict:
    """측정된 프레임 비용에서 입력별·전체 폐루프 평가 시간을 낸다."""
    rows = [row for row in cost["rows"] if row["graph_version"] == graph_version]
    if len(rows) != 1:
        raise SystemExit(f"그래프 {graph_version} 행이 {len(rows)}개다")
    measured = rows[0]
    projection = cost["projection"]
    steps = int(projection["episode_steps"])
    episodes = episodes_per_input(projection)

    frames_per_clip = int(measured["frames_per_clip"])
    encode_ms_per_frame = measured["encode_s_per_clip"] / frames_per_clip * 1000.0
    circuit_ms_per_frame = measured["circuit_ms_per_frame"]

    per_input = []
    for signal, label, uses_circuit in CAMERA_INPUTS:
        ms_per_frame = encode_ms_per_frame + (circuit_ms_per_frame if uses_circuit else 0.0)
        hours = ms_per_frame * steps * episodes / 1000.0 / 3600.0
        per_input.append({"signal": signal, "label": label, "uses_circuit": uses_circuit,
                          "ms_per_frame": round(ms_per_frame, 4),
                          "episode_s": round(ms_per_frame * steps / 1000.0, 4),
                          "episodes": episodes, "hours": round(hours, 3)})
    total = round(sum(row["hours"] for row in per_input), 3)
    circuit_only = round(sum(row["hours"] for row in per_input if row["uses_circuit"]), 3)
    return {
        "stage": "f3_eval_time",
        "graph_version": graph_version,
        "source": "results/f3_design/f3_circuit_cost.json",
        "measured": {"encode_ms_per_frame": round(encode_ms_per_frame, 4),
                     "circuit_ms_per_frame": circuit_ms_per_frame,
                     "frames_per_clip": frames_per_clip},
        "projection": {"episode_steps": steps, "episodes_per_input": episodes,
                       "seeds": projection["seeds"], "conditions": projection["conditions"],
                       "episodes_per_cell": projection["episodes_per_cell"]},
        "camera_inputs": len(CAMERA_INPUTS),
        "circuit_inputs": sum(1 for _, _, uses in CAMERA_INPUTS if uses),
        "no_camera_inputs": list(NO_CAMERA_INPUTS),
        "per_input": per_input,
        "closed_loop_hours_camera_4": total,
        "closed_loop_hours_circuit_3": circuit_only,
        "superseded": {"value_hours": measured["closed_loop_eval_hours"],
                       "why": "회로 입력 3종만 셌고 인코더 비용을 빼놓았다 (D118)"},
        "note": "[추정] 직렬 1환경 기준 환산. 물리·렌더 시간은 포함하지 않는다",
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/f3_eval_time.json")
    parser.add_argument("--graph-version", default="v0.3.0")
    args = parser.parse_args()

    payload = recompute(json.loads(COST.read_text(encoding="utf-8")), args.graph_version)
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for row in payload["per_input"]:
        print(f"  {row['label']:14s} {row['ms_per_frame']:7.3f} ms/프레임"
              f" · 에피소드 {row['episode_s']:.3f} s · {row['hours']:.2f} 시간")
    print(f"카메라 입력 4종 합계 **{payload['closed_loop_hours_camera_4']:.2f} 시간**"
          f" (회로 3종만 {payload['closed_loop_hours_circuit_3']:.2f} 시간,"
          f" 이전 표기 {payload['superseded']['value_hours']} 시간)")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
