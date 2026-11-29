#!/usr/bin/env python3
"""그림 ⑮(④ 대 ⑥)의 짝 셈과 장면 선택 (D370 사전 등록의 집행).

세는 것 `[확실]`: 08 묶음의 **5.4 m**와 **7.4 m** 실행에서 `engineered`(④)와
`circuit_gf`(⑥)가 **같은 공**(같은 `env_id`·`plan_index`)을 받은 짝을 모아 결과 조합
넷을 센다. 영상이 있는 짝은 따로 센다 - 녹화는 앞 두 환경만 했다(D337).

고르는 것 `[확실: D370 규칙]`: 각 거리에서 **결과가 다른 짝**을 (환경, 계획) 순서로
**첫 번째**. 그런 짝이 없으면 그 거리의 **첫 짝**을 쓰고 그 사실을 적는다.

쓰기: `python scripts/d370_engineered_pairs.py` (그다음 `make results`)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f3_d370_engineered_pairs.json"
PAIR = ("circuit_gf", "engineered")
RUNS = {"5.4": "near_d5p4", "7.4": "far_d7p4"}


def load(label: str) -> tuple[dict, list[dict]]:
    run = json.loads((REPORTS / f"f3_d336_video_{label}.json").read_text(encoding="utf-8"))
    rows = json.loads((REPORTS / f"f3_d336_video_records_{label}.json")
                      .read_text(encoding="utf-8"))["rows"]
    return run, rows


def match(rows: list[dict], detector: str, env_id, bearing) -> dict | None:
    """감지기·환경·방위로 기록 줄을 찾는다. 모호하면 버린다 (규칙 5)."""
    best = None
    for row in rows:
        if (row["detector"] != detector or row.get("env_id") != env_id
                or row.get("bearing_deg") is None or bearing is None
                or abs(float(row["bearing_deg"]) - float(bearing)) >= 1e-3):
            continue
        if best is not None and best["plan_index"] != row["plan_index"]:
            return None
        best = row
    return best


def scenes(run: dict, rows: list[dict]) -> dict[tuple, dict]:
    out: dict[tuple, dict] = defaultdict(dict)
    for recording in run["recordings"]:
        if recording["detector"] not in PAIR:
            continue
        for written in recording["written"]:
            name = Path(written["file"]).name
            if name.endswith("_0p25x.mp4"):
                continue
            timeline = json.loads((PROJECT_ROOT / written["timeline"]).read_text(encoding="utf-8"))
            episode = timeline.get("episode", {})
            record = match(rows, recording["detector"], written.get("env_id"),
                           episode.get("bearing_deg"))
            if record is None:
                continue
            out[(written.get("env_id"), record["plan_index"])][recording["detector"]] = {
                "file": name, "hit": episode.get("hit"),
                "bearing_deg": episode.get("bearing_deg"),
            }
    return out


def main() -> int:
    payload = {"stage": "fig15_engineered_pairs", "registered": "D370", "pair": list(PAIR),
               "distances": {}}
    for distance, label in RUNS.items():
        run, rows = load(label)
        shared: dict[tuple, dict] = defaultdict(dict)
        for row in rows:
            if row.get("has_ball") and row["detector"] in PAIR:
                shared[(row["env_id"], row["plan_index"])][row["detector"]] = bool(row["hit"])
        both = {ball: pair for ball, pair in shared.items() if len(pair) == 2}

        def count(gf_hit: bool, eng_hit: bool) -> int:
            return sum(1 for p in both.values()
                       if p[PAIR[0]] is gf_hit and p[PAIR[1]] is eng_hit)

        recorded = {ball: pair for ball, pair in scenes(run, rows).items() if len(pair) == 2}
        differing = sorted(ball for ball, pair in recorded.items()
                           if bool(pair[PAIR[0]]["hit"]) is not bool(pair[PAIR[1]]["hit"]))
        chosen_ball = differing[0] if differing else (sorted(recorded)[0] if recorded else None)
        payload["distances"][distance] = {
            "run": label,
            "shared_balls": len(both),
            "gf_avoided_engineered_hit": count(False, True),
            "gf_hit_engineered_avoided": count(True, False),
            "both_avoided": count(False, False),
            "both_hit": count(True, True),
            "recorded_pairs": len(recorded),
            "recorded_pairs_differing": len(differing),
            "chosen_ball": list(chosen_ball) if chosen_ball else None,
            "chosen_rule": ("결과가 다른 짝의 (환경, 계획) 첫 번째" if differing
                            else "결과가 다른 짝이 없어 **첫 짝**(결과가 같다)"),
            "chosen": {det: recorded[chosen_ball][det] for det in PAIR} if chosen_ball else None,
        }
    payload["note"] = ("[확실] D370 규칙의 집행. 폐루프 기록에서 **같은 공**을 두 감지기가 "
                       "모두 본 짝만 센다. ⑥ 대 ④의 칸은 전부 `[불확실]`이다(캡처 실현 "
                       "헛경보 차 0.043 > 0.03, D331) - 장면은 예시이며 판정이 아니다.")
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for distance, info in payload["distances"].items():
        print(f"[d370] {distance} m: 같은 공 {info['shared_balls']} · ⑥피함·④맞음 "
              f"{info['gf_avoided_engineered_hit']} · ⑥맞음·④피함 {info['gf_hit_engineered_avoided']} "
              f"· 둘다피함 {info['both_avoided']} · 둘다맞음 {info['both_hit']} | "
              f"영상 짝 {info['recorded_pairs']}(결과 다름 {info['recorded_pairs_differing']}) "
              f"-> 고른 공 {info['chosen_ball']} ({info['chosen_rule']})")
        if info["chosen"]:
            for det, scene in info["chosen"].items():
                print(f"        {det:12s} {scene['file']:46s} hit={scene['hit']} "
                      f"bearing={scene['bearing_deg']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
