#!/usr/bin/env python3
"""그림 ⑭의 짝 셈 - 같은 공을 ⑥과 섞기 s3가 모두 본 경우의 결과 조합 (D369).

왜 스크립트인가 `[확실]`: 본문에 쓰는 숫자는 **색인표를 거쳐야 한다**(규칙 6). 그림
스크립트는 `results/`만 읽고 아무것도 만들지 않으므로(시험이 지킨다), 세는 일은 여기서
하고 `reports/`에 적는다. `collect_results.py`가 그 파일을 `results/`로 모은다.

세는 것 `[확실]`: 08 묶음 배선 실행(6.4 m)의 **폐루프 에피소드 기록**에서 공이 있는
에피소드만 보고, **(환경 번호, 계획 번호)**가 같은 공을 두 감지기가 모두 본 짝을 모아
네 조합(둘 다 피함 / ⑥만 피함 / s3만 피함 / 둘 다 맞음)을 센다. 녹화는 앞 두 환경만
했으므로(D337) **영상이 있는 짝**은 따로 센다.

쓰기: `python scripts/d369_pair_counts.py` (그다음 `make results`)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN = PROJECT_ROOT / "reports" / "f3_d336_video_wiring_d6p4.json"
RECORDS = PROJECT_ROOT / "reports" / "f3_d336_video_records_wiring_d6p4.json"
OUT = PROJECT_ROOT / "reports" / "f3_d336_video_pair_counts.json"
PAIR = ("circuit_gf", "circuit_shuffled_gf_s3")


def video_pairs(run: dict, rows: list[dict]) -> tuple[int, int]:
    """영상이 있는 짝의 두 방향 수. 장면 ↔ 기록은 감지기·환경·방위로 맞춘다."""
    scenes: dict[tuple, dict] = defaultdict(dict)
    for recording in run["recordings"]:
        if recording["detector"] not in PAIR:
            continue
        for written in recording["written"]:
            name = Path(written["file"]).name
            if name.endswith("_0p25x.mp4"):
                continue
            timeline = json.loads((PROJECT_ROOT / written["timeline"]).read_text(encoding="utf-8"))
            bearing = timeline.get("episode", {}).get("bearing_deg")
            match, ambiguous = None, False
            for row in rows:
                if (row["detector"] != recording["detector"]
                        or row.get("env_id") != written.get("env_id")
                        or row.get("bearing_deg") is None or bearing is None
                        or abs(float(row["bearing_deg"]) - float(bearing)) >= 1e-3):
                    continue
                if match is not None and match["plan_index"] != row["plan_index"]:
                    ambiguous = True
                match = row
            if match is None or ambiguous:
                continue                      # 모호하면 세지 않는다 (규칙 5)
            scenes[(written.get("env_id"), match["plan_index"])][recording["detector"]] = \
                timeline.get("episode", {}).get("hit")
    forward = sum(1 for p in scenes.values()
                  if len(p) == 2 and p[PAIR[0]] is False and p[PAIR[1]] is True)
    reverse = sum(1 for p in scenes.values()
                  if len(p) == 2 and p[PAIR[0]] is True and p[PAIR[1]] is False)
    return forward, reverse


def main() -> int:
    run = json.loads(RUN.read_text(encoding="utf-8"))
    rows = json.loads(RECORDS.read_text(encoding="utf-8"))["rows"]
    shared: dict[tuple, dict] = defaultdict(dict)
    for row in rows:
        if row.get("has_ball") and row["detector"] in PAIR:
            shared[(row["env_id"], row["plan_index"])][row["detector"]] = bool(row["hit"])
    both = {ball: pair for ball, pair in shared.items() if len(pair) == 2}

    def count(intact_hit: bool, shuffled_hit: bool) -> int:
        return sum(1 for pair in both.values()
                   if pair[PAIR[0]] is intact_hit and pair[PAIR[1]] is shuffled_hit)

    forward, reverse = video_pairs(run, rows)
    payload = {
        "stage": "fig14_pair_counts",
        "registered": "D336 5번(녹화) · D369(그림 ⑭)",
        "distance_m": 6.4,
        "pair": list(PAIR),
        "shared_balls": len(both),
        "intact_avoided_shuffled_hit": count(False, True),
        "intact_hit_shuffled_avoided": count(True, False),
        "both_avoided": count(False, False),
        "both_hit": count(True, True),
        "video_pairs_intact_avoided_shuffled_hit": forward,
        "video_pairs_intact_hit_shuffled_avoided": reverse,
        "note": ("[확실] 폐루프 기록에서 **같은 공**(환경·계획 번호)을 두 감지기가 모두 "
                 "본 짝만 센다. 녹화는 앞 두 환경만 했으므로(D337) 영상이 있는 짝은 "
                 "훨씬 적다. 예시이며 판정이 아니다 - 판정은 3.7.6의 칸 평균이다."),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[d369] 같은 공 {payload['shared_balls']}개 · ⑥ 피함·s3 맞음 "
          f"{payload['intact_avoided_shuffled_hit']} · 반대 {payload['intact_hit_shuffled_avoided']} "
          f"· 둘 다 피함 {payload['both_avoided']} · 둘 다 맞음 {payload['both_hit']} "
          f"| 영상 있는 짝 {forward} 대 {reverse} -> reports/{OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
