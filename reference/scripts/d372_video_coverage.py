#!/usr/bin/env python3
"""영상 덮임: 비교 대상마다 녹화된 영상이 몇 편인지, 없으면 왜 없는지 (D372).

왜 있는가 `[확실]`: 보충자료의 영상 목록 표에 쓰는 숫자도 **색인표를 거쳐야 한다**
(규칙 6). 사람이 세어 적으면 녹화 상태가 바뀔 때 조용히 어긋난다.

세는 것 `[확실]`: `media` 브랜치의 **원본 mp4**(0.25배속 판 제외)를 섹션·감지기별로
센다. 감지기는 파일 이름 앞부분으로 가른다 - 녹화 스크립트가 그 이름을 붙인다.

없는 대상은 **이유와 함께** 적는다 `[확실]`: 전역 섞기 s1·s2·s4와 반구 보존 s2·s3는
**녹화 대상이 아니었다**(D336 5번이 고른 조건은 s3·s5뿐이다), 1차의 ②·③·⑦은
**짝 녹화를 하지 않았다**(D179는 칸별 한두 편만 골랐다). **재녹화하지 않는다.**

쓰기: `python scripts/d372_video_coverage.py` (그다음 `make results`)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "reports" / "f3_video_coverage.json"
#: 파일 이름 앞부분 → 비교 대상 (순서가 중요하다: 긴 것부터)
DETECTOR = [
    ("circuit_shuffled_gf_s1", "global shuffle GF s1"),
    ("circuit_shuffled_gf_s2", "global shuffle GF s2"),
    ("circuit_shuffled_gf_s3", "global shuffle GF s3"),
    ("circuit_shuffled_gf_s4", "global shuffle GF s4"),
    ("circuit_shuffled_gf_s5", "global shuffle GF s5"),
    ("circuit_hemi_gf", "hemisphere-preserving GF"),
    ("circuit_gf", "(6) GF readout"),
    ("circuit_pattern", "(2) DN population"),
    ("circuit_shuffled", "(3) shuffled circuit"),
    ("engineered", "(4) engineered"),
    ("ttc", "(7) TTC integrator"),
    ("oracle", "(1) oracle"),
    ("none", "(5) lower bound"),
]
#: 영상이 없는 대상과 그 이유 (재녹화하지 않는다)
NO_VIDEO = {
    "global shuffle GF s1": "not a recording condition: D336 rule 5 recorded s3 and s5 only",
    "global shuffle GF s2": "not a recording condition: D336 rule 5 recorded s3 and s5 only",
    "global shuffle GF s4": "not a recording condition: D336 rule 5 recorded s3 and s5 only",
    "hemisphere-preserving GF": "not a recording condition: the second-study recordings cover "
                                "the intact wiring, two global shuffles and the engineered detector",
}


def main() -> int:
    listing = subprocess.run(["git", "-C", str(PROJECT_ROOT), "ls-tree", "-r", "--name-only", "media"],
                             capture_output=True, text=True, check=True).stdout.splitlines()
    per_section: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path in listing:
        if not path.startswith("media/") or not path.endswith(".mp4") or "_0p25x" in path:
            continue
        parts = path.split("/")
        section, name = parts[1], parts[-1]
        label = next((lab for prefix, lab in DETECTOR if name.startswith(prefix)), "(other)")
        per_section[section][label] += 1
    totals: dict[str, int] = defaultdict(int)
    for counts in per_section.values():
        for label, n in counts.items():
            totals[label] += n
    payload = {
        "stage": "video_coverage",
        "registered": "D336·D337·D341(녹화) · D372(이 표)",
        "sections": {s: dict(sorted(c.items())) for s, c in sorted(per_section.items())},
        "totals": dict(sorted(totals.items())),
        "section_totals": {s: sum(c.values()) for s, c in sorted(per_section.items())},
        "no_video": NO_VIDEO,
        "note": ("[확실] `media` 브랜치의 원본 mp4만 센다(0.25배속 판 제외). 영상이 없는 "
                 "대상은 **재녹화하지 않고** 이유를 적는다(규칙 5)."),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[d372] 섹션 {len(per_section)}개 · 영상 {sum(totals.values())}편 -> reports/{OUT.name}")
    for label, n in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"    {label:28s} {n:3d}편")
    for label, why in NO_VIDEO.items():
        print(f"    {label:28s}   0편 — {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
