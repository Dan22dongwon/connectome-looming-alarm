"""캡처 여러 폴더를 **하나의 manifest로 합친다** (D275).

왜 `[확실]`: 경보 임계는 **감지기마다 하나**여야 한다. 거리별로 맞추면 감지기가 발사
거리(= 여유 층)를 미리 아는 셈이고 층 비교가 깨진다. 그래서 네 거리 캡처를 합쳐 임계를
한 번 적합하고, 거리별 임계는 **진단으로만** 따로 낸다.

클립 파일은 **움직이지 않는다** - 합친 manifest가 원래 경로를 가리킨다. 클립 이름은
폴더마다 겹치므로(`still_10ms_ep0_env000`이 네 폴더에 다 있다) 꼬리표를 붙인다.

    python scripts/f3_pool_capture.py --speed 10 \
        --dirs data/derived/f3_capture_v5_d4p4,...  --out data/derived/f3_capture_v5_pooled
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: manifest 수준에서 **같아야** 하는 값 (다르면 합치지 않는다).
#: `window_steps`는 넣지 않는다 - 창 = pre + flight + post이고 flight가 거리에 따라
#: 달라지므로(4.4 m 37 · 5.4 m 42 · 6.4 m 47 · 7.4 m 52) **거리마다 다른 것이 맞다**.
MUST_MATCH = ("fps", "speed_m_s", "pre_steps", "post_steps")


def tag_for(manifest: dict, fallback: str) -> str:
    """폴더를 가르는 꼬리표. 거리를 쓴다 (4.4 → `d4p4`)."""
    distance = manifest.get("distance_m")
    if distance is None:
        return fallback
    return "d" + f"{float(distance):.1f}".replace(".", "p")


def pool_manifests(manifests, tags=None) -> dict:
    """manifest 목록을 하나로 합친다. 클립 이름에 꼬리표를 붙여 겹침을 없앤다."""
    rows = list(manifests)
    if not rows:
        raise ValueError("합칠 manifest가 없다")
    tags = list(tags) if tags is not None else [tag_for(m, str(i))
                                                for i, m in enumerate(rows)]
    if len(tags) != len(rows):
        raise ValueError("꼬리표 수가 manifest 수와 다르다")
    if len(set(tags)) != len(tags):
        raise ValueError(f"꼬리표가 겹친다: {tags}")
    first = rows[0]
    for key in MUST_MATCH:
        values = {json.dumps(m.get(key), sort_keys=True) for m in rows}
        if len(values) != 1:
            raise ValueError(f"{key}가 폴더마다 다르다: {values} - 합치지 않는다")
    clips, per_source = [], []
    for manifest, tag in zip(rows, tags):
        got = list(manifest.get("clips") or [])
        if not got:
            raise ValueError(f"{tag}: 클립이 없다")
        for clip in got:
            merged = dict(clip)
            merged["clip_id"] = f"{tag}_{clip['clip_id']}"
            merged["source_tag"] = tag
            merged["distance_m"] = manifest.get("distance_m")
            clips.append(merged)
        per_source.append({"tag": tag, "distance_m": manifest.get("distance_m"),
                           "n_clips": len(got),
                           "window_steps": manifest.get("window_steps"),
                           "n_ball": sum(1 for c in got if c.get("has_ball"))})
    if len({c["clip_id"] for c in clips}) != len(clips):
        raise ValueError("합친 뒤에도 클립 이름이 겹친다")
    pooled = {key: first.get(key) for key in MUST_MATCH}
    pooled["window_steps"] = max(int(m.get("window_steps") or 0) for m in rows)
    pooled.update({
        "stage": "f3_capture_pooled",
        "clips": clips,
        "n_clips": len(clips),
        "coupling": first.get("coupling"),
        "lead_aim": first.get("lead_aim"),
        "distance_m": None,          # 섞여 있다 - 칸마다 적는다
        "distances_m": [row["distance_m"] for row in per_source],
        "window_steps_per_source": [row["window_steps"] for row in per_source],
        "sources": per_source,
        "note": "[확실] 거리 여러 곳의 캡처를 합친 manifest다. 도착 시각·상한은 클립마다 "
                "`pre_steps`·`flight_steps`에서 나오므로 거리가 섞여도 바르게 계산된다. "
                "경보 임계를 **감지기당 하나**로 적합하기 위한 것이다 (D275)",
    })
    return pooled


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="캡처 manifest 합치기 (D275)")
    parser.add_argument("--dirs", required=True, help="캡처 폴더 (쉼표)")
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--out", required=True, help="합친 manifest를 둘 폴더")
    args = parser.parse_args(argv)

    name = f"manifest_{args.speed:.0f}ms.json"
    paths = [Path(p.strip()) for p in args.dirs.split(",") if p.strip()]
    manifests = []
    for folder in paths:
        path = folder if folder.name.endswith(".json") else folder / name
        if not path.is_file():
            raise SystemExit(f"manifest가 없다: {path}")
        manifests.append(json.loads(path.read_text(encoding="utf-8")))
    pooled = pool_manifests(manifests)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(json.dumps(pooled, ensure_ascii=False), encoding="utf-8")
    counts = " · ".join(f"{row['tag']} {row['n_clips']}편(공 {row['n_ball']})"
                        for row in pooled["sources"])
    print(f"[pool] {len(manifests)}폴더 → {pooled['n_clips']}편: {counts}"
          f" → {out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
