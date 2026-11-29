"""D336: 녹화한 장면의 **0.25배속 판**을 만든다 (같은 프레임을 1/4 fps로 다시 묶는다).

왜 다시 묶는가 `[확실]`: 프레임을 더 만들지 않는다 - **같은 프레임**을 느린 fps로 쓸
뿐이라 없는 장면을 지어내지 않는다(규칙 6). D243의 제어기 영상과 같은 방식이다.

    python scripts/d336_slowmo.py --dir reports/video/f3_v2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SLOW = 4.0          # 0.25배속


def source_fps(path: Path) -> float:
    """원본 fps (ffprobe). 못 읽으면 25로 본다 - 값은 보고에 적는다."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True).stdout.strip()
        num, _, den = out.partition("/")
        return float(num) / float(den or 1)
    except Exception:                                   # noqa: BLE001
        return 25.0


def slow_one(path: Path) -> dict:
    out = path.with_name(path.stem + "_0p25x.mp4")
    fps = source_fps(path)
    if out.is_file():
        return {"source": path.name, "slow": out.name, "status": "이미 있다",
                "source_fps": fps, "slow_fps": round(fps / SLOW, 3)}
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
         "-filter:v", f"setpts={SLOW}*PTS", "-r", f"{fps / SLOW:.4f}",
         "-an", str(out)], capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        return {"source": path.name, "slow": None, "status": "실패",
                "error": result.stderr.strip()[-200:]}
    return {"source": path.name, "slow": out.name, "status": "만들었다",
            "source_fps": fps, "slow_fps": round(fps / SLOW, 3),
            "bytes": out.stat().st_size}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="0.25배속 판 만들기")
    parser.add_argument("--dir", default="reports/video/f3_v2")
    args = parser.parse_args(argv)
    root = PROJECT_ROOT / args.dir
    if not root.is_dir():
        print(f"[0.25x] 폴더가 없다: {root}")
        return 1
    rows = [slow_one(p) for p in sorted(root.rglob("*.mp4"))
            if not p.stem.endswith("_0p25x")]
    made = [r for r in rows if r["status"] == "만들었다"]
    failed = [r for r in rows if r["status"] == "실패"]
    print(f"[0.25x] 원본 {len(rows)}편 · 새로 만든 것 {len(made)} · 실패 {len(failed)}")
    for row in failed:
        print("  실패:", row["source"], row.get("error", "")[:120])
    (root / "slowmo.json").write_text(
        json.dumps({"stage": "d336_slowmo", "rule": "같은 프레임을 1/4 fps로 다시 묶는다",
                    "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
