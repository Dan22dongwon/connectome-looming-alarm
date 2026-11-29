"""50 fps 확인 실험용 **dev 분할만** 다시 렌더한다 (D51).

- 원본 60 fps 자극(`stimuli/`)과 **잠긴 test manifest는 건드리지 않는다**. 새 설정
  `configs/E0_stimuli_50fps.yaml`이 `stimuli_50fps/`·`oracle_50fps/`로 따로 쓴다.
- **dev 클립만 렌더한다.** 분할 기록은 60 fps와 같은 결정적 분할을 그대로 쓰므로
  val·test 클립은 **만들지도 열지도 않는다**(규칙 11).

    python scripts/render_dev_50fps.py            # 렌더
    python scripts/render_dev_50fps.py --plan     # 몇 개인지만 센다
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG = PROJECT_ROOT / "configs" / "E0_stimuli_50fps.yaml"
SPLIT = "dev"


def main(argv=None) -> int:
    from src.stimuli import generate as gen
    from src.stimuli.split import build_split, write_split

    parser = argparse.ArgumentParser(description="dev 분할 50 fps 재렌더")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    config = gen.load_config(CONFIG)
    clips_dir = PROJECT_ROOT / config["output"]["clips_dir"]
    oracle_dir = PROJECT_ROOT / config["output"]["oracle_dir"]
    if clips_dir.name == "stimuli":
        raise SystemExit("원본 자극 폴더를 가리키고 있다 - 설정을 확인하라")

    clips = gen.plan_clips(config)
    record = build_split(clips, config)
    dev_ids = {cid for cid, s in record["clip_split"].items() if s == SPLIT}
    todo = [c for c in clips if c.clip_id in dev_ids]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[render50] dev {len(todo)}클립 / 전체 {len(clips)} | fps {config['camera']['fps']} "
          f"-> {clips_dir}")
    if args.plan:
        return 0

    write_split(record, clips_dir)          # 분할 기록(60 fps와 동일한 결정적 분할)
    started = time.monotonic()
    written = 0
    for index, spec in enumerate(todo, 1):
        rendered = gen.render_clip(spec, config)
        gen.write_clip(spec, rendered, clips_dir / SPLIT, oracle_dir / SPLIT, fmt="npz")
        written += 1
        if index % 50 == 0:
            print(f"  {index}/{len(todo)}  {time.monotonic() - started:.0f}s", flush=True)
    elapsed = time.monotonic() - started
    summary = {
        "config": str(CONFIG.relative_to(PROJECT_ROOT)),
        "fps": config["camera"]["fps"],
        "split": SPLIT,
        "n_clips": written,
        "frames_per_clip": max(2, round(float(config["clip"]["duration_s"]) * config["camera"]["fps"])),
        "clips_dir": str(clips_dir.relative_to(PROJECT_ROOT)),
        "runtime_s": elapsed,
        "note": "[확실] dev만 렌더했다. 60 fps 자극과 잠긴 test manifest는 그대로다.",
    }
    (PROJECT_ROOT / "reports" / "render_dev_50fps.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[render50] {written}클립 {elapsed:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
