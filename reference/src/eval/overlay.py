"""경로 B 결과를 클립 위에 겹쳐 그린 영상을 만든다 (사람 확인용).

`src/eval/` 안에 두는 이유: 정답(충돌 시각)을 참고 표시로 그리기 때문이다
(CLAUDE.md 규칙 3). 탐지 자체는 `pipeline.run_clip`이 정답 없이 끝낸 뒤다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.circuit.pipeline import run_clip
from src.encoder.features import CameraIntrinsics
from src.eval.e0 import PROJECT_ROOT, load_frames, load_oracle, pilot_settings
from src.stimuli import generate as gen
from src.viz.overlay import overlay_frames, write_overlay_mp4


def render_overlay(
    clip_id: str,
    *,
    split: str = "dev",
    config_path: Path | str = PROJECT_ROOT / "configs" / "E0_stimuli.yaml",
    derived_dir: Path | str = PROJECT_ROOT / "data" / "derived" / "v0.2.0",
    out_dir: Path | str = PROJECT_ROOT / "reports" / "overlay",
    seed: int | None = None,
    dt_ms: float = 0.1,
    playback_fps: float = 20.0,
    show_oracle: bool = True,
) -> dict[str, Any]:
    config = gen.load_config(config_path)
    camera = CameraIntrinsics.from_config(config["camera"])
    derived = Path(derived_dir)
    neurons = pd.read_parquet(derived / "neurons.parquet")
    edges = pd.read_parquet(derived / "edges.parquet")
    clips_dir = PROJECT_ROOT / config["output"]["clips_dir"]
    oracle_dir = PROJECT_ROOT / config["output"]["oracle_dir"]

    pilot = pilot_settings()
    frames = load_frames(clips_dir, split, clip_id)
    result = run_clip(frames, neurons, edges, camera, clip_id=clip_id,
                      seed=int(seed if seed is not None else pilot["seed"]), dt_ms=dt_ms,
                      encoder_settings=pilot["encoder"], mapping_settings=pilot["mapping"],
                      readout_settings=pilot["readout"])
    collision = None
    if show_oracle:
        collision = load_oracle(oracle_dir, split, clip_id).get("collision_time_s")

    images = overlay_frames(frames, result, result.spike_times_by_type_ms, result.cell_counts,
                            oracle_collision_s=collision)
    path = write_overlay_mp4(Path(out_dir) / f"{clip_id}.overlay.mp4", images, playback_fps)
    return {"clip_id": clip_id, "path": path, "trigger_time_s": result.trigger_time_s,
            "collision_time_s": collision,
            "gf_spikes": int(sum(len(v) for v in result.gf_spike_times_ms.values())),
            "rates_hz": {k: round(v, 2) for k, v in result.population_rates_hz.items()}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GF 발화를 겹쳐 그린 영상 생성")
    parser.add_argument("--clips", nargs="*", default=None,
                        help="클립 ID 목록. 생략하면 dev 사람 확인용 샘플 6종")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "reports" / "overlay"))
    parser.add_argument("--playback-fps", type=float, default=20.0)
    args = parser.parse_args(argv)

    config = gen.load_config(PROJECT_ROOT / "configs" / "E0_stimuli.yaml")
    clips = args.clips
    if not clips:
        clips = [c.clip_id for c in gen.sample_specs(gen.plan_clips(config), 1, config)]
    for clip_id in clips:
        info = render_overlay(clip_id, split=args.split, out_dir=args.out_dir,
                              playback_fps=args.playback_fps)
        print(f"[overlay] {clip_id:42s} trigger={info['trigger_time_s']} "
              f"collision={info['collision_time_s']} gf_spikes={info['gf_spikes']} -> {info['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
