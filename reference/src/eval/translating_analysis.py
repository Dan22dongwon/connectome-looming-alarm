"""횡단(translating) 오경보 분석 - 자기 움직임과 분리해서 본다.

횡단 클립에는 카메라 회전이 없다(자기 움직임 없음). 그래도 경로 B가 전부
경보를 울리므로, 원인은 자기 움직임 보정 부재와 **별개**다. 여기서는

1. GF가 언제 발화하는지 (운동 시작·화면 중앙 통과 대비),
2. 어느 입력 채널 때문인지 (LC4 / LPLC2를 각각 NODE_ISOLATE)

를 측정한다. 정답(pre_roll 등)을 참조하므로 `src/eval/` 안에 둔다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.circuit.readout import readout
from src.eval import compare
from src.eval.e0 import PROJECT_ROOT

STIMULUS = "translating"


def analyse(split: str = "dev", stimulus: str = STIMULUS, force: bool = False) -> dict[str, Any]:
    ctx = compare.load_context(split)
    clip_ids = [c for c in ctx.clip_ids if ctx.stimulus_of[c] == stimulus]
    reports = {}
    from src.eval.e0 import load_frames
    clips_dir = PROJECT_ROOT / ctx.config["output"]["clips_dir"]
    from src.encoder.features import encode_frames
    for clip_id in clip_ids:
        reports[clip_id] = encode_frames(load_frames(clips_dir, split, clip_id), ctx.camera,
                                         clip_id=clip_id, settings=ctx.pilot["encoder"])

    lc4 = [str(x) for x in ctx.neurons.loc[ctx.neurons["cell_type"] == "LC4", "neuron_id"]]
    lplc2 = [str(x) for x in ctx.neurons.loc[ctx.neurons["cell_type"] == "LPLC2", "neuron_id"]]

    caches = {
        "intact": compare.simulate_gf(ctx, reports, ctx.edges, f"{stimulus}_intact",
                                      clip_ids=clip_ids, force=force),
        "lc4_isolated": compare.simulate_gf(ctx, reports, ctx.edges, f"{stimulus}_no_lc4",
                                            interventions={"NODE_ISOLATE": lc4},
                                            clip_ids=clip_ids, force=force),
        "lplc2_isolated": compare.simulate_gf(ctx, reports, ctx.edges, f"{stimulus}_no_lplc2",
                                              interventions={"NODE_ISOLATE": lplc2},
                                              clip_ids=clip_ids, force=force),
    }

    settings = ctx.pilot["readout"]
    rows = []
    for clip_id in clip_ids:
        report = reports[clip_id]
        times = report.array("time_s")
        azimuth = report.array("azimuth_rad")
        speed = report.array("angular_speed_rad_s")
        oracle = ctx.oracle[clip_id]
        pre_roll = float(oracle.get("pre_roll_s") or 0.0)

        row: dict[str, Any] = {
            "clip_id": clip_id,
            "pre_roll_s": pre_roll,
            "size_deg": float(np.degrees(np.nanmedian(report.array("angular_size_rad")))),
            "peak_speed_rad_s": float(np.nanmax(speed)),
            "expansion_max_rad_s": float(np.nanmax(report.array("expansion_rate_rad_s"))),
            "detected_fraction": report.detected_fraction(),
        }
        finite_az = np.isfinite(azimuth)
        crossing = None
        if finite_az.sum() > 1:
            sign_change = np.where(np.diff(np.sign(azimuth[finite_az])) != 0)[0]
            if len(sign_change):
                crossing = float(times[finite_az][sign_change[0]])
        row["center_crossing_s"] = crossing

        for name, cache in caches.items():
            entry = cache["clips"][clip_id]
            result = readout(np.asarray(entry["gf_spikes_ms"], float),
                             float(entry["duration_ms"]), settings=settings)
            trigger = None if result.trigger_time_ms is None else result.trigger_time_ms / 1000.0
            row[f"{name}_trigger_s"] = trigger
            row[f"{name}_gf_spikes"] = len(entry["gf_spikes_ms"])
            row[f"{name}_gf_hz"] = entry["rates_hz"].get("DNp01")
            row[f"{name}_lc4_hz"] = entry["rates_hz"].get("LC4")
            row[f"{name}_lplc2_hz"] = entry["rates_hz"].get("LPLC2")
        row["delay_after_motion_s"] = (None if row["intact_trigger_s"] is None
                                       else row["intact_trigger_s"] - pre_roll)
        rows.append(row)

    table = pd.DataFrame(rows)
    summary = {
        "split": split,
        "stimulus": stimulus,
        "n_clips": int(len(table)),
        "readout": dict(settings),
        "triggered": {name: int(table[f"{name}_trigger_s"].notna().sum()) for name in caches},
        "gf_rate_hz_median": {name: float(table[f"{name}_gf_hz"].median()) for name in caches},
        "lc4_rate_hz_median": float(table["intact_lc4_hz"].median()),
        "lplc2_rate_hz_median": float(table["intact_lplc2_hz"].median()),
        "trigger_s": {
            "median": float(table["intact_trigger_s"].median()),
            "p25": float(table["intact_trigger_s"].quantile(0.25)),
            "p75": float(table["intact_trigger_s"].quantile(0.75)),
        },
        "delay_after_motion_s": {
            "median": float(table["delay_after_motion_s"].median()),
            "min": float(table["delay_after_motion_s"].min()),
            "max": float(table["delay_after_motion_s"].max()),
        },
        "n_trigger_before_center_crossing": int(
            (table["intact_trigger_s"] < table["center_crossing_s"]).sum()),
        "n_center_crossing_defined": int(table["center_crossing_s"].notna().sum()),
        "expansion_max_rad_s_median": float(table["expansion_max_rad_s"].median()),
        "note": "[확실] 횡단 클립에는 카메라 회전이 없다. 자기 움직임 보정과 무관한 오경보다.",
    }
    return {"table": table, "summary": summary}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="횡단 오경보 분석")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--stimulus", default=STIMULUS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    out = analyse(args.split, args.stimulus, force=args.force)
    path = PROJECT_ROOT / "reports" / f"{args.stimulus}_false_alarms_{args.split}"
    out["table"].to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".json").write_text(
        json.dumps(out["summary"], indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
