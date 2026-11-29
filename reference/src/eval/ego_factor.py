"""T08 보고: 자기 움직임 보정이 실제 접근을 지운 조건 (기술문서 10장).

    | T08 | 자기 움직임 | 보정 중 실제 접근을 누락하는 조건을 탐지·보고 |

보정은 오경보를 줄이려고 넣는 것이므로(연구설계 H3), 줄어든 경보 안에 **진짜
접근**이 섞여 있는지를 따로 세어 보고한다. 규칙 5에 따라 두 모드가 모두 놓친
접근은 보정 탓으로 돌리지 않고 별도로 센다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from src.encoder import ego
from src.encoder.features import encode_frames
from src.eval import compare
from src.eval.e0 import APPROACH_STIMULI, PROJECT_ROOT


def suppressed_approaches(
    baseline: Mapping[str, bool],
    compensated: Mapping[str, bool],
    approach_clips: Sequence[str],
) -> dict[str, Any]:
    """보정 전에는 잡혔는데 보정 후 놓친 접근 클립을 그대로 나열한다."""
    suppressed, recovered, missed_by_both, missing = [], [], [], []
    for clip_id in approach_clips:
        if clip_id not in baseline or clip_id not in compensated:
            missing.append(clip_id)
            continue
        before, after = bool(baseline[clip_id]), bool(compensated[clip_id])
        if before and not after:
            suppressed.append(clip_id)
        elif after and not before:
            recovered.append(clip_id)
        elif not before and not after:
            missed_by_both.append(clip_id)
    return {
        "n_approach": len(approach_clips),
        "clips": sorted(suppressed),
        "n_suppressed": len(suppressed),
        "recovered_clips": sorted(recovered),
        "n_recovered": len(recovered),
        "n_missed_by_both": len(missed_by_both),
        "n_not_scored": len(missing),
        "not_scored_clips": sorted(missing),
    }


# --------------------------------------------------------------------------- #
# 모드별 실행 (E0 자기 움직임 요인 실험, 연구설계 4장)
# --------------------------------------------------------------------------- #
def cache_tag(mode: str) -> str:
    """모드마다 특징이 달라지므로 회로 캐시도 모드마다 따로 둔다.

    NONE은 주 비교와 완전히 같은 입력이므로 같은 캐시(`connectome`)를 쓴다.
    """
    mode = str(mode).upper()
    if mode == "NONE":
        return "connectome"
    if mode == ego.GATE_OFF:
        # 특징이 바뀌면 캐시도 갈라진다 (D29). 판정만 바뀐 v3는 같은 캐시를 쓴다 (D33).
        return f"connectome_ego_{mode.lower()}_{ego.GATE_OFF_FEATURE_VERSION}"
    return f"connectome_ego_{mode.lower()}"


def mode_tag(mode: str) -> str:
    """모드별 캐시 꼬리표. GATE_OFF만 특징 버전을 달고 다닌다 (D29, D33)."""
    mode = str(mode).upper()
    if mode == ego.GATE_OFF:
        return f"{mode.lower()}_{ego.GATE_OFF_FEATURE_VERSION}"
    return mode.lower()


def blocked_frames(reports: Mapping[str, Any], mode: str) -> dict[str, Any] | None:
    """판정 단계에서 경보를 금지할 프레임 (GATE_OFF v3, D33).

    GATE_OFF가 아니면 `None`이다 - 다른 모드는 판정에 손대지 않는다.
    """
    if str(mode).upper() != ego.GATE_OFF:
        return None
    return {clip_id: ego.gated_frames(report) for clip_id, report in reports.items()}


def ego_packet_path(clips_dir: Path | str, split: str, clip_id: str) -> Path:
    """EgoPacket은 클립 옆에 둔다(`src/stimuli/generate.py`). 없으면 그 클립은 회전이 없다."""
    return Path(clips_dir) / split / f"{clip_id}.ego.json"


def encode_split(ctx: compare.Context, mode: str) -> dict[str, Any]:
    """분할 전체를 한 모드로 인코딩한다."""
    clips_dir = PROJECT_ROOT / ctx.config["output"]["clips_dir"]
    reports = {}
    for clip_id in ctx.clip_ids:
        frames = compare.load_frames(clips_dir, ctx.split, clip_id)
        packets = ego.load_packets(ego_packet_path(clips_dir, ctx.split, clip_id))
        reports[clip_id] = encode_frames(frames, ctx.camera, clip_id=clip_id,
                                         settings=ctx.pilot["encoder"], ego_mode=mode,
                                         ego_packets=packets)
    return reports


def packet_coverage(ctx: compare.Context) -> dict[str, Any]:
    """어느 자극에 EgoPacket이 있는지. 모드와 무관한 사실이므로 파일로 센다.

    (플래그로 세면 NONE 모드는 보정을 안 하므로 `ego_missing`이 하나도 없어
    "전부 보정됨"처럼 보인다.)
    """
    clips_dir = PROJECT_ROOT / ctx.config["output"]["clips_dir"]
    per_stimulus: dict[str, dict[str, int]] = {}
    for clip_id in ctx.clip_ids:
        entry = per_stimulus.setdefault(ctx.stimulus_of[clip_id], {"n": 0, "with_packets": 0})
        entry["n"] += 1
        if ego_packet_path(clips_dir, ctx.split, clip_id).exists():
            entry["with_packets"] += 1
    return per_stimulus


def run(split: str = "dev", *, modes: Sequence[str] = ego.EGO_MODES,
        force: bool = False, out_dir: Path | str | None = None) -> dict[str, Any]:
    started = time.monotonic_ns()
    ctx = compare.load_context(split)
    out = Path(out_dir or (PROJECT_ROOT / "reports"))
    out.mkdir(parents=True, exist_ok=True)
    approach = [c for c in ctx.clip_ids if ctx.stimulus_of[c] in APPROACH_STIMULI]

    curves: dict[str, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    shared: dict[str, Any] = {}

    for mode in modes:
        reports = encode_split(ctx, mode)
        coverage[mode] = packet_coverage(ctx)
        cache = compare.simulate_gf(ctx, reports, ctx.edges, cache_tag(mode), force=force)
        points = compare.circuit_operating_points(ctx, cache)
        curves[mode] = points
        rows.extend(compare.at_fixed_false_alarm(ctx, points, mode))
        shared[mode] = cache

    # T08: 보정만 바꾸고 판독은 NONE이 고른 그대로 둔 채, 지워진 접근을 센다.
    none_rows = [r for r in rows if r["model"] == "NONE" and r["fa_target"] == 0.20]
    if not none_rows or not none_rows[0].get("available"):
        raise RuntimeError("NONE 모드에 FA<=0.20 작동점이 없어 T08 비교를 할 수 없다")
    params = none_rows[0]["params"]
    fixed_points = {
        mode: compare.circuit_operating_points(
            ctx, shared[mode], windows=[float(params["window_ms"])],
            on_spikes=[int(params["on_spikes"])])[0]
        for mode in modes
    }
    baseline = fixed_points["NONE"]["clip_triggered"]
    t08 = {
        mode: suppressed_approaches(baseline, point["clip_triggered"], approach)
        | {"hit": f"{point['n_hit']}/{point['n_approach']}",
           "false_alarm": f"{point['n_false_alarm']}/{point['n_non_approach']}",
           "lead_median_s": point["lead_median_s"],
           "by_stimulus": point["by_stimulus"]}
        for mode, point in fixed_points.items()
    }

    table = pd.DataFrame([{k: v for k, v in row.items() if k not in ("by_stimulus", "params")}
                          | {"params": json.dumps(row.get("params", {}), ensure_ascii=False)}
                          for row in rows])
    table.to_csv(out / f"ego_factor_{split}.csv", index=False)
    compare.plot_roc(curves, out / f"ego_factor_roc_{split}.png",
                     title="E0 dev - ego-motion compensation modes")
    payload = {
        "split": split,
        "modes": list(modes),
        "encoder_version": compare.ENCODER_VERSION,
        "fa_targets": list(compare.FIXED_FA_TARGETS),
        "auc_envelope": {mode: compare.roc_area(points) for mode, points in curves.items()},
        "fixed_fa": rows,
        "shared_operating_point": params,
        "t08_suppressed_approaches": t08,
        "packet_coverage": coverage,
        "fusion_command_weight": ego.DEFAULT_EGO_SETTINGS["fusion_command_weight"],
        "runtime_s": (time.monotonic_ns() - started) / 1e9,
        "note": "[확실] dev 전용, 판정 없음. 보정은 요 회전만 다루는 외부(공학적) 모듈이다.",
    }
    (out / f"ego_factor_{split}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return {"table": table, "payload": payload, "curves": curves}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="자기 움직임 보정 요인 실험 (dev)")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--modes", nargs="*", default=list(ego.EGO_MODES))
    args = parser.parse_args(argv)
    result = run(args.split, modes=args.modes, force=args.force)
    print(result["table"].to_string(index=False))
    print(f"[ego_factor] runtime {result['payload']['runtime_s']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
