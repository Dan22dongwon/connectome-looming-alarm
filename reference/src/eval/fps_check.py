"""50 fps 확인 실험 (D51): E1 감지기 4종의 ROC를 프레임률만 바꿔 비교한다.

감지기는 D31의 넷이다: `ttc_integrator`, `ttc_window`, `connectome intact`,
`connectome −LC4`. 자극은 **dev 분할만** 쓰고(test·val 미사용) 설정은 dev에서 고정한
값 그대로다 - 프레임률 말고는 아무것도 바꾸지 않는다.

회로 캐시는 꼬리표에 프레임률을 달아 **60 fps 캐시와 섞이지 않게** 한다.
판정은 하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.eval import compare
from src.eval.e0 import PROJECT_ROOT

#: E1이 가져가는 감지기 (D31)
MODELS: tuple[str, ...] = ("ttc_integrator", "ttc_window", "connectome",
                           "connectome_lc4_output_block")


def curves_for(ctx: compare.Context, reports: dict, tag_suffix: str,
               frozen: dict, force: bool = False) -> dict[str, list[dict[str, Any]]]:
    """네 감지기의 작동점 곡선. 입력 설정은 dev에서 고정한 값을 그대로 쓴다."""
    out: dict[str, list[dict[str, Any]]] = {}

    cache = compare.simulate_ttc_integrator(ctx, reports, frozen["ttc_integrator"],
                                            force=force, tag_extra=tag_suffix)
    out["ttc_integrator"] = compare.circuit_operating_points(ctx, cache, spike_key="spikes_ms")

    cache = compare.simulate_ttc_window(ctx, reports, frozen["ttc_window"],
                                        force=force, tag_extra=tag_suffix)
    out["ttc_window"] = compare.circuit_operating_points(ctx, cache, spike_key="spikes_ms")

    cache = compare.simulate_gf(ctx, reports, ctx.edges, f"connectome_{tag_suffix}", force=force)
    out["connectome"] = compare.circuit_operating_points(ctx, cache)

    lc4 = [str(x) for x in ctx.neurons.loc[ctx.neurons["cell_type"] == "LC4", "neuron_id"]]
    cache = compare.simulate_gf(ctx, reports, ctx.edges, f"connectome_lc4_block_{tag_suffix}",
                                interventions={"OUTPUT_BLOCK": lc4}, force=force)
    out["connectome_lc4_output_block"] = compare.circuit_operating_points(ctx, cache)
    return out


def run(config_path: Path | str, tag_suffix: str, split: str = "dev",
        force: bool = False, out_name: str | None = None) -> dict[str, Any]:
    started = time.monotonic()
    frozen = json.loads((PROJECT_ROOT / "reports" / "roc_dev.json").read_text(encoding="utf-8"))
    settings = {"ttc_window": frozen["ttc_window_selected"],
                "ttc_integrator": frozen["ttc_integrator_selected"]}

    ctx = compare.load_context(split, config_path=config_path)
    reports = compare.encode_all(ctx)
    curves = curves_for(ctx, reports, tag_suffix, settings, force=force)

    rows: list[dict[str, Any]] = []
    for name, points in curves.items():
        rows.extend(compare.at_fixed_false_alarm(ctx, points, name))
    payload = {
        "split": split,
        "config": str(config_path),
        "fps": float(ctx.camera.fps),
        "frames_per_clip": int(next(iter(reports.values())).n_frames),
        "frozen_settings": settings,
        "roc_fixed_settings": compare.ROC_FIXED_SETTINGS,
        "auc_envelope": {name: compare.roc_area(points) for name, points in curves.items()},
        "fixed_fa": rows,
        "runtime_s": time.monotonic() - started,
        "note": ("[확실] dev 분할만 썼다. 설정은 dev에서 고정한 값 그대로이고 프레임률 "
                 "말고는 바꾸지 않았다. 판정은 하지 않는다."),
    }
    out = PROJECT_ROOT / "reports" / (out_name or f"fps_check_{tag_suffix}.json")
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                   encoding="utf-8")
    table = pd.DataFrame([{k: v for k, v in row.items() if k not in ("by_stimulus", "params")}
                          for row in rows])
    table.to_csv(out.with_suffix(".csv"), index=False)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="프레임률 확인 실험 (dev 전용)")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "E0_stimuli_50fps.yaml"))
    parser.add_argument("--tag", default="50fps")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    payload = run(args.config, args.tag, args.split, force=args.force)
    print(f"[fps_check] fps {payload['fps']} 프레임 {payload['frames_per_clip']} "
          f"runtime {payload['runtime_s']:.0f}s")
    for name, auc in payload["auc_envelope"].items():
        print(f"  {name:30s} AUC {auc:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
