"""Step 7: 자기 움직임 보정 요인 실험 (연구설계 H3, 기술문서 3장).

기술문서 3장의 시험 시나리오를 조건 셋으로 묶는다:

    [추정] 로봇만 회전, 물체만 접근, 둘의 동시 발생, 명령과 실제 회전 불일치,
    추적 중단을 시험한다. 자기 움직임 보정이 실제 접근 신호까지 지우는지
    확인한다. (기술문서 3장)

| 조건 | 뜻 | E0 자극 |
|---|---|---|
| `static` | 카메라 정지 (물체만 움직인다) | looming / translating / luminance / receding |
| `rotating` | 로봇만 회전 | ego_rotation |
| `rotating_approach` | 회전과 접근이 동시 | rotation_with_approach |

명령과 실제 회전의 불일치는 자극 생성기가 IMU에 치우침·잡음을, 명령에 선행
시각(`command_lead_ms`)을 넣어 만든다. 추적 중단은 인코더의 `no_detection`
플래그로 남는다. 판정은 하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.baselines import lplc2_functional, ttc
from src.encoder import ego
from src.eval import compare, ego_factor
from src.eval.e0 import APPROACH_STIMULI, PROJECT_ROOT
from src.eval.ego_factor import suppressed_approaches

#: 조건 -> 그 조건에 속하는 자극
CONDITIONS: dict[str, tuple[str, ...]] = {
    "static": ("looming", "translating", "luminance", "receding"),
    "rotating": ("ego_rotation",),
    "rotating_approach": ("rotation_with_approach",),
}

#: 임계값이 아닌 설정은 주 비교와 **같은 곳**에서 온다 (D24 재탐색).
FIXED_SETTINGS = compare.ROC_FIXED_SETTINGS

#: 비교 모델 (연구설계 4장). 무작위 회로는 식별 불가라 뺀다 (결정 D09).
MODELS: tuple[str, ...] = ("ttc", "lplc2_functional", "learned", "ttc_window",
                           "connectome", "connectome_lc4_output_block")


def condition_of(stimulus: str) -> str:
    for condition, stimuli in CONDITIONS.items():
        if stimulus in stimuli:
            return condition
    raise KeyError(f"조건에 넣을 수 없는 자극: {stimulus!r}")


def condition_breakdown(
    ctx: compare.Context,
    triggered: Mapping[str, bool],
    trigger_times_s: Mapping[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """조건마다 접근·비접근을 각자의 분모로 센다 (규칙 5)."""
    out: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        clips = [c for c in ctx.clip_ids if condition_of(ctx.stimulus_of[c]) == condition]
        approach = [c for c in clips if ctx.stimulus_of[c] in APPROACH_STIMULI]
        other = [c for c in clips if c not in set(approach)]
        scored = [c for c in clips if c in triggered]
        n_hit = sum(bool(triggered[c]) for c in approach if c in triggered)
        n_fa = sum(bool(triggered[c]) for c in other if c in triggered)
        n_approach_scored = sum(1 for c in approach if c in triggered)
        n_other_scored = sum(1 for c in other if c in triggered)
        leads = []
        if trigger_times_s:
            for clip_id in approach:
                collision = (ctx.oracle.get(clip_id) or {}).get("collision_time_s")
                time_s = trigger_times_s.get(clip_id)
                if collision is not None and time_s is not None:
                    leads.append(float(collision) - float(time_s))
        out[condition] = {
            "n_clips": len(clips),
            "hit": f"{n_hit}/{n_approach_scored}" if n_approach_scored else None,
            "false_alarm": f"{n_fa}/{n_other_scored}" if n_other_scored else None,
            "lead_median_s": float(np.median(leads)) if leads else None,
            "n_lead_defined": len(leads),
            "n_not_scored": len(clips) - len(scored),
        }
    return out


# --------------------------------------------------------------------------- #
# 모델별 작동점 (같은 인코딩을 모든 모델이 공유한다)
# --------------------------------------------------------------------------- #
def _lc4_cells(ctx: compare.Context) -> list[str]:
    return [str(x) for x in ctx.neurons.loc[ctx.neurons["cell_type"] == "LC4", "neuron_id"]]


def baseline_params_by_target(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, float], dict]:
    """NONE 모드가 FA 상한마다 고른 작동점. T08은 이 작동점들을 그대로 쓴다."""
    out: dict[tuple[str, float], dict] = {}
    for row in rows:
        if row.get("ego_mode") != "NONE" or not row.get("available"):
            continue
        out[(str(row["model_name"]), float(row["fa_target"]))] = dict(row["params"])
    return out


def evaluate(
    ctx: compare.Context,
    reports: Mapping[str, Any],
    model: str,
    mode: str,
    *,
    tuned_ttc_window: Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """`params`가 없으면 격자 전체, 있으면 그 작동점 하나만 돌려준다."""
    label = f"{model}|{mode}"
    # GATE_OFF v3: 게이트가 열린 동안에는 어느 모델도 경보를 내지 못한다 (D33).
    # 다른 모드에서는 `None`이라 판정이 바뀌지 않는다.
    blocked = ego_factor.blocked_frames(reports, mode)
    if model == "ttc":
        signals = compare.mask_blocked(compare.baseline_signals(ctx, reports, ttc, {}), blocked)
        thresholds = None if params is None else [float(params["threshold"])]
        return compare.threshold_operating_points(
            ctx, signals, thresholds,
            int((params or {}).get("min_frames", FIXED_SETTINGS["ttc"]["min_frames"])), label)
    if model == "lplc2_functional":
        signals = compare.mask_blocked(compare.baseline_signals(
            ctx, reports, lplc2_functional,
            {"alpha": float(FIXED_SETTINGS["lplc2_functional"]["alpha"])}), blocked)
        thresholds = None if params is None else [float(params["threshold"])]
        return compare.threshold_operating_points(
            ctx, signals, thresholds,
            int((params or {}).get("min_frames",
                                   FIXED_SETTINGS["lplc2_functional"]["min_frames"])), label)
    if model == "learned":
        thresholds = (np.linspace(0.01, 0.99, 99) if params is None
                      else [float(params["threshold"])])
        return compare.learned_points(ctx, reports, float(FIXED_SETTINGS["learned"]["l2"]),
                                      thresholds, blocked=blocked)["points"]
    if model == "ttc_window":
        cache = compare.simulate_ttc_window(ctx, reports, tuned_ttc_window, force=force,
                                            tag_extra=ego_factor.mode_tag(mode))
        kwargs = ({} if params is None
                  else {"windows": [float(params["window_ms"])],
                        "on_spikes": [int(params["on_spikes"])]})
        return compare.circuit_operating_points(ctx, cache, spike_key="spikes_ms",
                                                blocked=blocked, **kwargs)
    if model in ("connectome", "connectome_lc4_output_block"):
        tag = ego_factor.cache_tag(mode)
        interventions = None
        if model.endswith("lc4_output_block"):
            tag = f"{tag}_lc4_block"
            interventions = {"OUTPUT_BLOCK": _lc4_cells(ctx)}
        cache = compare.simulate_gf(ctx, reports, ctx.edges, tag,
                                    interventions=interventions, force=force)
        kwargs = ({} if params is None
                  else {"windows": [float(params["window_ms"])],
                        "on_spikes": [int(params["on_spikes"])]})
        return compare.circuit_operating_points(ctx, cache, blocked=blocked, **kwargs)
    raise KeyError(f"모르는 모델: {model!r}")


def _selected_ttc_window(split: str, ctx: compare.Context | None,
                         reports: Mapping[str, Any] | None, *,
                         reports_dir: Path | str | None = None,
                         tune_if_missing: bool = True) -> dict[str, Any]:
    """판독 대조의 입력 설정. 출처는 **D24 재탐색** 하나뿐이다.

    [확실] 옛 이름(`ttc_lif`)으로 남은 `roc_*.json`의 선택값은 쓰지 않는다. 그 값
    (half_saturation 4.0)은 옛 격자의 **경계**였고 D24가 금지한다.
    """
    base = Path(reports_dir or (PROJECT_ROOT / "reports"))
    tuning = base / f"ttc_window_tuning_{split}.json"
    if tuning.exists():
        return dict(json.loads(tuning.read_text(encoding="utf-8"))["selected"])
    roc = base / f"roc_{split}.json"
    if roc.exists():
        payload = json.loads(roc.read_text(encoding="utf-8"))
        if payload.get("ttc_window_selected"):
            return dict(payload["ttc_window_selected"])
    if not tune_if_missing:
        raise FileNotFoundError(
            f"{tuning} 가 없다. D24 재탐색 결과 없이는 ttc_window 설정을 고를 수 없다")
    return dict(compare.tune_ttc_window(ctx, reports)["best"]["input_params"])


def run(split: str = "dev", *, modes: Sequence[str] = ego.EGO_MODES,
        models: Sequence[str] = MODELS, force: bool = False,
        out_dir: Path | str | None = None) -> dict[str, Any]:
    started = time.monotonic_ns()
    ctx = compare.load_context(split)
    out = Path(out_dir or (PROJECT_ROOT / "reports"))
    out.mkdir(parents=True, exist_ok=True)
    approach = [c for c in ctx.clip_ids if ctx.stimulus_of[c] in APPROACH_STIMULI]

    rows: list[dict[str, Any]] = []
    conditions: dict[str, Any] = {}
    chosen_none: dict[tuple[str, float], dict[str, Any]] = {}
    triggered_none: dict[tuple[str, float], dict[str, bool]] = {}
    t08: dict[str, Any] = {}
    tuned: dict[str, Any] | None = None

    if "NONE" not in modes:
        raise ValueError("T08은 NONE 작동점을 기준으로 재므로 NONE 모드가 있어야 한다")
    ordered = ["NONE"] + [m for m in modes if m != "NONE"]

    for mode in ordered:
        reports = ego_factor.encode_split(ctx, mode)
        if tuned is None and "ttc_window" in models:
            # 적분 대조를 돌릴 때만 입력 설정을 가져온다 (없으면 그 자리에서 튜닝한다).
            tuned = _selected_ttc_window(split, ctx, reports)
        for model in models:
            points = evaluate(ctx, reports, model, mode, tuned_ttc_window=tuned, force=force)
            fixed = compare.at_fixed_false_alarm(ctx, points, f"{model}|{mode}")
            for row in fixed:
                row["model_name"] = model
                row["ego_mode"] = mode
                if row.get("available"):
                    point = [p for p in points if p["params"] == row["params"]][0]
                    conditions[f"{model}|{mode}|{row['fa_target']:.2f}"] = condition_breakdown(
                        ctx, point["clip_triggered"], point.get("clip_trigger_time_s"))
                    if mode == "NONE":
                        key = (model, float(row["fa_target"]))
                        chosen_none[key] = dict(row["params"])
                        triggered_none[key] = dict(point["clip_triggered"])
            rows.extend(fixed)

            # T08: 판독·임계는 NONE이 **그 상한에서** 고른 그대로 두고 보정만 바꾼다.
            for (model_name, fa_target), params in sorted(chosen_none.items()):
                if model_name != model:
                    continue
                same = evaluate(ctx, reports, model, mode, tuned_ttc_window=tuned,
                                params=params, force=force)[0]
                t08[f"{model}|{mode}|{fa_target:.2f}"] = (
                    suppressed_approaches(triggered_none[(model_name, fa_target)],
                                          same["clip_triggered"], approach)
                    | {"fa_target": fa_target,
                       "hit": f"{same['n_hit']}/{same['n_approach']}",
                       "false_alarm": f"{same['n_false_alarm']}/{same['n_non_approach']}",
                       "lead_median_s": same["lead_median_s"],
                       "params": params,
                       "conditions": condition_breakdown(ctx, same["clip_triggered"],
                                                         same.get("clip_trigger_time_s"))})

    table = pd.DataFrame([{k: v for k, v in row.items() if k not in ("by_stimulus", "params")}
                          | {"params": json.dumps(row.get("params", {}), ensure_ascii=False)}
                          for row in rows])
    table.to_csv(out / f"step7_{split}.csv", index=False)
    payload = {
        "split": split,
        "modes": list(modes),
        "models": list(models),
        "encoder_version": compare.ENCODER_VERSION,
        "fa_targets": list(compare.FIXED_FA_TARGETS),
        "ttc_window_input": tuned,
        "fixed_fa": rows,
        "conditions": conditions,
        "t08": t08,
        "packet_coverage": ego_factor.packet_coverage(ctx),
        "gate_off_threshold_deg_s": ego.DEFAULT_EGO_SETTINGS["gate_off_threshold_deg_s"],
        "fusion_command_weight": ego.DEFAULT_EGO_SETTINGS["fusion_command_weight"],
        "runtime_s": (time.monotonic_ns() - started) / 1e9,
        "note": ("[확실] dev 전용, 판정 없음. 보정은 요 회전만 다루는 외부(공학적) 모듈이고 "
                 "GATE_OFF는 보정이 아니라 실패 기준선이다."),
    }
    (out / f"step7_{split}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return {"table": table, "payload": payload}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 7 보정 요인 실험 (dev)")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--modes", nargs="*", default=list(ego.EGO_MODES))
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.split, modes=args.modes, models=args.models, force=args.force)
    print(result["table"].to_string(index=False))
    print(f"[step7] runtime {result['payload']['runtime_s']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
