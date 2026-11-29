"""모델 비교: 경로 B, 기준선 3종, 구조 대조 회로 (연구설계 4장).

같은 인코더(VisualFeatures), 같은 경보 규칙 모양, 같은 튜닝 예산
(`baselines.common.TUNING_BUDGET` = 20개 후보)을 쓴다. dev에서만 고르고
val·test는 건드리지 않는다. 합격 판정은 하지 않는다.

회로 모델(경로 B, 구조 대조)은 회로 시뮬레이션 결과(GF 발화 시각)를 캐시에
저장한 뒤 판독 후보만 바꿔 평가한다. 판독 설정은 시뮬레이션에 영향을 주지
않으므로 같은 스파이크열을 재사용해도 결과가 달라지지 않는다.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from brian2 import ms

from src import manifest as mf
from src.baselines import learned as learned_model
from src.baselines import lplc2_functional, ttc, ttc_integrator, ttc_window
from src.baselines.common import TUNING_BUDGET, Decision
from src.circuit import adapted as ad
from src.circuit.readout import DEFAULT_READOUT, readout
from src.connectome import shuffle as shuffle_mod
from src.encoder import input_mapping as im
from src.encoder.features import ENCODER_VERSION, CameraIntrinsics, encode_frames
from src.eval.e0 import (APPROACH_STIMULI, PROJECT_ROOT, assert_graph_hash,
                         load_frames, load_oracle, pilot_settings)
from src.stimuli import generate as gen

CACHE_DIR = PROJECT_ROOT / "reports" / "cache"
LEARNED_SEEDS = (11, 12, 13, 14, 15)      # 최소 5시드
SHUFFLE_SEEDS = (1, 2, 3, 4, 5)           # 구조 대조 최소 5그래프
N_FOLDS = 5

# [추정] 판독 후보 격자 (20개 = TUNING_BUDGET)
# [확실] D24: 이전 격자에서 고른 값이 on_spikes=8, 즉 경계였다. 예산은 그대로 두고
# 창·발화 수를 위로 옮겼다. (ROC 비교는 원래 더 넓은 격자를 훑으므로 영향이 없고,
# 단일 작동점 표만 바뀐다.)
READOUT_CANDIDATES = [{"window_ms": w, "on_spikes": n, "off_spikes": max(1, n - 1),
                       "refractory_ms": 100.0}
                      for w in (20.0, 40.0, 80.0, 160.0)
                      for n in (4, 6, 8, 12, 16)]


@dataclass
class Context:
    split: str
    config: dict
    camera: CameraIntrinsics
    neurons: pd.DataFrame
    edges: pd.DataFrame
    clip_ids: list[str]
    stimulus_of: dict[str, str]
    group_of: dict[str, str]
    oracle: dict[str, dict]
    pilot: dict
    graph_version: str = "v0.2.0"


def load_context(split: str = "dev", config_path: Path | str | None = None,
                 pilot_config: Path | str | None = None) -> Context:
    """분할 하나를 연다.

    `config_path`는 **자극 설정**(예: 50 fps 확인 실험), `pilot_config`는 **파일럿
    설정**(어느 연결체 그래프를 쓰는지)을 가리킨다. 기본값은 E0 설정(v0.2.0)이고
    F-3은 `configs/F3_connectome.yaml`(v0.3.0)을 넘긴다 (D114).

    어느 설정을 쓰든 `test` 분할은 열지 않는다 (CLAUDE.md 규칙 11).
    """
    if split == "test":
        raise PermissionError("test 분할은 열지 않는다 (CLAUDE.md 규칙 11)")
    config = gen.load_config(Path(config_path) if config_path
                             else PROJECT_ROOT / "configs" / "E0_stimuli.yaml")
    clips_dir = PROJECT_ROOT / config["output"]["clips_dir"]
    oracle_dir = PROJECT_ROOT / config["output"]["oracle_dir"]
    record = json.loads((clips_dir / "split_manifest.json").read_text(encoding="utf-8"))
    specs = gen.plan_clips(config)
    clip_ids = sorted(cid for cid, s in record["clip_split"].items() if s == split)
    pilot = pilot_settings(pilot_config) if pilot_config else pilot_settings()
    derived = Path(pilot["graph_dir"])
    assert_graph_hash(derived, pilot["graph_hash"])     # 로드한 그래프 = 설정의 그래프
    return Context(
        split=split,
        config=config,
        camera=CameraIntrinsics.from_config(config["camera"]),
        neurons=pd.read_parquet(derived / "neurons.parquet"),
        edges=pd.read_parquet(derived / "edges.parquet"),
        clip_ids=clip_ids,
        stimulus_of={c.clip_id: c.stimulus for c in specs},
        group_of={c.clip_id: c.group_key for c in specs},
        oracle={cid: load_oracle(oracle_dir, split, cid) for cid in clip_ids},
        pilot=pilot,
        graph_version=pilot["graph_version"],
    )


def encode_all(ctx: Context) -> dict[str, Any]:
    """클립마다 인코더를 한 번만 돌린다. 모든 모델이 이 결과를 공유한다."""
    clips_dir = PROJECT_ROOT / ctx.config["output"]["clips_dir"]
    reports = {}
    for clip_id in ctx.clip_ids:
        frames = load_frames(clips_dir, ctx.split, clip_id)
        reports[clip_id] = encode_frames(frames, ctx.camera, clip_id=clip_id,
                                         settings=ctx.pilot["encoder"])
    return reports


# --------------------------------------------------------------------------- #
# 회로 시뮬레이션 캐시
# --------------------------------------------------------------------------- #
def simulate_gf(
    ctx: Context,
    reports: Mapping[str, Any],
    edges: pd.DataFrame,
    tag: str,
    *,
    interventions: Mapping[str, Sequence[str]] | None = None,
    clip_ids: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """GF 발화 시각을 클립마다 저장한다 (판독 튜닝에 재사용)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"gf_spikes_{ctx.split}_{tag}_{ENCODER_VERSION}.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))

    seed = int(ctx.pilot["seed"])
    dt = float(ctx.pilot["dt_ms"]) * ms
    gf_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["cell_type"] == "DNp01", "neuron_id"]]
    rows = ctx.neurons[["neuron_id", "cell_type", "side"]].to_dict("records")
    out: dict[str, Any] = {"tag": tag, "split": ctx.split, "seed": seed,
                           "encoder_version": ENCODER_VERSION, "clips": {}}

    for clip_id in (clip_ids if clip_ids is not None else ctx.clip_ids):
        report = reports[clip_id]
        plan = im.build_rate_plan(report, rows, ctx.pilot["mapping"])
        trains = im.rates_to_spike_trains(plan, clip_id=clip_id, seed=seed, fps=ctx.camera.fps)
        driven = [nid for nid in plan.neuron_ids if len(trains[nid])]
        sim = ad.network_from_graph(
            ctx.neurons, edges, dt=dt,
            drives=[ad.SpikeTrainDrive(driven, [trains[n] for n in driven])] if driven else [],
            interventions=interventions, rng_seed=seed,
        )
        duration_ms = 1000.0 * report.n_frames / ctx.camera.fps
        sim.run(duration_ms * ms)
        counts = sim.spike_counts()
        gf = np.sort(np.concatenate([sim.spike_times_ms(i) for i in gf_ids])) if gf_ids else np.array([])
        seconds = duration_ms / 1000.0
        out["clips"][clip_id] = {
            "duration_ms": duration_ms,
            "gf_spikes_ms": [float(t) for t in gf],
            "rates_hz": {
                str(t): float(np.mean([counts[str(i)] for i in g["neuron_id"]]) / seconds)
                for t, g in ctx.neurons.groupby("cell_type")
            },
        }
    path.write_text(json.dumps(out) + "\n", encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# 채점
# --------------------------------------------------------------------------- #
def score(ctx: Context, triggers: Mapping[str, float | None], model: str,
          params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    rows = []
    for clip_id in ctx.clip_ids:
        stimulus = ctx.stimulus_of[clip_id]
        is_approach = stimulus in APPROACH_STIMULI
        collision = ctx.oracle[clip_id].get("collision_time_s")
        trigger = triggers.get(clip_id)
        lead = None
        if is_approach and collision is not None and trigger is not None:
            lead = float(collision) - float(trigger)
        rows.append({
            "clip_id": clip_id, "stimulus": stimulus, "is_approach": is_approach,
            "collision_time_s": collision, "trigger_time_s": trigger,
            "triggered": trigger is not None, "lead_time_s": lead,
            "miss": is_approach and trigger is None,
            "false_alarm": (not is_approach) and (trigger is not None),
            "late_trigger": bool(lead is not None and lead < 0),
        })
    table = pd.DataFrame(rows)
    approach, other = table[table["is_approach"]], table[~table["is_approach"]]
    leads = approach["lead_time_s"].dropna()
    by_stimulus = {}
    for stimulus, group in table.groupby("stimulus"):
        by_stimulus[str(stimulus)] = {
            "n": int(len(group)),
            "triggered": int(group["triggered"].sum()),
            "is_approach": bool(stimulus in APPROACH_STIMULI),
        }
    return {
        "model": model,
        "params": dict(params or {}),
        "n_clips": int(len(table)),
        "n_approach": int(len(approach)),
        "n_non_approach": int(len(other)),
        "n_hit": int(approach["triggered"].sum()),
        "n_miss": int(approach["miss"].sum()),
        "n_false_alarm": int(other["false_alarm"].sum()),
        "hit_rate": float(approach["triggered"].mean()) if len(approach) else float("nan"),
        "false_alarm_rate": float(other["false_alarm"].mean()) if len(other) else float("nan"),
        "n_lead_defined": int(len(leads)),
        "lead_median_s": float(leads.median()) if len(leads) else None,
        "lead_p25_s": float(leads.quantile(0.25)) if len(leads) else None,
        "lead_p75_s": float(leads.quantile(0.75)) if len(leads) else None,
        "n_late_trigger": int(approach["late_trigger"].sum()),
        "by_stimulus": by_stimulus,
        "table": table,
    }


def objective(result: Mapping[str, Any]) -> tuple[float, float]:
    """[추정] 튜닝 목표: 적중률 - 오경보율, 동률이면 선행시간 중앙값이 큰 쪽."""
    lead = result["lead_median_s"]
    return (float(result["hit_rate"] - result["false_alarm_rate"]),
            float(lead if lead is not None else -1e9))


def pick_best(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return max(results, key=objective)


# --------------------------------------------------------------------------- #
# 모델별 실행
# --------------------------------------------------------------------------- #
def run_threshold_baseline(ctx: Context, reports: Mapping[str, Any], module) -> dict[str, Any]:
    candidates = module.CANDIDATES[:TUNING_BUDGET]
    scored = []
    for params in candidates:
        triggers = {cid: module.decide(reports[cid], params).trigger_time_s for cid in ctx.clip_ids}
        scored.append(score(ctx, triggers, module.NAME, params))
    best = pick_best(scored)
    best["n_candidates"] = len(candidates)
    return best


def run_circuit_model(ctx: Context, cache: Mapping[str, Any], model: str,
                      fixed_readout: Mapping[str, Any] | None = None) -> dict[str, Any]:
    candidates = [fixed_readout] if fixed_readout else READOUT_CANDIDATES[:TUNING_BUDGET]
    scored = []
    for params in candidates:
        triggers = {}
        for clip_id in ctx.clip_ids:
            entry = cache["clips"][clip_id]
            result = readout(np.asarray(entry["gf_spikes_ms"], dtype=float),
                             float(entry["duration_ms"]), settings=params)
            triggers[clip_id] = (None if result.trigger_time_ms is None
                                 else result.trigger_time_ms / 1000.0)
        scored.append(score(ctx, triggers, model, params))
    best = pick_best(scored)
    best["n_candidates"] = len(candidates)
    return best


def _frame_labels(ctx: Context, clip_id: str, times_s: np.ndarray) -> np.ndarray:
    """학습용 프레임 라벨. 접근 클립에서 운동 시작 후 충돌까지를 양성으로 둔다.

    라벨은 정답에서 오며(eval 안이라 허용), 추론에는 쓰이지 않는다.
    """
    oracle = ctx.oracle[clip_id]
    if ctx.stimulus_of[clip_id] not in APPROACH_STIMULI:
        return np.zeros(len(times_s))
    start = float(oracle.get("pre_roll_s") or 0.0)
    end = oracle.get("collision_time_s")
    end = float(end) if end is not None else float(times_s[-1])
    return ((times_s >= start) & (times_s <= end)).astype(float)


def run_learned(ctx: Context, reports: Mapping[str, Any]) -> dict[str, Any]:
    """그룹 단위 5겹 교차검증 out-of-fold 예측을 5시드로 반복한다.

    같은 그룹(텍스처만 다른 변형 포함)이 학습과 평가에 동시에 들어가지 않는다.
    """
    features = {cid: learned_model.featurize(reports[cid]) for cid in ctx.clip_ids}
    labels = {cid: _frame_labels(ctx, cid, reports[cid].array("time_s")) for cid in ctx.clip_ids}
    groups = sorted({ctx.group_of[cid] for cid in ctx.clip_ids})

    per_seed_models: dict[int, dict[str, Any]] = {}
    for seed in LEARNED_SEEDS:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(groups))
        fold_of_group = {groups[g]: int(k % N_FOLDS) for k, g in enumerate(order)}
        folds = {}
        for fold in range(N_FOLDS):
            train_ids = [c for c in ctx.clip_ids if fold_of_group[ctx.group_of[c]] != fold]
            x = np.vstack([features[c] for c in train_ids])
            y = np.concatenate([labels[c] for c in train_ids])
            folds[fold] = (x, y)
        per_seed_models[seed] = {"fold_of_group": fold_of_group, "folds": folds}

    scored: list[dict[str, Any]] = []
    fit_cache: dict[tuple[int, int, float], Any] = {}   # 적합은 임계값과 무관하므로 재사용한다
    for params in learned_model.CANDIDATES[:TUNING_BUDGET]:
        per_seed = []
        for seed in LEARNED_SEEDS:
            state = per_seed_models[seed]
            fitted = {}
            for fold, (x, y) in state["folds"].items():
                key = (int(seed), int(fold), float(params["l2"]))
                if key not in fit_cache:
                    fit_cache[key] = learned_model.fit(x, y, seed=seed, l2=float(params["l2"]))
                fitted[fold] = fit_cache[key]
            triggers = {}
            for clip_id in ctx.clip_ids:
                model = fitted[state["fold_of_group"][ctx.group_of[clip_id]]]
                triggers[clip_id] = model.decide(reports[clip_id], params).trigger_time_s
            per_seed.append(score(ctx, triggers, "learned", params))
        median_index = int(np.argsort([objective(r)[0] for r in per_seed])[len(per_seed) // 2])
        summary = dict(per_seed[median_index])
        summary["per_seed"] = [
            {"seed": s, "hit_rate": r["hit_rate"], "false_alarm_rate": r["false_alarm_rate"],
             "n_hit": r["n_hit"], "n_false_alarm": r["n_false_alarm"],
             "lead_median_s": r["lead_median_s"], "n_late_trigger": r["n_late_trigger"]}
            for s, r in zip(LEARNED_SEEDS, per_seed)
        ]
        scored.append(summary)

    best = pick_best(scored)
    best["n_candidates"] = len(learned_model.CANDIDATES[:TUNING_BUDGET])
    best["n_seeds"] = len(LEARNED_SEEDS)
    return best


# --------------------------------------------------------------------------- #
# 구조 대조
# --------------------------------------------------------------------------- #
def laterality(neurons: pd.DataFrame, edges: pd.DataFrame) -> dict[str, Any]:
    """간선의 동측/대측 비율. 원래 그래프는 전부 동측이다."""
    side_of = {str(r.neuron_id): str(r.side) for r in neurons.itertuples()}
    same = sum(1 for a, b in zip(edges["pre_id"].astype(str), edges["post_id"].astype(str))
               if side_of.get(a) == side_of.get(b))
    return {"n_edges": int(len(edges)), "n_ipsilateral": int(same),
            "ipsilateral_fraction": same / max(len(edges), 1)}


def run_structure_controls(
    ctx: Context,
    reports: Mapping[str, Any],
    fixed_readout: Mapping[str, Any],
    seeds: Sequence[int] = SHUFFLE_SEEDS,
    force: bool = False,
) -> dict[str, Any]:
    """차수·부호·가중치 분포를 보존한 무작위 회로 여러 개를 같은 방식으로 돌린다."""
    out: dict[str, Any] = {"seeds": list(seeds), "graphs": [], "results_fixed": [], "results_tuned": []}
    original_lat = laterality(ctx.neurons, ctx.edges)
    for (edges_s, report_s), seed in zip(
            shuffle_mod.shuffled_graphs(ctx.neurons, ctx.edges, seeds), seeds):
        info = report_s.as_dict()
        info["laterality_original"] = original_lat
        info["laterality_shuffled"] = laterality(ctx.neurons, edges_s)
        out["graphs"].append(info)
        cache = simulate_gf(ctx, reports, edges_s, f"shuffled{seed}", force=force)
        out["results_fixed"].append(
            run_circuit_model(ctx, cache, f"shuffled_seed{seed}", fixed_readout=fixed_readout))
        out["results_tuned"].append(
            run_circuit_model(ctx, cache, f"shuffled_seed{seed}_tuned"))
    return out


# --------------------------------------------------------------------------- #
# 전체 실행
# --------------------------------------------------------------------------- #
def summary_row(result: Mapping[str, Any]) -> dict[str, Any]:
    row = {
        "model": result["model"],
        "hit": f"{result['n_hit']}/{result['n_approach']}",
        "hit_rate": round(result["hit_rate"], 3),
        "false_alarm": f"{result['n_false_alarm']}/{result['n_non_approach']}",
        "false_alarm_rate": round(result["false_alarm_rate"], 3),
        "lead_median_s": None if result["lead_median_s"] is None else round(result["lead_median_s"], 3),
        "n_lead_defined": result["n_lead_defined"],
        "n_late_trigger": result["n_late_trigger"],
        "n_candidates": result.get("n_candidates"),
        "params": json.dumps(result["params"], ensure_ascii=False),
    }
    for stimulus, info in sorted(result["by_stimulus"].items()):
        row[f"fa_{stimulus}" if not info["is_approach"] else f"hit_{stimulus}"] = \
            f"{info['triggered']}/{info['n']}"
    return row


def run_all(split: str = "dev", *, force: bool = False, out_dir: Path | str | None = None) -> dict[str, Any]:
    started = time.monotonic_ns()
    ctx = load_context(split)
    reports = encode_all(ctx)

    results: list[dict[str, Any]] = [
        run_threshold_baseline(ctx, reports, ttc),
        run_threshold_baseline(ctx, reports, lplc2_functional),
        run_learned(ctx, reports),
    ]
    cache = simulate_gf(ctx, reports, ctx.edges, "connectome", force=force)
    pathb = run_circuit_model(ctx, cache, "connectome_pathB")
    results.append(pathb)

    controls = run_structure_controls(ctx, reports, pathb["params"], force=force)
    results.extend(controls["results_fixed"])

    table = pd.DataFrame([summary_row(r) for r in results])
    payload = {
        "split": split,
        "tuning_budget": TUNING_BUDGET,
        "objective": "[추정] hit_rate - false_alarm_rate, 동률이면 선행시간 중앙값",
        "learned_seeds": list(LEARNED_SEEDS),
        "shuffle_seeds": list(SHUFFLE_SEEDS),
        "n_folds": N_FOLDS,
        "input_mapping_version": ctx.pilot["input_mapping_version"],
        "models": [{k: v for k, v in r.items() if k != "table"} for r in results],
        "structure_controls": {
            "graphs": controls["graphs"],
            "tuned": [{k: v for k, v in r.items() if k != "table"} for r in controls["results_tuned"]],
        },
        "runtime_s": (time.monotonic_ns() - started) / 1e9,
        "note": "[확실] dev에서만 골랐고 val·test는 쓰지 않았다. 합격 판정 없음.",
    }
    out = Path(out_dir or (PROJECT_ROOT / "reports"))
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"model_comparison_{split}.csv", index=False)
    (out / f"model_comparison_{split}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    for result in results:
        result["table"].to_csv(out / "cache" / f"per_clip_{split}_{result['model']}.csv", index=False)
    return {"table": table, "payload": payload, "results": results}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="경로 B·기준선·구조 대조 비교 (dev)")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--force", action="store_true", help="회로 캐시를 다시 계산")
    args = parser.parse_args(argv)
    out = run_all(args.split, force=args.force)
    print(out["table"].to_string(index=False))
    print(f"[compare] runtime {out['payload']['runtime_s']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------------- #
# ROC와 고정 오경보율 비교 (연구설계 5장: "고정 오경보에서 탐지율·동작 선행시간")
# --------------------------------------------------------------------------- #
FIXED_FA_TARGETS = (0.10, 0.20, 0.30)
BOOTSTRAP_DRAWS = 1000

#: [확실] 임계값이 아닌 설정은 D24 재탐색에서 고른 값이다 (`docs/grid_audit.md`,
#: `reports/regrid_search_dev.json`). ROC와 Step 7이 **같은 값**을 써야 하므로 한 곳에 둔다.
ROC_FIXED_SETTINGS: dict[str, dict[str, Any]] = {
    "ttc": {"min_frames": 2},
    "lplc2_functional": {"alpha": 6.0, "min_frames": 2},
    "learned": {"l2": 1e-3},
}

#: [확실] D51: 지속 조건은 **시간**으로도 적어 둔다. 위 `min_frames`는 E0의 60 fps에서
#: 고른 값이고(D24 재탐색), 프레임률이 바뀌면 `min_frames_for()`가 같은 **시간**이 되도록
#: 프레임 수를 다시 구한다. 60 fps에서는 값이 그대로라 기존 결과가 바뀌지 않는다.
TUNED_FPS = 60.0


def min_frames_for(model: str, fps: float) -> int:
    """그 프레임률에서 같은 지속 **시간**을 주는 프레임 수."""
    from src.baselines.common import frames_for_duration

    tuned = int(ROC_FIXED_SETTINGS.get(model, {}).get("min_frames", 2))
    return frames_for_duration(tuned / TUNED_FPS, fps)


def _first_run_index(above: np.ndarray, min_frames: int) -> int | None:
    """`min_frames` 연속으로 참인 첫 위치. 미래를 보지 않는 판정과 같은 규칙."""
    if min_frames <= 1:
        hits = np.flatnonzero(above)
        return int(hits[0]) if len(hits) else None
    kernel = np.ones(int(min_frames), dtype=int)
    run = np.convolve(above.astype(int), kernel, mode="full")[:len(above)]
    hits = np.flatnonzero(run >= int(min_frames))
    return int(hits[0]) if len(hits) else None


def signal_triggers(signals: Mapping[str, tuple[np.ndarray, np.ndarray]],
                    threshold: float, min_frames: int) -> dict[str, float | None]:
    """클립별 (신호, 시각)에서 임계값 하나에 대한 경보 시각."""
    out: dict[str, float | None] = {}
    for clip_id, (signal, times) in signals.items():
        index = _first_run_index(np.asarray(signal, dtype=float) > threshold, min_frames)
        out[clip_id] = None if index is None else float(times[index])
    return out


def mask_blocked(signals: Mapping[str, tuple[np.ndarray, np.ndarray]],
                 blocked: Mapping[str, Sequence[bool]] | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """게이트가 열린 프레임의 신호를 -inf로 덮는다 (GATE_OFF v3 판정 금지, D33).

    경보를 사후에 버리지 않고 신호 자체를 닿을 수 없게 만든다. 그래서 게이트가
    닫힌 뒤에 조건이 다시 서면 **그때** 경보가 나온다.
    """
    if not blocked:
        return dict(signals)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for clip_id, (signal, times) in signals.items():
        values = np.asarray(signal, dtype=float).copy()
        mask = np.asarray(blocked.get(clip_id, []), dtype=bool)
        if mask.size:
            n = min(len(values), len(mask))
            values[:n] = np.where(mask[:n], -np.inf, values[:n])
        out[clip_id] = (values, times)
    return out


def blocked_time_mask(times_ms: np.ndarray, blocked: Sequence[bool] | None,
                      fps: float) -> np.ndarray:
    """ms 격자의 어느 시각이 게이트 프레임 안에 있는지 (GATE_OFF v3, D33)."""
    times = np.asarray(times_ms, dtype=float)
    mask = np.asarray(blocked if blocked is not None else [], dtype=bool)
    if not mask.size:
        return np.zeros(len(times), dtype=bool)
    index = np.clip((times / 1000.0 * float(fps)).astype(int), 0, len(mask) - 1)
    return mask[index]


def window_counts(spikes_ms: np.ndarray, duration_ms: float, window_ms: float,
                  step_ms: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """미끄럼 창 안의 발화 수 (벡터화). readout()과 같은 정의."""
    times = np.arange(0.0, float(duration_ms) + 1e-9, float(step_ms))
    spikes = np.sort(np.asarray(spikes_ms, dtype=float))
    upper = np.searchsorted(spikes, times, side="right")
    lower = np.searchsorted(spikes, times - float(window_ms), side="right")
    return times, (upper - lower)


def circuit_operating_points(
    ctx: Context,
    cache: Mapping[str, Any],
    windows: Sequence[float] = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0),
    on_spikes: Sequence[int] | None = None,
    spike_key: str = "gf_spikes_ms",
    blocked: Mapping[str, Sequence[bool]] | None = None,
) -> list[dict[str, Any]]:
    """판독 격자 전체를 훑어 (오경보율, 적중률) 점을 만든다.

    `spike_key`는 판독 대조 기준선(`ttc_window`)처럼 GF가 아닌 발화열을 같은 판독으로
    채점할 때 바꾼다. 판독 규칙 자체는 모든 모델에 같다.
    """
    counts_by_window: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for window in windows:
        per_clip = {}
        for clip_id in ctx.clip_ids:
            entry = cache["clips"][clip_id]
            times, counts = window_counts(np.asarray(entry[spike_key], dtype=float),
                                          float(entry["duration_ms"]), window)
            if blocked:
                # 게이트가 열린 동안에는 어떤 발화 수로도 경보가 나지 않는다 (D33).
                counts = np.where(
                    blocked_time_mask(times, blocked.get(clip_id), ctx.camera.fps), 0, counts)
            per_clip[clip_id] = (times, counts)
        counts_by_window[window] = per_clip

    points = []
    for window in windows:
        reach = max((int(counts.max()) for _t, counts in counts_by_window[window].values()
                     if len(counts)), default=1)
        grid = on_spikes if on_spikes is not None else range(1, min(reach, 60) + 2)
        for n in grid:
            triggers = {}
            for clip_id, (times, counts) in counts_by_window[window].items():
                index = _first_run_index(counts >= int(n), 1)
                triggers[clip_id] = None if index is None else float(times[index]) / 1000.0
            result = score(ctx, triggers, "circuit", {"window_ms": window, "on_spikes": int(n)})
            points.append(_point(result))
    return points


def clip_scores(signals: Mapping[str, tuple[np.ndarray, np.ndarray]],
                min_frames: int) -> dict[str, float]:
    """클립이 경보를 내는 가장 높은 임계값 = max_i min(signal[i-m+1..i])."""
    out = {}
    for clip_id, (signal, _times) in signals.items():
        values = np.asarray(signal, dtype=float)
        if min_frames <= 1:
            out[clip_id] = float(values.max()) if len(values) else float("-inf")
            continue
        windows = np.lib.stride_tricks.sliding_window_view(values, int(min_frames))
        out[clip_id] = float(windows.min(axis=1).max()) if len(windows) else float("-inf")
    return out


def achievable_thresholds(signals: Mapping[str, tuple[np.ndarray, np.ndarray]],
                          min_frames: int) -> np.ndarray:
    """자료에서 직접 뽑은 임계값 목록. 격자 간격 때문에 작동점을 놓치지 않는다."""
    scores = np.unique(np.asarray(list(clip_scores(signals, min_frames).values()), dtype=float))
    scores = scores[np.isfinite(scores)]
    if not len(scores):
        return np.asarray([0.0])
    below = scores.min() - abs(scores.min()) * 0.1 - 1e-6
    midpoints = (scores[:-1] + scores[1:]) / 2.0 if len(scores) > 1 else np.asarray([])
    return np.unique(np.concatenate([[below], midpoints, [scores.max() + 1e-6]]))


def threshold_operating_points(
    ctx: Context,
    signals: Mapping[str, tuple[np.ndarray, np.ndarray]],
    thresholds: Sequence[float] | None,
    min_frames: int,
    label: str,
) -> list[dict[str, Any]]:
    if thresholds is None:
        thresholds = achievable_thresholds(signals, min_frames)
    points = []
    for threshold in thresholds:
        triggers = signal_triggers(signals, float(threshold), min_frames)
        result = score(ctx, triggers, label, {"threshold": float(threshold), "min_frames": min_frames})
        points.append(_point(result))
    return points


def _point(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "params": result["params"],
        "false_alarm_rate": result["false_alarm_rate"],
        "hit_rate": result["hit_rate"],
        "n_hit": result["n_hit"],
        "n_approach": result["n_approach"],
        "n_false_alarm": result["n_false_alarm"],
        "n_non_approach": result["n_non_approach"],
        "lead_median_s": result["lead_median_s"],
        "n_lead_defined": result["n_lead_defined"],
        "n_late_trigger": result["n_late_trigger"],
        "by_stimulus": result["by_stimulus"],
        "clip_triggered": {r["clip_id"]: bool(r["triggered"]) for _, r in result["table"].iterrows()},
        # 경보가 없으면 열에 NaN이 들어온다(None이 아니다). 넣지 않는 쪽이 안전하다.
        "clip_trigger_time_s": {r["clip_id"]: float(r["trigger_time_s"])
                                for _, r in result["table"].iterrows()
                                if pd.notna(r["trigger_time_s"])},
    }


def bootstrap_hit_rate(ctx: Context, triggered: Mapping[str, bool],
                       draws: int = BOOTSTRAP_DRAWS, seed: int = 20261018) -> dict[str, float]:
    """시나리오 계열(그룹) 단위 군집 부트스트랩 95% 구간 (연구설계 5장)."""
    rng = np.random.default_rng(seed)
    approach = [c for c in ctx.clip_ids if ctx.stimulus_of[c] in APPROACH_STIMULI]
    by_group: dict[str, list[str]] = {}
    for clip_id in approach:
        by_group.setdefault(ctx.group_of[clip_id], []).append(clip_id)
    groups = list(by_group)
    if not groups:
        return {"low": float("nan"), "high": float("nan")}
    values = []
    for _ in range(draws):
        picked = rng.integers(0, len(groups), size=len(groups))
        clips = [c for i in picked for c in by_group[groups[i]]]
        values.append(np.mean([bool(triggered.get(c, False)) for c in clips]))
    return {"low": float(np.quantile(values, 0.025)), "high": float(np.quantile(values, 0.975))}


def at_fixed_false_alarm(
    ctx: Context,
    points: Sequence[Mapping[str, Any]],
    model: str,
    targets: Sequence[float] = FIXED_FA_TARGETS,
    bootstrap: bool = True,
) -> list[dict[str, Any]]:
    """오경보율 상한마다 적중률이 가장 높은 작동점을 고른다.

    상한을 넘지 않는 점이 없으면 적중률을 0으로 적지 않고 `None`으로 남긴다(규칙 5).
    """
    rows = []
    for target in targets:
        allowed = [p for p in points if p["false_alarm_rate"] <= target + 1e-12]
        if not allowed:
            rows.append({"model": model, "fa_target": target, "available": False,
                         "note": f"오경보율 {target:.2f} 이하인 작동점이 격자에 없다"})
            continue
        best = max(allowed, key=lambda p: (p["hit_rate"],
                                           p["lead_median_s"] if p["lead_median_s"] is not None else -1e9))
        row = {
            "model": model, "fa_target": target, "available": True,
            "params": best["params"],
            "hit": f"{best['n_hit']}/{best['n_approach']}",
            "hit_rate": best["hit_rate"],
            "false_alarm": f"{best['n_false_alarm']}/{best['n_non_approach']}",
            "false_alarm_rate": best["false_alarm_rate"],
            "lead_median_s": best["lead_median_s"],
            "n_lead_defined": best["n_lead_defined"],
            "n_late_trigger": best["n_late_trigger"],
            "by_stimulus": best["by_stimulus"],
        }
        if bootstrap:
            ci = bootstrap_hit_rate(ctx, best["clip_triggered"])
            row["hit_rate_ci95"] = [round(ci["low"], 3), round(ci["high"], 3)]
        rows.append(row)
    return rows


def roc_area(points: Sequence[Mapping[str, Any]]) -> float:
    """작동점 집합의 상단 포락선 아래 면적 (사다리꼴). 완전한 ROC가 아니라 요약값이다."""
    best: dict[float, float] = {}
    for p in points:
        fa = round(float(p["false_alarm_rate"]), 4)
        best[fa] = max(best.get(fa, 0.0), float(p["hit_rate"]))
    xs = sorted(best)
    ys = [max(best[x] for x in xs[:i + 1]) for i in range(len(xs))]  # 단조 포락선
    xs = [0.0] + xs + [1.0]
    ys = [0.0] + ys + [max(ys) if ys else 0.0]
    return float(np.trapezoid(ys, xs))


# --------------------------------------------------------------------------- #
# ROC 실행 (연구설계 5장 방식)
# --------------------------------------------------------------------------- #
def baseline_signals(ctx: Context, reports: Mapping[str, Any], module, params: Mapping[str, Any]):
    """모델별 클립 신호 (ROC 스윕용). 임계값 외 설정은 튜닝에서 고른 값으로 고정한다."""
    out = {}
    for clip_id in ctx.clip_ids:
        report = reports[clip_id]
        if module is ttc:
            s = module.signal(report)
            out[clip_id] = (s["inverse_ttc"], s["times_s"])
        else:
            s = module.signal(report, float(params["alpha"]))
            out[clip_id] = (s["eta"], s["times_s"])
    return out


def learned_points(ctx: Context, reports: Mapping[str, Any], l2: float,
                   thresholds: Sequence[float], min_frames: int = 2,
                   blocked: Mapping[str, Sequence[bool]] | None = None) -> dict[str, Any]:
    """시드별 out-of-fold 확률로 ROC를 만들고 시드 평균 점을 돌려준다."""
    features = {cid: learned_model.featurize(reports[cid]) for cid in ctx.clip_ids}
    labels = {cid: _frame_labels(ctx, cid, reports[cid].array("time_s")) for cid in ctx.clip_ids}
    groups = sorted({ctx.group_of[cid] for cid in ctx.clip_ids})

    per_seed_points: list[list[dict[str, Any]]] = []
    for seed in LEARNED_SEEDS:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(groups))
        fold_of_group = {groups[g]: int(k % N_FOLDS) for k, g in enumerate(order)}
        probabilities = {}
        for fold in range(N_FOLDS):
            train_ids = [c for c in ctx.clip_ids if fold_of_group[ctx.group_of[c]] != fold]
            x = np.vstack([features[c] for c in train_ids])
            y = np.concatenate([labels[c] for c in train_ids])
            model = learned_model.fit(x, y, seed=seed, l2=float(l2))
            for clip_id in ctx.clip_ids:
                if fold_of_group[ctx.group_of[clip_id]] == fold:
                    probabilities[clip_id] = (model.probabilities(features[clip_id]),
                                              reports[clip_id].array("time_s"))
        per_seed_points.append(
            threshold_operating_points(ctx, mask_blocked(probabilities, blocked),
                                       thresholds, min_frames, "learned"))

    averaged = []
    for index, threshold in enumerate(thresholds):
        rows = [seed_points[index] for seed_points in per_seed_points]
        best = max(rows, key=lambda p: p["hit_rate"] - p["false_alarm_rate"])
        averaged.append({
            **best,
            "hit_rate": float(np.mean([r["hit_rate"] for r in rows])),
            "false_alarm_rate": float(np.mean([r["false_alarm_rate"] for r in rows])),
            "n_hit": int(round(np.mean([r["n_hit"] for r in rows]))),
            "n_false_alarm": int(round(np.mean([r["n_false_alarm"] for r in rows]))),
            "lead_median_s": float(np.median([r["lead_median_s"] for r in rows
                                              if r["lead_median_s"] is not None]))
            if any(r["lead_median_s"] is not None for r in rows) else None,
            "n_late_trigger": int(round(np.mean([r["n_late_trigger"] for r in rows]))),
            "params": {"l2": float(l2), "threshold": float(threshold), "min_frames": min_frames,
                       "n_seeds": len(LEARNED_SEEDS)},
            "seed_spread_hit_rate": [round(min(r["hit_rate"] for r in rows), 3),
                                     round(max(r["hit_rate"] for r in rows), 3)],
        })
    return {"points": averaged, "per_seed": per_seed_points}


def ttc_window_cache_path(split: str, params: Mapping[str, Any], tag_extra: str = "") -> Path:
    """판독 대조 캐시 경로. `tag_extra`로 자기 움직임 보정 모드를 갈라 둔다."""
    tag = f"h{float(params['half_saturation']):g}_g{float(params['gain']):g}"
    if tag_extra:
        tag = f"{tag}_{str(tag_extra).lower()}"
    return CACHE_DIR / f"ttc_window_{split}_{tag}_{ENCODER_VERSION}.json"


def simulate_ttc_window(ctx: Context, reports: Mapping[str, Any],
                     params: Mapping[str, Any], *, force: bool = False,
                     tag_extra: str = "") -> dict[str, Any]:
    """판독 대조 기준선의 발화를 클립마다 저장한다 (회로 캐시와 같은 자리)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"h{float(params['half_saturation']):g}_g{float(params['gain']):g}"
    path = ttc_window_cache_path(ctx.split, params, tag_extra)
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))

    seed = int(ctx.pilot["seed"])
    out: dict[str, Any] = {"tag": tag, "split": ctx.split, "seed": seed, "params": dict(params),
                           "encoder_version": ENCODER_VERSION, "clips": {}}
    for clip_id in ctx.clip_ids:
        report = reports[clip_id]
        spikes = ttc_window.spike_times_ms(report, params, seed=seed)
        out["clips"][clip_id] = {
            "duration_ms": 1000.0 * report.n_frames / ctx.camera.fps,
            "spikes_ms": [float(t) for t in spikes],
            "n_spikes": int(len(spikes)),
        }
    path.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def ttc_integrator_cache_path(split: str, params: Mapping[str, Any],
                              tag_extra: str = "") -> Path:
    """적분 대조 캐시 경로. `tag_extra`로 자기 움직임 보정 모드를 갈라 둔다."""
    tag = f"h{float(params['half_saturation']):g}"
    if tag_extra:
        tag = f"{tag}_{str(tag_extra).lower()}"
    return CACHE_DIR / f"ttc_integrator_{split}_{tag}_{ENCODER_VERSION}.json"


def simulate_ttc_integrator(ctx: Context, reports: Mapping[str, Any],
                            params: Mapping[str, Any], *, force: bool = False,
                            tag_extra: str = "") -> dict[str, Any]:
    """적분 대조 기준선의 발화를 클립마다 저장한다 (커넥톰 입력 예산으로 적분)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = ttc_integrator_cache_path(ctx.split, params, tag_extra)
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))

    seed = int(ctx.pilot["seed"])
    out: dict[str, Any] = {"tag": f"ttc_integrator_{tag_extra or 'none'}", "split": ctx.split,
                           "seed": seed, "params": dict(params),
                           "encoder_version": ENCODER_VERSION, "clips": {}}
    for clip_id in ctx.clip_ids:
        report = reports[clip_id]
        spikes = ttc_integrator.spike_times_ms(report, params, seed=seed, edges=ctx.edges)
        out["clips"][clip_id] = {
            "duration_ms": 1000.0 * report.n_frames / ctx.camera.fps,
            "spikes_ms": [float(t) for t in spikes],
            "n_spikes": int(len(spikes)),
        }
    path.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def tune_ttc_integrator(ctx: Context, reports: Mapping[str, Any], *,
                        force: bool = False) -> dict[str, Any]:
    """`ttc_window`와 같은 방식·같은 예산으로 입력 후보를 고른다."""
    if len(ttc_integrator.CANDIDATES) != TUNING_BUDGET:
        raise ValueError("적분 대조의 후보 수가 공통 예산과 다르다")
    rows = []
    for params in ttc_integrator.CANDIDATES:
        cache = simulate_ttc_integrator(ctx, reports, params, force=force)
        point = circuit_operating_points(
            ctx, cache, windows=[float(DEFAULT_READOUT["window_ms"])],
            on_spikes=[int(DEFAULT_READOUT["on_spikes"])], spike_key="spikes_ms")[0]
        rows.append({**point, "input_params": dict(params),
                     "n_spikes_total": sum(c["n_spikes"] for c in cache["clips"].values())})
    best = pick_best(rows)
    return {"best": best, "candidates": [{k: v for k, v in r.items()
                                          if k not in ("clip_triggered", "by_stimulus",
                                                       "clip_trigger_time_s")}
                                         for r in rows]}


def tune_ttc_window(ctx: Context, reports: Mapping[str, Any], *,
                 force: bool = False) -> dict[str, Any]:
    """같은 예산(20개)으로 입력 후보를 고른다. 판독은 기본값으로 고정해 비교한다.

    [추정] 회로는 입력 규칙이 설정으로 고정돼 있고 예산을 판독에 쓴다. 적분 대조는
    그 반대로 입력을 고르고 판독은 기본값(`DEFAULT_READOUT`)으로 둔다. 이후 ROC는
    두 모델 모두 판독 격자를 훑는다(연구설계 5장).
    """
    if len(ttc_window.CANDIDATES) != TUNING_BUDGET:
        raise ValueError("판독 대조의 후보 수가 공통 예산과 다르다")
    rows = []
    for params in ttc_window.CANDIDATES:
        cache = simulate_ttc_window(ctx, reports, params, force=force)
        point = circuit_operating_points(
            ctx, cache, windows=[float(DEFAULT_READOUT["window_ms"])],
            on_spikes=[int(DEFAULT_READOUT["on_spikes"])], spike_key="spikes_ms")[0]
        rows.append({**point, "input_params": dict(params),
                     "n_spikes_total": sum(c["n_spikes"] for c in cache["clips"].values())})
    best = pick_best(rows)
    return {"best": best, "candidates": [{k: v for k, v in r.items()
                                          if k not in ("clip_triggered", "by_stimulus")}
                                         for r in rows]}


def plot_roc(curves: Mapping[str, Sequence[Mapping[str, Any]]], path: Path | str,
             title: str = "E0 dev ROC - path B and baselines") -> Path:
    # 글꼴에 한글이 없어 그림 안 글자는 ASCII로 쓴다. 설명은 docs/에 있다.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6.5, 6.0), dpi=150)
    for name, points in curves.items():
        pairs = sorted((p["false_alarm_rate"], p["hit_rate"]) for p in points)
        xs, ys, best = [], [], 0.0
        for fa, hit in pairs:                       # 상단 포락선
            best = max(best, hit)
            xs.append(fa)
            ys.append(best)
        axes.plot([0.0] + xs + [1.0], [0.0] + ys + [max(ys) if ys else 0.0],
                  marker="o", markersize=2.5, linewidth=1.2, label=f"{name} (AUC≈{roc_area(points):.3f})")
    axes.plot([0, 1], [0, 1], color="0.7", linewidth=0.8, linestyle="--", label="chance")
    for target in FIXED_FA_TARGETS:
        axes.axvline(target, color="0.85", linewidth=0.8, zorder=0)
    axes.set_xlabel("false alarm rate (non-approach clips)")
    axes.set_ylabel("hit rate (approach clips)")
    axes.set_title(title, fontsize=10)
    axes.set_xlim(0, 1), axes.set_ylim(0, 1)
    axes.grid(alpha=0.25, linewidth=0.5)
    axes.legend(fontsize=7, loc="lower right")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


def run_roc(split: str = "dev", *, force: bool = False,
            out_dir: Path | str | None = None) -> dict[str, Any]:
    started = time.monotonic_ns()
    ctx = load_context(split)
    reports = encode_all(ctx)
    out = Path(out_dir or (PROJECT_ROOT / "reports"))
    out.mkdir(parents=True, exist_ok=True)

    curves: dict[str, list[dict[str, Any]]] = {}
    # 임계값 외 설정은 같은 예산으로 고른 값 (docs/model_comparison.md 4절)
    # [확실] 임계값 외 설정은 ROC_FIXED_SETTINGS 하나에서 온다 (D24 재탐색).
    fixed = ROC_FIXED_SETTINGS
    ttc_signals = baseline_signals(ctx, reports, ttc, {})
    curves["ttc"] = threshold_operating_points(
        ctx, ttc_signals, None, int(fixed["ttc"]["min_frames"]), "ttc")
    lplc2_signals = baseline_signals(ctx, reports, lplc2_functional,
                                     {"alpha": float(fixed["lplc2_functional"]["alpha"])})
    curves["lplc2_functional"] = threshold_operating_points(
        ctx, lplc2_signals, None, int(fixed["lplc2_functional"]["min_frames"]), "lplc2_functional")
    learned_out = learned_points(ctx, reports, float(fixed["learned"]["l2"]),
                                 np.linspace(0.01, 0.99, 99))
    curves["learned"] = learned_out["points"]

    tuned_integrator = tune_ttc_integrator(ctx, reports, force=force)
    integrator_cache = simulate_ttc_integrator(
        ctx, reports, tuned_integrator["best"]["input_params"], force=False)
    curves["ttc_integrator"] = circuit_operating_points(ctx, integrator_cache,
                                                        spike_key="spikes_ms")

    tuned = tune_ttc_window(ctx, reports, force=force)
    ttc_window_cache = simulate_ttc_window(ctx, reports, tuned["best"]["input_params"], force=False)
    curves["ttc_window"] = circuit_operating_points(ctx, ttc_window_cache, spike_key="spikes_ms")

    cache = simulate_gf(ctx, reports, ctx.edges, "connectome", force=force)
    curves["connectome_pathB"] = circuit_operating_points(ctx, cache)

    fixed_rows: list[dict[str, Any]] = []
    for name, points in curves.items():
        fixed_rows.extend(at_fixed_false_alarm(ctx, points, name))

    table = pd.DataFrame([{k: v for k, v in row.items() if k not in ("by_stimulus", "params")}
                          | {"params": json.dumps(row.get("params", {}), ensure_ascii=False)}
                          for row in fixed_rows])
    table.to_csv(out / f"fixed_fa_{split}.csv", index=False)
    plot_roc(curves, out / f"roc_{split}.png")
    payload = {
        "split": split,
        "encoder_version": ENCODER_VERSION,
        "input_mapping_version": ctx.pilot["input_mapping_version"],
        "fa_targets": list(FIXED_FA_TARGETS),
        "auc_envelope": {name: roc_area(points) for name, points in curves.items()},
        "fixed_fa": fixed_rows,
        "curves": {name: [{k: v for k, v in p.items() if k != "clip_triggered"} for p in points]
                   for name, points in curves.items()},
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "ttc_window_tuning": tuned["candidates"],
        "ttc_window_selected": tuned["best"]["input_params"],
        "ttc_integrator_tuning": tuned_integrator["candidates"],
        "ttc_integrator_selected": tuned_integrator["best"]["input_params"],
        "roc_fixed_settings": ROC_FIXED_SETTINGS,
        "runtime_s": (time.monotonic_ns() - started) / 1e9,
        "note": "[확실] dev 전용. 판정 없음. AUC는 작동점 격자의 상단 포락선 면적이다.",
    }
    (out / f"roc_{split}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return {"curves": curves, "fixed": fixed_rows, "table": table, "payload": payload}
