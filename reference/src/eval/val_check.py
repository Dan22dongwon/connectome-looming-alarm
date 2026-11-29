"""val 확인 (사전 등록 D32).

dev에서 내린 결론이 **설정을 하나도 바꾸지 않은 상태**에서 다른 분할에도 서는지
한 번 본다. 성능을 올리려는 재튜닝이 아니다 — 이 파일에는 후보를 고르는 코드가
없고(`tests/test_val_check.py`가 검사한다), 모든 설정은 dev 산출물에서 읽어 온다.

주 작동점은 **dev에서 고른 작동점을 val에 그대로 적용한 것**이고, val에서 상한을
다시 맞춘 작동점은 참고로 함께 적는다. 판정 규칙은 D32에 실행 전에 적어 두었다:

    부호가 dev와 같고 95 % 구간이 0을 포함하지 않으면 **유지**,
    구간이 0을 포함하면 **불확정**, 부호가 dev와 반대면 **불일치**.

test 분할은 열지 않는다 (CLAUDE.md 규칙 11).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.eval import compare, ego_factor, step7
from src.eval.e0 import APPROACH_STIMULI, PROJECT_ROOT

#: 최소 범위 (D32). NONE 모드로 돌리는 네 모델.
MODELS: tuple[str, ...] = ("ttc_window", "ttc_integrator", "connectome",
                           "connectome_lc4_output_block")

#: 추가로 돌리는 (모델, 모드) - 보정 방향을 보기 위한 한 칸 (D32).
EXTRA_MODE_RUNS: tuple[tuple[str, str], ...] = (("connectome", "FUSED"),)

#: 주 상한. 나머지 두 상한(0.10/0.30)은 참고로 함께 적는다.
PRIMARY_FA = 0.20

BOOTSTRAP_DRAWS = compare.BOOTSTRAP_DRAWS
SEED = 20261019

#: (모델, 모드) -> (dev 산출물 파일, 그 파일 안의 모델 이름)
DEV_SOURCES: dict[tuple[str, str], tuple[str, str]] = {
    ("ttc_window", "NONE"): ("roc_dev.json", "ttc_window"),
    ("ttc_integrator", "NONE"): ("roc_dev.json", "ttc_integrator"),
    ("connectome", "NONE"): ("roc_dev.json", "connectome_pathB"),
    ("connectome_lc4_output_block", "NONE"): ("ablations_dev.json", "lc4_output_block"),
    ("connectome", "FUSED"): ("step7_dev.json", "connectome|FUSED"),
}

#: AUC 포락선은 주 비교(`roc_dev.json`)의 이름을 쓴다.
DEV_AUC_KEYS: dict[str, str] = {"ttc_window": "ttc_window", "ttc_integrator": "ttc_integrator",
                                "connectome": "connectome_pathB"}

#: 네 비교와 **dev 방향** (D32에 실행 전에 기록한 값).
COMPARISONS: tuple[dict[str, Any], ...] = (
    {"id": "①", "kind": "hit_rate", "a": ("ttc_window", "NONE"), "b": ("connectome", "NONE"),
     "fa_target": PRIMARY_FA, "stimuli": None, "dev_delta": 0.236,
     "label": "ttc_window − connectome, FA≤0.20 적중률"},
    {"id": "②", "kind": "hit_rate", "a": ("connectome_lc4_output_block", "NONE"),
     "b": ("connectome", "NONE"), "fa_target": PRIMARY_FA, "stimuli": None, "dev_delta": 0.278,
     "label": "connectome −LC4 − intact, FA≤0.20 적중률"},
    {"id": "③", "kind": "auc", "a": ("ttc_integrator", "NONE"), "b": ("ttc_window", "NONE"),
     "fa_target": None, "stimuli": None, "dev_delta": 0.023,
     "label": "ttc_integrator − ttc_window, AUC 포락선"},
    {"id": "④", "kind": "hit_rate", "a": ("connectome", "FUSED"), "b": ("connectome", "NONE"),
     "fa_target": PRIMARY_FA, "stimuli": ("rotation_with_approach",), "dev_delta": -0.380,
     "label": "connectome FUSED − NONE, 회전 중 접근 적중률 (FA≤0.20)"},
)


# --------------------------------------------------------------------------- #
# 판정 규칙 (D32)
# --------------------------------------------------------------------------- #
def verdict(dev_delta: float, val_delta: float, ci: Sequence[float]) -> str:
    """사전 등록한 세 갈래 판정. 성능 판정이 아니라 **방향 일치** 판정이다."""
    low, high = float(ci[0]), float(ci[1])
    if float(val_delta) == 0.0:
        return "불확정"
    if np.sign(float(val_delta)) != np.sign(float(dev_delta)):
        return "불일치"
    if low <= 0.0 <= high:
        return "불확정"
    return "유지"


# --------------------------------------------------------------------------- #
# dev에서 동결한 값 (재튜닝 금지)
# --------------------------------------------------------------------------- #
def _dev_payload(name: str, reports_dir: Path | str | None = None) -> dict[str, Any]:
    path = Path(reports_dir or (PROJECT_ROOT / "reports")) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없다. dev 산출물 없이는 val 설정을 동결할 수 없다")
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_settings(reports_dir: Path | str | None = None) -> dict[str, Any]:
    """val에 쓰는 설정 전부. 출처는 dev 산출물 하나뿐이다."""
    payload = _dev_payload("roc_dev.json", reports_dir)
    recorded = payload.get("roc_fixed_settings")
    if recorded != compare.ROC_FIXED_SETTINGS:
        raise ValueError("dev 기록과 현재 ROC_FIXED_SETTINGS가 다르다 - val을 돌리기 전에 맞춰라")
    window = dict(payload["ttc_window_selected"])
    integrator = dict(payload["ttc_integrator_selected"])
    if float(window["half_saturation"]) == 4.0:
        raise ValueError("half_saturation 4.0은 옛 격자의 경계값이다 (D24 금지)")
    return {"ttc_window": window, "ttc_integrator": integrator,
            "roc_fixed_settings": recorded,
            "source": "reports/roc_dev.json",
            "encoder_version": payload.get("encoder_version"),
            "input_mapping_version": payload.get("input_mapping_version")}


def dev_operating_point(model: str, mode: str, fa_target: float,
                        reports_dir: Path | str | None = None) -> dict[str, Any]:
    """dev가 그 상한에서 고른 작동점. val에서 다시 고르지 않는다."""
    name, key = DEV_SOURCES[(model, mode)]
    payload = _dev_payload(name, reports_dir)
    for row in payload["fixed_fa"]:
        if str(row.get("model")) != key or not row.get("available"):
            continue
        if abs(float(row["fa_target"]) - float(fa_target)) < 1e-9:
            return dict(row["params"])
    raise KeyError(f"dev 작동점이 없다: {model}|{mode} FA≤{fa_target}")


def _dev_fixed_row(model: str, mode: str, fa_target: float,
                   reports_dir: Path | str | None = None) -> dict[str, Any]:
    name, key = DEV_SOURCES[(model, mode)]
    payload = _dev_payload(name, reports_dir)
    for row in payload["fixed_fa"]:
        if (str(row.get("model")) == key and row.get("available")
                and abs(float(row["fa_target"]) - float(fa_target)) < 1e-9):
            return row
    raise KeyError(f"dev 행이 없다: {model}|{mode} FA≤{fa_target}")


def _ratio(text: str) -> float:
    hit, total = str(text).split("/")
    return float(hit) / float(total)


def dev_hit_rate(model: str, mode: str, fa_target: float, stimuli: Sequence[str] | None,
                 reports_dir: Path | str | None = None) -> float:
    if stimuli is None:
        return float(_dev_fixed_row(model, mode, fa_target, reports_dir)["hit_rate"])
    condition = step7.condition_of(stimuli[0])
    if any(step7.condition_of(s) != condition for s in stimuli):
        raise ValueError("한 조건에 속하는 자극만 묶을 수 있다")
    payload = _dev_payload("step7_dev.json", reports_dir)
    entry = payload["conditions"][f"{model}|{mode}|{float(fa_target):.2f}"][condition]
    return _ratio(entry["hit"])


def dev_delta(comparison: Mapping[str, Any], reports_dir: Path | str | None = None) -> float:
    """dev 산출물에서 그 비교의 차이를 다시 계산한다 (사전 등록 숫자와 맞추기 위해)."""
    if comparison["kind"] == "auc":
        envelope = _dev_payload("roc_dev.json", reports_dir)["auc_envelope"]
        return (float(envelope[DEV_AUC_KEYS[comparison["a"][0]]])
                - float(envelope[DEV_AUC_KEYS[comparison["b"][0]]]))
    a, b = comparison["a"], comparison["b"]
    return (dev_hit_rate(a[0], a[1], comparison["fa_target"], comparison["stimuli"], reports_dir)
            - dev_hit_rate(b[0], b[1], comparison["fa_target"], comparison["stimuli"], reports_dir))


# --------------------------------------------------------------------------- #
# 쌍체 차이의 군집 부트스트랩 (연구설계 5장 방식, 차이에 적용)
# --------------------------------------------------------------------------- #
def _groups(ctx: compare.Context, clips: Sequence[str]) -> dict[str, list[str]]:
    by_group: dict[str, list[str]] = {}
    for clip_id in clips:
        by_group.setdefault(ctx.group_of[clip_id], []).append(clip_id)
    return by_group


def bootstrap_delta(ctx: compare.Context, triggered_a: Mapping[str, bool],
                    triggered_b: Mapping[str, bool], *,
                    stimuli: Sequence[str] | None = None,
                    draws: int = BOOTSTRAP_DRAWS, seed: int = SEED) -> dict[str, Any]:
    """같은 클립에 대한 두 모델의 적중률 차이와 그 95 % 구간.

    채점되지 않은 클립은 경보 없음으로 세고 분모에 남긴다 (규칙 5).
    """
    wanted = tuple(stimuli) if stimuli is not None else tuple(APPROACH_STIMULI)
    clips = [c for c in ctx.clip_ids if ctx.stimulus_of[c] in wanted]
    not_scored = [c for c in clips if c not in triggered_a or c not in triggered_b]
    a = np.array([bool(triggered_a.get(c, False)) for c in clips], dtype=float)
    b = np.array([bool(triggered_b.get(c, False)) for c in clips], dtype=float)
    out = {"n_clips": len(clips), "n_not_scored": len(not_scored),
           "not_scored_clips": sorted(not_scored),
           "rate_a": float(a.mean()) if len(a) else float("nan"),
           "rate_b": float(b.mean()) if len(b) else float("nan"),
           "n_a": int(a.sum()), "n_b": int(b.sum())}
    if not len(clips):
        return out | {"delta": float("nan"), "low": float("nan"), "high": float("nan"), "draws": 0}
    index = {c: i for i, c in enumerate(clips)}
    by_group = _groups(ctx, clips)
    groups = list(by_group)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        picked = rng.integers(0, len(groups), size=len(groups))
        rows = [index[c] for g in picked for c in by_group[groups[g]]]
        values.append(float(a[rows].mean() - b[rows].mean()))
    return out | {"delta": float(a.mean() - b.mean()),
                  "low": float(np.quantile(values, 0.025)),
                  "high": float(np.quantile(values, 0.975)), "draws": int(draws)}


# --------------------------------------------------------------------------- #
# AUC 포락선 차이
# --------------------------------------------------------------------------- #
def _trigger_matrix(ctx: compare.Context, points: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.array([[bool(p["clip_triggered"].get(c, False)) for c in ctx.clip_ids]
                     for p in points], dtype=float)


def _area(fa: np.ndarray, hit: np.ndarray) -> float:
    """`compare.roc_area`와 같은 정의(상단 포락선 아래 면적)를 배열로 계산한다."""
    xs, inverse = np.unique(np.round(np.asarray(fa, dtype=float), 4), return_inverse=True)
    ys = np.zeros(len(xs))
    np.maximum.at(ys, inverse, np.asarray(hit, dtype=float))
    ys = np.maximum.accumulate(ys)
    xs = np.concatenate(([0.0], xs, [1.0]))
    ys = np.concatenate(([0.0], ys, [ys.max() if len(ys) else 0.0]))
    return float(np.trapezoid(ys, xs))


def points_with_rates(ctx: compare.Context, points: Sequence[Mapping[str, Any]],
                      weights: np.ndarray | None = None) -> list[dict[str, Any]]:
    """클립 집합(또는 부트스트랩 가중치)에서 작동점의 적중률·오경보율을 다시 센다."""
    matrix = _trigger_matrix(ctx, points)
    approach = np.array([ctx.stimulus_of[c] in APPROACH_STIMULI for c in ctx.clip_ids])
    w = np.ones(len(ctx.clip_ids)) if weights is None else np.asarray(weights, dtype=float)
    n_app, n_non = w[approach].sum(), w[~approach].sum()
    hit = matrix[:, approach] @ w[approach] / max(n_app, 1e-12)
    fa = matrix[:, ~approach] @ w[~approach] / max(n_non, 1e-12)
    return [{"false_alarm_rate": float(f), "hit_rate": float(h)} for f, h in zip(fa, hit)]


def auc_of(ctx: compare.Context, points: Sequence[Mapping[str, Any]],
           weights: np.ndarray | None = None) -> float:
    rows = points_with_rates(ctx, points, weights)
    return _area(np.array([r["false_alarm_rate"] for r in rows]),
                 np.array([r["hit_rate"] for r in rows]))


def auc_bootstrap_delta(ctx: compare.Context, points_a: Sequence[Mapping[str, Any]],
                        points_b: Sequence[Mapping[str, Any]], *,
                        draws: int = BOOTSTRAP_DRAWS, seed: int = SEED) -> dict[str, Any]:
    """두 모델의 AUC 차이와 그 95 % 구간. 군집(시나리오 계열) 단위로 다시 뽑는다."""
    by_group = _groups(ctx, ctx.clip_ids)
    groups = list(by_group)
    index = {c: i for i, c in enumerate(ctx.clip_ids)}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        picked = rng.integers(0, len(groups), size=len(groups))
        weights = np.zeros(len(ctx.clip_ids))
        for g in picked:
            for clip_id in by_group[groups[g]]:
                weights[index[clip_id]] += 1.0
        values.append(auc_of(ctx, points_a, weights) - auc_of(ctx, points_b, weights))
    auc_a, auc_b = auc_of(ctx, points_a), auc_of(ctx, points_b)
    return {"auc_a": auc_a, "auc_b": auc_b, "delta": auc_a - auc_b,
            "low": float(np.quantile(values, 0.025)),
            "high": float(np.quantile(values, 0.975)), "draws": int(draws)}


# --------------------------------------------------------------------------- #
# val 실행
# --------------------------------------------------------------------------- #
def evaluate(ctx: compare.Context, reports: Mapping[str, Any], model: str, mode: str,
             frozen: Mapping[str, Any], *, params: Mapping[str, Any] | None = None,
             force: bool = False) -> list[dict[str, Any]]:
    """`params`가 없으면 판독 격자 전체, 있으면 그 작동점 하나만."""
    kwargs: dict[str, Any] = ({} if params is None
                              else {"windows": [float(params["window_ms"])],
                                    "on_spikes": [int(params["on_spikes"])]})
    if model == "ttc_window":
        cache = compare.simulate_ttc_window(ctx, reports, frozen["ttc_window"], force=force,
                                            tag_extra=ego_factor.mode_tag(mode))
        return compare.circuit_operating_points(ctx, cache, spike_key="spikes_ms", **kwargs)
    if model == "ttc_integrator":
        cache = compare.simulate_ttc_integrator(ctx, reports, frozen["ttc_integrator"],
                                                force=force, tag_extra=ego_factor.mode_tag(mode))
        return compare.circuit_operating_points(ctx, cache, spike_key="spikes_ms", **kwargs)
    if model in ("connectome", "connectome_lc4_output_block"):
        tag = ego_factor.cache_tag(mode)
        interventions = None
        if model.endswith("lc4_output_block"):
            tag = f"{tag}_lc4_block"
            interventions = {"OUTPUT_BLOCK": step7._lc4_cells(ctx)}
        cache = compare.simulate_gf(ctx, reports, ctx.edges, tag,
                                    interventions=interventions, force=force)
        return compare.circuit_operating_points(ctx, cache, **kwargs)
    raise KeyError(f"val 확인 범위에 없는 모델: {model!r}")


def run(split: str = "val", *, force: bool = False, draws: int = BOOTSTRAP_DRAWS,
        out_dir: Path | str | None = None,
        reports_dir: Path | str | None = None) -> dict[str, Any]:
    if str(split) == "test":
        raise PermissionError("test 분할은 열지 않는다 (CLAUDE.md 규칙 11)")
    started = time.monotonic_ns()
    frozen = frozen_settings(reports_dir)
    ctx = compare.load_context(split)
    out = Path(out_dir or (PROJECT_ROOT / "reports"))
    out.mkdir(parents=True, exist_ok=True)

    runs = [(m, "NONE") for m in MODELS] + list(EXTRA_MODE_RUNS)
    modes = sorted({mode for _model, mode in runs})
    reports_by_mode = {mode: ego_factor.encode_split(ctx, mode) for mode in modes}

    rows: list[dict[str, Any]] = []
    frozen_points: dict[tuple[str, str, float], dict[str, Any]] = {}
    grid_points: dict[tuple[str, str], list[dict[str, Any]]] = {}
    auc: dict[str, float] = {}

    for model, mode in runs:
        reports = reports_by_mode[mode]
        points = evaluate(ctx, reports, model, mode, frozen, force=force)
        grid_points[(model, mode)] = points
        auc[f"{model}|{mode}"] = compare.roc_area(points)
        # 참고: val에서 상한을 다시 맞춘 작동점
        for row in compare.at_fixed_false_alarm(ctx, points, f"{model}|{mode}"):
            rows.append(row | {"model_name": model, "ego_mode": mode,
                               "operating_point": "val_recalibrated"})
        # 주: dev가 고른 작동점을 그대로 적용
        for target in compare.FIXED_FA_TARGETS:
            params = dev_operating_point(model, mode, target, reports_dir)
            point = evaluate(ctx, reports, model, mode, frozen, params=params, force=force)[0]
            frozen_points[(model, mode, round(float(target), 2))] = point
            ci = compare.bootstrap_hit_rate(ctx, point["clip_triggered"], draws=draws)
            rows.append({
                "model": f"{model}|{mode}", "model_name": model, "ego_mode": mode,
                "operating_point": "dev_frozen", "fa_target": target, "available": True,
                "params": params, "hit": f"{point['n_hit']}/{point['n_approach']}",
                "hit_rate": point["hit_rate"],
                "false_alarm": f"{point['n_false_alarm']}/{point['n_non_approach']}",
                "false_alarm_rate": point["false_alarm_rate"],
                "lead_median_s": point["lead_median_s"],
                "n_lead_defined": point["n_lead_defined"],
                "n_late_trigger": point["n_late_trigger"],
                "by_stimulus": point["by_stimulus"],
                "hit_rate_ci95": [round(ci["low"], 3), round(ci["high"], 3)],
                "conditions": step7.condition_breakdown(ctx, point["clip_triggered"],
                                                        point.get("clip_trigger_time_s")),
            })

    comparisons = []
    for spec in COMPARISONS:
        entry = {"id": spec["id"], "label": spec["label"], "kind": spec["kind"],
                 "dev_delta_preregistered": spec["dev_delta"],
                 "dev_delta_recomputed": dev_delta(spec, reports_dir)}
        if spec["kind"] == "auc":
            stat = auc_bootstrap_delta(ctx, grid_points[spec["a"]], grid_points[spec["b"]],
                                       draws=draws)
        else:
            key_a = (spec["a"][0], spec["a"][1], round(float(spec["fa_target"]), 2))
            key_b = (spec["b"][0], spec["b"][1], round(float(spec["fa_target"]), 2))
            stat = bootstrap_delta(ctx, frozen_points[key_a]["clip_triggered"],
                                   frozen_points[key_b]["clip_triggered"],
                                   stimuli=spec["stimuli"], draws=draws)
        entry |= stat
        entry["verdict"] = verdict(spec["dev_delta"], stat["delta"], (stat["low"], stat["high"]))
        comparisons.append(entry)

    table = pd.DataFrame([{k: v for k, v in row.items()
                           if k not in ("by_stimulus", "params", "conditions")}
                          | {"params": json.dumps(row.get("params", {}), ensure_ascii=False)}
                          for row in rows])
    table.to_csv(out / f"val_check_{split}.csv", index=False)
    payload = {
        "split": split,
        "scope": {"models": list(MODELS), "extra_mode_runs": [list(x) for x in EXTRA_MODE_RUNS],
                  "primary_fa": PRIMARY_FA},
        "pre_registration": "D32 (docs/decisions.md)",
        "frozen_settings": frozen,
        "encoder_version": compare.ENCODER_VERSION,
        "input_mapping_version": ctx.pilot["input_mapping_version"],
        "n_clips": len(ctx.clip_ids),
        "n_approach": sum(1 for c in ctx.clip_ids if ctx.stimulus_of[c] in APPROACH_STIMULI),
        "auc_envelope": auc,
        "fixed_fa": rows,
        "comparisons": comparisons,
        "bootstrap_draws": draws,
        "bootstrap_seed": SEED,
        "runtime_s": (time.monotonic_ns() - started) / 1e9,
        "note": "[확실] 설정은 dev에서 동결했고 val에서 아무것도 다시 고르지 않았다. "
                "test 분할은 열지 않았다. 판정은 방향 일치 판정이며 합격 판정이 아니다.",
    }
    (out / f"val_check_{split}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return {"table": table, "payload": payload}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="val 확인 (사전 등록 D32)")
    parser.add_argument("--split", default="val")
    parser.add_argument("--force", action="store_true", help="회로 캐시를 다시 계산")
    args = parser.parse_args(argv)
    out = run(args.split, force=args.force)
    for entry in out["payload"]["comparisons"]:
        print(f"{entry['id']} {entry['label']}: dev {entry['dev_delta_recomputed']:+.3f} "
              f"-> val {entry['delta']:+.3f} "
              f"[{entry['low']:+.3f}, {entry['high']:+.3f}] = {entry['verdict']}")
    print(f"[val_check] runtime {out['payload']['runtime_s']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
