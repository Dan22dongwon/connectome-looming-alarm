"""제거 실험 (연구설계 5장 "인과적 기여를 확인하는 제거 실험").

    [추정] LC4 제거, LPLC2 제거, 억제 입력 제거, 연결 수 균등화, 같은 차수의 연결
    재배치, 자기 움직임 보정 제거를 수행한다. 세포 제거 효과는 같은 수의 임의 세포
    제거 및 총 입력량을 맞춘 대조와 비교한다. 제거 방식은 출력 차단과 발화 억제를
    구분한다. (연구설계 5장)

여기서는 **OUTPUT_BLOCK**(나가는 시냅스만 0)으로 통일한다. 기술문서 4장이 주
제거 실험에 한 방식을 사전 고정하라고 하고, E0 설정의 `extensions.circuit.intervention`
이 이미 OUTPUT_BLOCK이다.

- `lc4_output_block` / `lplc2_output_block`: 해당 세포의 출력 차단
- `degree_equalized`: 간선 시냅스 수를 모두 평균값으로 (총합 보존, 차수 불변)
- `random_cells_seed*`: LC4와 **같은 수**의 입력 세포를 무작위로 출력 차단 (시드 5개)
- `input_matched_seed*`: 제거된 시냅스 **총량**이 LC4와 같아지도록 무작위 출력 차단

억제 입력 제거와 같은 차수의 연결 재배치는 여기에 없다. 전자는 현재 그래프에
억제 간선이 0개라 정의되지 않고, 후자는 `docs/model_comparison.md` 5절에서
"현재 direct 그래프에서는 식별 불가"로 결론 냈다.

보고는 경로 B와 같은 고정 오경보율(0.10/0.20/0.30)에서 한다. 판정은 하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.eval import compare
from src.eval.e0 import PROJECT_ROOT

RANDOM_SEEDS = (101, 102, 103, 104, 105)


def _cells(neurons: pd.DataFrame, cell_type: str) -> list[str]:
    return [str(x) for x in neurons.loc[neurons["cell_type"] == cell_type, "neuron_id"]]


def _synapses_from(edges: pd.DataFrame, cells: Sequence[str]) -> int:
    mask = edges["pre_id"].astype(str).isin(set(cells))
    return int(edges.loc[mask, "synapse_count"].sum())


def degree_equalized_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """간선마다 같은 시냅스 수. 총합은 보존하고 차수는 건드리지 않는다."""
    out = edges.copy()
    total = float(out["synapse_count"].sum())
    out["synapse_count"] = total / len(out)
    out["inclusion_reason"] = "degree_equalized_control"
    return out


def random_cell_block(neurons: pd.DataFrame, edges: pd.DataFrame, n_cells: int,
                      seed: int, exclude_types: Sequence[str] = ("DNp01",)) -> list[str]:
    """입력 세포 중 n_cells개를 무작위로 고른다 (출력 차단 대상)."""
    pool = [str(x) for x in neurons.loc[~neurons["cell_type"].isin(exclude_types), "neuron_id"]]
    rng = np.random.default_rng(int(seed))
    return [pool[i] for i in rng.permutation(len(pool))[:int(n_cells)]]


def input_matched_block(neurons: pd.DataFrame, edges: pd.DataFrame, target_synapses: int,
                        seed: int, exclude_types: Sequence[str] = ("DNp01",)) -> dict[str, Any]:
    """제거되는 시냅스 총량이 `target_synapses`에 가장 가까워지도록 세포를 고른다."""
    synapses_of = (edges.groupby(edges["pre_id"].astype(str))["synapse_count"].sum().to_dict())
    pool = [str(x) for x in neurons.loc[~neurons["cell_type"].isin(exclude_types), "neuron_id"]]
    rng = np.random.default_rng(int(seed))
    order = [pool[i] for i in rng.permutation(len(pool))]
    picked, total = [], 0
    for cell in order:
        weight = int(synapses_of.get(cell, 0))
        if weight == 0:
            continue
        if total + weight > target_synapses and picked:
            continue
        picked.append(cell)
        total += weight
        if total >= target_synapses:
            break
    return {"cells": picked, "synapses_removed": total, "target": int(target_synapses)}


def build_variants(neurons: pd.DataFrame, edges: pd.DataFrame) -> list[dict[str, Any]]:
    lc4 = _cells(neurons, "LC4")
    lplc2 = _cells(neurons, "LPLC2")
    lc4_synapses = _synapses_from(edges, lc4)

    variants: list[dict[str, Any]] = [
        {"name": "intact", "edges": edges, "interventions": None,
         "cells_blocked": 0, "synapses_removed": 0},
        {"name": "lc4_output_block", "edges": edges, "interventions": {"OUTPUT_BLOCK": lc4},
         "cells_blocked": len(lc4), "synapses_removed": lc4_synapses},
        {"name": "lplc2_output_block", "edges": edges, "interventions": {"OUTPUT_BLOCK": lplc2},
         "cells_blocked": len(lplc2), "synapses_removed": _synapses_from(edges, lplc2)},
        {"name": "degree_equalized", "edges": degree_equalized_edges(edges), "interventions": None,
         "cells_blocked": 0, "synapses_removed": 0},
    ]
    for seed in RANDOM_SEEDS:
        cells = random_cell_block(neurons, edges, len(lc4), seed)
        variants.append({"name": f"random_cells_seed{seed}", "edges": edges,
                         "interventions": {"OUTPUT_BLOCK": cells},
                         "cells_blocked": len(cells),
                         "synapses_removed": _synapses_from(edges, cells)})
    for seed in RANDOM_SEEDS:
        matched = input_matched_block(neurons, edges, lc4_synapses, seed)
        variants.append({"name": f"input_matched_seed{seed}", "edges": edges,
                         "interventions": {"OUTPUT_BLOCK": matched["cells"]},
                         "cells_blocked": len(matched["cells"]),
                         "synapses_removed": matched["synapses_removed"]})
    return variants


def run(split: str = "dev", *, force: bool = False,
        out_dir: Path | str | None = None) -> dict[str, Any]:
    started = time.monotonic_ns()
    ctx = compare.load_context(split)
    reports = compare.encode_all(ctx)
    out = Path(out_dir or (PROJECT_ROOT / "reports"))
    out.mkdir(parents=True, exist_ok=True)

    variants = build_variants(ctx.neurons, ctx.edges)
    rows: list[dict[str, Any]] = []
    curves: dict[str, list[dict[str, Any]]] = {}
    details: list[dict[str, Any]] = []

    for variant in variants:
        tag = "connectome" if variant["name"] == "intact" else f"ablation_{variant['name']}"
        cache = compare.simulate_gf(ctx, reports, variant["edges"], tag,
                                    interventions=variant["interventions"], force=force)
        points = compare.circuit_operating_points(ctx, cache)
        curves[variant["name"]] = points
        gf_rates = [entry["rates_hz"].get("DNp01", float("nan"))
                    for entry in cache["clips"].values()]
        details.append({
            "name": variant["name"],
            "cells_blocked": variant["cells_blocked"],
            "synapses_removed": variant["synapses_removed"],
            "gf_rate_hz_median": float(np.median(gf_rates)),
            "gf_spikes_total": int(sum(len(e["gf_spikes_ms"]) for e in cache["clips"].values())),
            "auc_envelope": compare.roc_area(points),
        })
        for row in compare.at_fixed_false_alarm(ctx, points, variant["name"]):
            rows.append(row)

    table = pd.DataFrame([{k: v for k, v in row.items() if k not in ("by_stimulus", "params")}
                          | {"params": json.dumps(row.get("params", {}), ensure_ascii=False)}
                          for row in rows])
    table.to_csv(out / f"ablations_{split}.csv", index=False)
    compare.plot_roc(curves, out / f"ablations_roc_{split}.png",
                     title="E0 dev - ablations (OUTPUT_BLOCK)")
    payload = {
        "split": split,
        "intervention": "OUTPUT_BLOCK",
        "encoder_version": compare.ENCODER_VERSION,
        "fa_targets": list(compare.FIXED_FA_TARGETS),
        "variants": details,
        "fixed_fa": rows,
        "random_seeds": list(RANDOM_SEEDS),
        "runtime_s": (time.monotonic_ns() - started) / 1e9,
        "note": "[확실] dev 전용, 판정 없음. 억제 입력 제거는 억제 간선이 0개라 정의되지 않는다.",
    }
    (out / f"ablations_{split}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return {"table": table, "payload": payload, "curves": curves}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="제거 실험 (OUTPUT_BLOCK, dev)")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.split, force=args.force)
    print(result["table"].to_string(index=False))
    print(f"[ablations] runtime {result['payload']['runtime_s']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
