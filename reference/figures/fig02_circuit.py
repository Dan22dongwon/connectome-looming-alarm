"""그림 ② 회로: LC4·LPLC2 → DN 31개, 좌우 반구. 입력은 results/f2/ 만."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig02_circuit"


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt
    import numpy as np

    inputs = common.Inputs()
    f2 = inputs.json("f2/f2_dn_targets.json")
    manifest = inputs.json("f2/graph_manifest.json")
    if f2 is None:
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        common.pending_panel(ax, "results/f2/f2_dn_targets.json 없음 — 결과 대기")
        common.save(fig, NAME, caption="회로 구조 (결과 대기)", inputs=inputs)
        return 0

    targets = f2["dn_targets"]
    by_type: dict[str, dict] = {}
    for row in targets:
        entry = by_type.setdefault(row["dn_type"], {"syn": 0, "lc4": 0, "lplc2": 0,
                                                    "left": 0, "right": 0, "cells": 0})
        entry["syn"] += row["synapses"]
        entry["lc4"] += row["syn_lc4"]
        entry["lplc2"] += row["syn_lplc2"]
        entry["cells"] += 1
        entry[row["side"]] = entry.get(row["side"], 0) + 1
    order = sorted(by_type, key=lambda k: -by_type[k]["syn"])

    fig, (ax_bar, ax_side) = plt.subplots(
        1, 2, figsize=(7.6, 4.2), gridspec_kw={"width_ratios": [2.6, 1.0]})

    y = np.arange(len(order))
    lc4 = np.array([by_type[k]["lc4"] for k in order], dtype=float)
    lplc2 = np.array([by_type[k]["lplc2"] for k in order], dtype=float)
    ax_bar.barh(y, lc4, color=common.COLOURS["lc4"], label="LC4 시냅스")
    ax_bar.barh(y, lplc2, left=lc4, color=common.COLOURS["lplc2"], label="LPLC2 시냅스")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([f"{k} ({by_type[k]['cells']})" for k in order])
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("시냅스 수 (임계 %d)" % f2["edge_threshold_synapses"])
    ax_bar.set_title("LC4·LPLC2 → 하강 뉴런 (세포 수)")
    ax_bar.legend(loc="lower right")
    for index, key in enumerate(order):
        if key == "DNp01":
            ax_bar.text(by_type[key]["syn"] + 40, index, "GF", va="center", fontsize=8,
                        color="#333333")

    left = sum(1 for row in targets if row["side"] == "left")
    right = sum(1 for row in targets if row["side"] == "right")
    ax_side.bar(["좌", "우"], [left, right], color=["#6baed6", "#fd8d3c"], width=0.55)
    ax_side.set_ylabel("DN 세포 수")
    ax_side.set_title("반구별")
    for x, value in enumerate((left, right)):
        ax_side.text(x, value + 0.3, str(value), ha="center", fontsize=9)

    retained = ""
    if manifest:
        fraction = (manifest.get("retained_input_fraction_outputs") or {}).get("direct")
        if isinstance(fraction, (int, float)):
            retained = f" · DN 입력 중 그래프에 있는 비율 {fraction:.3f}"
    caption = (f"LC4 {f2['n_seed_cells']['LC4']} · LPLC2 {f2['n_seed_cells']['LPLC2']} → "
               f"DN {f2['n_dn_targets']}세포 / {len(order)}유형, 간선 {f2['n_edges_kept']}"
               f"{retained}. 모든 간선은 동측·흥분성이다.")
    fig.suptitle("회로: LC4·LPLC2 → DN (FlyWire v783, 임계 5시냅스)", y=1.02)
    common.save(fig, NAME, caption=caption, inputs=inputs,
                note="수용야 정보가 없어 DN의 시야 위치는 그리지 않는다 (docs/f2_dn_circuit.md 3절)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
