"""그림 ① 구조도: 자극 → 인코더 → 입력 규칙 → 회로 → 판독 → 상위층 → 하위 제어기.

숫자는 모두 results/ 에서 읽는다 (예시 숫자를 적지 않는다, 규칙 6).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig01_architecture"
BOXES = [
    ("카메라\n(머리, 50 fps)", "#eef3f8"),
    ("인코더 v3\n시간 배경 + 상단 55행", "#eef3f8"),
    ("입력 규칙\ne0_feature_rate_v1", "#eef3f8"),
    ("회로 (LIF)\n{cells}세포 · {edges}간선", "#dce9f5"),
    ("판독\nDN 창 발화 → 경보·방향", "#dce9f5"),
    ("상위층 (학습)\n{actions} 행동", "#e8f5e9"),
    ("하위 제어기\n동결 (D84)", "#f3f3f3"),
]


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    inputs = common.Inputs()
    manifest = inputs.json("f2/graph_manifest.json")
    cells = edges = "결과 대기"
    if manifest:
        rule = (manifest.get("selection_rule") or {}).get("output_selection") or {}
        graphs = (manifest.get("extraction") or {}).get("graphs") or []
        primary = [g for g in graphs
                   if g.get("graph") == "direct" and g.get("threshold")
                   == (manifest.get("edge_threshold") or {}).get("primary")]
        if primary:
            cells, edges = primary[0]["n_neurons"], primary[0]["n_edges"]
        elif rule:
            cells = rule.get("n_output_neurons", "결과 대기")

    fig, ax = plt.subplots(figsize=(10.6, 2.6))
    ax.set_xlim(0, len(BOXES))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for index, (label, colour) in enumerate(BOXES):
        text = label.format(cells=cells, edges=edges, actions="{정지, 좌, 우}")
        ax.add_patch(FancyBboxPatch((index + 0.06, 0.28), 0.88, 0.46,
                                    boxstyle="round,pad=0.02", linewidth=0.8,
                                    edgecolor="#88909a", facecolor=colour))
        ax.text(index + 0.5, 0.51, text, ha="center", va="center", fontsize=6.8)
        if index:
            ax.add_patch(FancyArrowPatch((index - 0.02, 0.51), (index + 0.04, 0.51),
                                         arrowstyle="-|>", mutation_scale=9,
                                         color="#555555", lw=0.9))
    ax.text(len(BOXES) / 2, 0.08,
            "공 위치·조준점은 보상 계산에만 쓰고 관측에는 넣지 않는다 (규칙 3)",
            ha="center", fontsize=7.5, color="#666666")
    ax.text(len(BOXES) / 2, 0.92, "F-3 폐루프 구조 (학습은 상위층만)", ha="center",
            fontsize=9)
    common.save(fig, NAME,
                caption=("자극에서 하위 제어기까지의 신호 흐름. 숫자는 "
                         "results/f2/graph_manifest.json 에서 읽었다"),
                inputs=inputs,
                note="하위 제어기는 D84 체크포인트로 동결, 상위층만 학습한다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
