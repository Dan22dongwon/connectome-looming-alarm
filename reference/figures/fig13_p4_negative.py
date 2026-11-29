"""보조 그림 A: P-4 부정적 결과 (버티기 자세는 넘어짐을 줄이지 못했다).

입력은 results/f3_design/f3_p1_fine.json 과 docs/p4_oracle.md 의 수치가 담긴 결과
파일이다. P-4 원본 결과 파일이 results/ 에 없으면 "결과 대기"로 둔다.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig13_p4_negative"


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    judge = inputs.json("f3_design/p4_judge.json")
    explore = inputs.json("f3_design/p4_explore.json")
    p4 = judge
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    if p4 is None:
        common.pending_panel(
            ax, "P-4 결과 파일이 results/ 에 없다 — 결과 대기\n"
                "(수치는 docs/p4_oracle.md · D57 에 기록되어 있다)")
        ax.set_title("P-4: PREPARE 자세의 효과 — 결과 대기")
        common.save(fig, NAME,
                    caption="P-4 부정적 결과 자리 — 결과 파일을 results/ 로 옮긴 뒤 채운다",
                    inputs=inputs,
                    note="문서에는 수치가 있으나 결과 파일이 reports/ 밖에 없다. 규칙 6에 따라 그림에 손으로 적지 않는다")
        return 0
    rows = p4.get("rows") or []
    if isinstance(rows, dict):
        rows = [rows]
    # 방위 × PREPARE 유무로 넘어짐 비율을 센다 (n_fell / n_scored)
    labels, values, colours = [], [], []
    for row in rows:
        if not isinstance(row, dict) or not row.get("n_scored"):
            continue
        candidate = row.get("candidate") or "없음"
        bearing = row.get("bearing_deg")
        labels.append(f"{bearing:+.0f}°\n{candidate}")
        values.append(row["n_fell"] / row["n_scored"])
        colours.append("#999999" if candidate in ("없음", "none", None)
                       else common.COLOURS["circuit_pattern"])
    if not values:
        common.pending_panel(ax, "P-4 결과 파일의 형식이 예상과 달라 비워 둔다 — 결과 대기")
        common.save(fig, NAME, caption="P-4 부정적 결과 — 결과 대기", inputs=inputs,
                    note="results/f3_design/p4_judge.json 의 키 이름을 확인해야 한다")
        return 0
    ax.bar(range(len(values)), values, color=colours, width=0.6)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=20, fontsize=7)
    ax.set_ylabel("넘어짐 비율")
    ax.set_title("P-4: 버티기 자세는 넘어짐을 줄이지 못했다 (판정 단계)")
    common.save(fig, NAME,
                caption=("P-4 판정 단계(시드 B)의 조건별 넘어짐 비율. 사전 등록 기준"
                         "(감소 + 구간 비중첩)을 만족하지 못했다 (D57)"),
                inputs=inputs,
                note="탐색(약한 외력) 결과는 results/f3_design/p4_explore.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
