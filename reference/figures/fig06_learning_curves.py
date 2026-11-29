"""보조 그림 B: 관문 학습 곡선 (회피율·방위 ±). 입력은 results/f3_gate/ 만."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig06_learning_curves"
RUNS = [("f3_gate4_oracle.json", "관문 4차 (이산)", "#9467bd"),
        ("f3_gate6_oracle.json", "관문 6차 (+ 밀집 보상)", "#1f77b4"),
        ("f3_gate7_oracle.json", "관문 7차 (600 it)", "#7f7f7f"),
        ("f3_gate8_oracle.json", "관문 8차 (모방 + 미세조정)", "#2ca02c")]
#: 하한 ⑤ - **같은 절차**(모방 + 600 it)로 돌린 것이라 "절차가 아니라 신호"를 보여 준다
FLOORS = [("f3_gate8_constant_alarm.json", "⑤a 항상 경보 (같은 절차)", "#bbbbbb"),
          ("f3_gate8_constant_silent.json", "⑤b 경보 없음 (같은 절차)", "#888888")]


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    rule = inputs.json("f3_design/f3_rule_baseline.json")
    fig, (ax_total, ax_side) = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True,
                                            layout="constrained")
    drawn = 0
    for name, label, colour in RUNS:
        payload = inputs.json(f"f3_gate/{name}")
        if payload is None or not payload.get("curve"):
            continue
        drawn += 1
        curve = payload["curve"]
        ax_total.plot([p["iteration"] for p in curve],
                      [p["avoid_rate"] for p in curve], color=colour, lw=1.4, label=label)
        plus = [(p["iteration"], p.get("avoid_rate_bearing_plus")) for p in curve
                if p.get("avoid_rate_bearing_plus") is not None]
        minus = [(p["iteration"], p.get("avoid_rate_bearing_minus")) for p in curve
                 if p.get("avoid_rate_bearing_minus") is not None]
        if plus:
            ax_side.plot([i for i, _ in plus], [v for _, v in plus], color=colour,
                         lw=1.2, label=f"{label} · 방위 +")
        if minus:
            ax_side.plot([i for i, _ in minus], [v for _, v in minus], color=colour,
                         lw=1.2, ls="--", label=f"{label} · 방위 −")
    for name, label, colour in FLOORS:
        payload = inputs.json(f"f3_gate/{name}")
        if payload is None or not payload.get("curve"):
            continue
        curve = payload["curve"]
        ax_total.plot([p["iteration"] for p in curve], [p["avoid_rate"] for p in curve],
                      color=colour, lw=1.0, ls="--", label=label)
    if not drawn:
        for ax in (ax_total, ax_side):
            common.pending_panel(ax)
        common.save(fig, NAME, caption="학습 곡선 (결과 대기)", inputs=inputs)
        return 0

    if rule:
        for row in rule.get("rows", []):
            if row.get("policy") == "on_alarm":
                for ax in (ax_total, ax_side):
                    ax.axhline(row["avoid_rate"], color=common.COLOURS["rule"], lw=1.0,
                               ls=":")
                ax_total.text(0, row["avoid_rate"] + 0.02,
                              f"사람 규칙 {row['avoid_rate']:.3f}", fontsize=8,
                              color=common.COLOURS["rule"])
    ax_total.set_xlabel("iteration")
    ax_total.set_ylabel("회피율 (평가, 1에피소드/환경)")
    ax_total.set_title("① 정답 입력의 학습 곡선")
    ax_total.set_ylim(0, 1.05)
    ax_total.legend(fontsize=7, loc="lower right")
    ax_side.set_xlabel("iteration")
    ax_side.set_title("방위 부호별 (실선 + / 파선 −)")
    ax_side.legend(fontsize=6, loc="lower right", ncol=1)
    common.save(fig, NAME,
                caption=("관문별 ① 학습 곡선. 4차는 한쪽 쏠림(실선과 파선이 벌어짐), "
                         "6차에서 좁혀지고, 8차(모방 초기화)에서 둘 다 규칙 수준에 닿는다"),
                inputs=inputs, note="곡선 점은 1에피소드/환경 평가라 ±0.03 흔들린다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
