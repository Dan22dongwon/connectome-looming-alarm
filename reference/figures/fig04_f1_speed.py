"""그림 ④ F-1 속도별 한계: 오라클 타이밍에서 동작별 회피율. 입력은 results/f1/ 만."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig04_f1_speed"
ACTIONS = {"none": "명령 없음", "A": "횡걸음 (A)", "C": "전진 (C)", "D": "후진 (D)"}
COLOUR = {"none": "#999999", "A": common.COLOURS["rule"], "C": "#ff7f0e", "D": "#9467bd"}


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt
    import numpy as np

    inputs = common.Inputs()
    head = inputs.json("f1/f1_dir_headframe.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.6), sharey=True)
    if head is None:
        for ax in axes:
            common.pending_panel(ax)
        common.save(fig, NAME, caption="F-1 속도별 한계 (결과 대기)", inputs=inputs)
        return 0

    rows = head["rows"]
    speeds = sorted({row["speed_m_s"] for row in rows})
    bearings = sorted({row["bearing_deg"] for row in rows})
    actions = [a for a in ACTIONS if any(row["action"] == a for row in rows)]

    for ax, speed in zip(axes, speeds):
        width = 0.8 / max(1, len(actions))
        for index, action in enumerate(actions):
            values, labels = [], []
            for bearing in bearings:
                picked = [row for row in rows
                          if row["speed_m_s"] == speed and row["action"] == action
                          and row["bearing_deg"] == bearing]
                if not picked:
                    continue
                total = sum(row["n_envs"] for row in picked)
                hit = sum(row["n_hit"] for row in picked)
                values.append(1.0 - hit / total if total else np.nan)
                labels.append(f"{bearing:+.0f}°")
            x = np.arange(len(values)) + index * width - 0.4 + width / 2
            ax.bar(x, values, width=width, color=COLOUR.get(action, "#333333"),
                   label=ACTIONS[action] if ax is axes[0] else None)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_title(f"{speed:.0f} m/s")
        ax.set_xlabel("방위 (머리 기준)")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("회피율 (오라클 타이밍)")
    axes[0].legend(loc="upper left", ncol=2)

    setup = head.get("setup", {})
    lead = setup.get("f3", {}).get("lead_s") if isinstance(setup.get("f3"), dict) else None
    common.save(fig, NAME,
                caption=("F-1: 정답 신호(발사 전 0.4 s)로 동작을 미리 시작했을 때의 "
                         "회피율. 10 m/s에서는 횡걸음만 듣고 전진은 전혀 피하지 못한다"),
                inputs=inputs,
                note=f"선행 {lead} s · 조준은 머리 기준 (D103·D106)" if lead else
                     "조준은 머리 기준 (D103·D106)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
