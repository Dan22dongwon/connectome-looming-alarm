"""그림 ⑰ P0-5 경보 × 방향 2 × 2 (D399).

무엇을 그리는가 `[확실]`: 왼쪽은 네 칸의 회피율(칸 평균, 95 % 부트스트랩)을 2 × 2
자리에 그대로 놓은 것이고, 오른쪽은 등록된 세 효과 — 경보 축 교체 · 방향 축 교체 ·
상호작용 — 와 그 구간이다. 구간이 0선을 걸치면 **결정적이지 않다**는 뜻이고 효과가
없다는 뜻이 아니다(D399 판정 규칙).

읽는 규칙 `[확실]`:
- 네 칸은 **같은 공**에서 잰다 — 네 팔이 모두 본 에피소드만 쓴다.
- 신규 팔(X2 · X3)은 테두리를 둘러 기존 팔(⑥ · ⑧)과 구분한다.
- 효과 칸의 막대는 **칸 평균**(판정 7칸 같은 무게, D311)이다.

입력: results/p0/p0_5_factorial.json (재계산 없음)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig17_p0_5_factorial"
#: (자리, 열쇠, 딱지, 신규인가) — 2 × 2 자리는 (행, 열) = (경보, 방향)
GRID = [((0, 0), "gf_gf", "⑥\n경보 GF · 방향 GF", False),
        ((0, 1), "gf_side", "X2\n경보 GF · 방향 좌우", True),
        ((1, 0), "side_gf", "X3\n경보 좌우 · 방향 GF", True),
        ((1, 1), "side_side", "⑧\n경보 좌우 · 방향 좌우", False)]
EFFECTS = [("alarm_effect", "경보 축 교체\n((⑥+X2) − (X3+⑧))/2"),
           ("direction_effect", "방향 축 교체\n((⑥+X3) − (X2+⑧))/2"),
           ("interaction", "상호작용\n(⑥−X2) − (X3−⑧)")]


def main() -> int:
    import numpy as np

    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    payload = inputs.json("p0/p0_5_factorial.json")
    if payload is None or payload.get("status") == "PENDING":
        fig, ax = plt.subplots(figsize=(6, 3))
        common.pending_panel(ax, "P0-5 교차 팔 폐루프 결과 대기")
        inputs.missing.append("P0-5 교차 팔(X2 · X3) 폐루프 결과 대기")
        common.save(fig, NAME, caption="경보 × 방향 2 × 2 (결과 대기)", inputs=inputs)
        return 0

    arms, effects = payload["arms"], payload["effects"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6),
                            gridspec_kw={"width_ratios": [1.25, 1.0]})

    #: 왼쪽 - 2 × 2 자리 그대로. x축은 방향 축, 색은 경보 축이다.
    ax = axs[0]
    width = 0.38
    colour = {"GF": "#2f6f9f", "좌우": "#c0702a"}
    for (row, col), key, label, is_new in GRID:
        arm = arms[key]
        x = col + (-width / 2 if row == 0 else width / 2)
        lo, hi = arm["cell_mean_ci95"]
        ax.bar(x, arm["cell_mean_dodge"], width=width,
               color=colour[arm["alarm_from"]],
               edgecolor="#111111" if is_new else "none",
               linewidth=1.8 if is_new else 0,
               hatch="//" if is_new else None)
        ax.plot([x, x], [lo, hi], color="#111111", linewidth=1.3, zorder=4)
        for end in (lo, hi):
            ax.plot([x - 0.07, x + 0.07], [end, end], color="#111111",
                    linewidth=1.3, zorder=4)
        ax.text(x, hi, f"{arm['cell_mean_dodge']:.3f}", ha="center", va="bottom",
                fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["방향 = GF", "방향 = 좌우 전용"])
    ax.set_ylabel("회피율 (판정 7칸 평균)")
    ax.set_title("네 칸을 같은 공에서")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour["GF"], label="경보 = GF"),
               plt.Rectangle((0, 0), 1, 1, color=colour["좌우"],
                             label="경보 = 좌우 전용"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#dddddd",
                             edgecolor="#111111", linewidth=1.8, hatch="//",
                             label="신규 팔 (X2 · X3)")]
    ax.legend(handles=handles, fontsize=7, loc="upper right", framealpha=0.9)

    #: 오른쪽 - 등록된 세 효과
    ax = axs[1]
    xs = np.arange(len(EFFECTS))
    for i, (key, _label) in enumerate(EFFECTS):
        row = effects[key]
        lo, hi = row["ci95"]
        decisive = bool(row["excludes_zero"])
        ax.bar(xs[i], row["cell_mean"], width=0.55,
               color="#3b7a57" if decisive else "#9a9a9a",
               edgecolor="#17432c" if decisive else "#555555", linewidth=1.2)
        ax.plot([xs[i], xs[i]], [lo, hi], color="#111111", linewidth=1.4, zorder=4)
        for end in (lo, hi):
            ax.plot([xs[i] - 0.1, xs[i] + 0.1], [end, end], color="#111111",
                    linewidth=1.4, zorder=4)
        ax.text(xs[i], hi, f"{row['cell_mean']:+.4f}", ha="center", va="bottom",
                fontsize=7)
    ax.axhline(0.0, color="#111111", linewidth=0.9, linestyle=(0, (4, 3)))
    ax.set_xticks(xs)
    ax.set_xticklabels([label for _key, label in EFFECTS], fontsize=7.5)
    ax.set_title("등록된 세 효과 (칸 평균 · 95 %)")
    ax.set_ylabel("회피율 차이")
    spans = [v for key, _l in EFFECTS for v in
             (effects[key]["ci95"][0], effects[key]["ci95"][1],
              effects[key]["cell_mean"])] + [0.0]
    pad = (max(spans) - min(spans)) * 0.2 + 0.005
    ax.set_ylim(min(spans) - pad, max(spans) + pad)
    fig.tight_layout()

    note = ("[확실] 네 칸은 네 팔이 **모두 같은 공**을 본 에피소드에서 잰다. 구간은 칸 "
            "안에서 공을 짝으로 재표집한 부트스트랩 95 %이고, 효과는 판정 7칸의 칸 "
            "평균(D311 가중)이다. **구간이 0선을 걸치면 결정적이지 않다는 뜻이고 "
            "효과가 없다는 뜻이 아니다**(D399). 회색 막대가 그런 칸이다. 신호를 "
            "바꾸면 경보 분포뿐 아니라 그 뒤의 로봇 상태도 달라지므로 칸 차이를 "
            "인과로 읽지 않는다. 재계산 없음")
    common.save(fig, NAME, caption=(
        "경보 × 방향 2 × 2 — ⑥·⑧은 기존 실행, X2·X3는 이번 회차에 같은 공에서 새로 "
        "돌린 교차 팔이다. 두 판독을 같은 프레임에서 함께 돌리고 경보와 쪽만 "
        "바꿔 넣었다(재생이 아니다)."), inputs=inputs, note=note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
