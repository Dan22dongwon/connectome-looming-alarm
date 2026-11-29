"""그림 ⑯ 1차 심사 뒤의 비교: 네 축을 **같은 공**에서 (P0-2 · P0-4).

무엇을 그리는가 `[확실]`: ⑥(원래 GF 배선)을 기준으로, 같은 `(env_id, episode_index)`
에서 같은 공을 본 팔들의 **회피율 · 방향 정확도 · 경보 선행 · 헛경보**를 나란히
그린다. 회피율만 보면 "⑧은 그냥 나쁘다"로 끝나는데, 네 축을 함께 보면 **⑧이 좌우는
더 잘 알고 헛경보도 적으면서 시점만 늦다**는 것이 보인다 — 그것이 P0-2의 요지다.

읽는 규칙 `[확실]`:
- 왼쪽 칸의 가로선은 ⑥의 값이다. 막대가 그 선보다 낮으면 그 축에서 ⑥보다 못하다.
- 아직 돌지 않은 팔은 **그리지 않고** "결과 대기"로 적는다 (규칙 6).
- 방향 정확도·선행은 **경보가 켜진 공**만, 헛경보는 **공 없는 에피소드**가 분모다.

다섯째 칸 `[확실]`: 네 축 옆에 **효과 크기**(⑥ − 팔의 짝 칸 평균)와 **신뢰구간**을
함께 그린다. 구간의 종류가 줄마다 다르므로 색으로 구별한다 — 실현이 하나인 팔은
**공 단위** 부트스트랩 구간, 실현이 다섯인 (g)는 **실현 단위** t 구간(자유도 4)이다.
(g)만 테두리를 둘러 **신규 입력량 보존 대조군**임을 기존 비교군과 구분한다.

입력: results/p0/new_arms_table.json · results/p0/comparison_table.json (재계산 없음)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig16_p0_axes"
#: 그리는 순서와 이름. (g)는 다섯 실현을 한 묶음으로 평균해 그린다.
ORDER = [
    ("engineered", "④ η 함수\n(커넥톰 없음)"),
    ("camera_side", "⑧ 좌우 전용\n(커넥톰 없음)"),
    ("circuit_hemi_gf_s4", "반구 보존 섞기\n(좌우 지킴)"),
    ("circuit_keepw_gf_s2", "가중치 보존 섞기\n(좌우 깸)"),
    ("circuit_shuffled_gf_s3", "전역 섞기\n(좌우+가중치)"),
]
GFIO = [f"circuit_gfio_gf_s{s}" for s in (1, 2, 3, 4, 5)]
AXES = [("dodge", "회피율", None),
        ("direction_accuracy", "방향 정확도\n(경보 켠 공)", None),
        ("lead_median_s", "경보 선행 중앙값 (s)", None),
        ("false_alarm_rate", "헛경보율\n(공 없는 에피소드)", None)]
#: 효과 크기 칸에서 (g)의 구간은 실현 단위 t 구간을 쓴다 (공 단위 구간이 없다)
GFIO_CI_SOURCE = ("p0/comparison_table.json", "gfio", "realisation_t_ci95")


def main() -> int:
    import numpy as np

    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    payload = inputs.json("p0/new_arms_table.json")
    if payload is None:
        fig, ax = plt.subplots(figsize=(6, 3))
        common.pending_panel(ax, "results/p0/new_arms_table.json 없음")
        common.save(fig, NAME, caption="P0 네 축 비교 (결과 대기)", inputs=inputs)
        return 0
    arms = payload["arms"]

    rows, gfio_done = [], [a for a in GFIO if arms.get(a, {}).get("status") == "완료"]
    for key, label in ORDER:
        rec = arms.get(key) or {}
        if rec.get("status") != "완료":
            continue
        rows.append((label, rec["pooled_arm"], rec["pooled_reference"],
                     rec["paired_cell_mean"], rec["paired_ci95"]))
    if gfio_done:
        #: 다섯 실현의 **평균**을 하나의 막대로 (실현 폭은 캡션에 적는다)
        def mean_of(field):
            vals = [arms[a]["pooled_arm"][field] for a in gfio_done
                    if arms[a]["pooled_arm"].get(field) is not None]
            return float(np.mean(vals)) if vals else None
        pooled = {f: mean_of(f) for f, _, _ in AXES}
        reference = arms[gfio_done[0]]["pooled_reference"]
        diffs = [arms[a]["paired_cell_mean"] for a in gfio_done]
        #: 구간은 **표를 만드는 스크립트가 센 실현 단위 t 구간**을 읽어 온다
        table = inputs.json(GFIO_CI_SOURCE[0])
        gfio_ci = None
        if table is not None:
            row = next((r for r in table.get("rows", [])
                        if r.get("key") == GFIO_CI_SOURCE[1]), None)
            if row is not None:
                gfio_ci = row.get(GFIO_CI_SOURCE[2])
        rows.append((f"(g) 입력량 보존\n좌우 교차 ({len(gfio_done)}실현 평균)",
                     pooled, reference, float(np.mean(diffs)), gfio_ci))

    fig, axs = plt.subplots(1, 5, figsize=(17.0, 4.6), layout="constrained")
    colour = {"④ η": "#4878a8", "⑧ 좌": "#c0702a"}
    for ax, (field, title, _) in zip(axs[:4], AXES):
        labels = [r[0] for r in rows]
        values = [r[1].get(field) for r in rows]
        refs = [r[2].get(field) for r in rows]
        xs = np.arange(len(rows))
        bars = []
        for i, value in enumerate(values):
            face = "#4878a8" if "커넥톰 없음" in labels[i] else "#7a7a7a"
            if "(g)" in labels[i]:
                face = "#2f8f5b"
            bars.append(ax.bar(xs[i], 0 if value is None else value, width=0.62,
                               color=face, edgecolor="none"))
        #: ⑥의 값은 팔마다 짝 묶음이 달라 조금씩 다르다 - **각 막대 위에** 눈금으로 둔다
        for i, ref in enumerate(refs):
            if ref is None:
                continue
            ax.plot([xs[i] - 0.34, xs[i] + 0.34], [ref, ref], color="#111111",
                    linewidth=1.4, solid_capstyle="butt", zorder=3)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=5.2)
        ax.set_ylim(0, max([v for v in values + refs if v is not None] + [0.01]) * 1.22)
        for i, value in enumerate(values):
            if value is None:
                continue
            ax.text(xs[i], value, f"{value:g}", ha="center", va="bottom", fontsize=6.5)
    #: 다섯째 칸 - 효과 크기와 구간 (구간의 종류를 색으로 구별한다)
    ax = axs[4]
    labels = [r[0] for r in rows]
    xs = np.arange(len(rows))
    for i, (label, _pooled, _ref, diff, ci) in enumerate(rows):
        is_gfio = "(g)" in label
        face = "#2f8f5b" if is_gfio else ("#4878a8" if "커넥톰 없음" in label
                                         else "#7a7a7a")
        ax.bar(xs[i], diff, width=0.62, color=face, edgecolor=
               ("#17432c" if is_gfio else "none"), linewidth=1.6 if is_gfio else 0)
        if ci is not None:
            lo, hi = float(ci[0]), float(ci[1])
            ax.plot([xs[i], xs[i]], [lo, hi],
                    color="#17432c" if is_gfio else "#111111",
                    linewidth=2.0 if is_gfio else 1.2, solid_capstyle="butt",
                    zorder=4)
            for end in (lo, hi):
                ax.plot([xs[i] - 0.13, xs[i] + 0.13], [end, end],
                        color="#17432c" if is_gfio else "#111111",
                        linewidth=2.0 if is_gfio else 1.2, zorder=4)
    ax.axhline(0.0, color="#111111", linewidth=0.9, linestyle=(0, (4, 3)))
    ax.set_title("효과 크기 ⑥ − 팔\n(짝 칸 평균 · 95 %)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=5.2)
    diffs_all = [r[3] for r in rows]
    ci_all = [v for r in rows if r[4] is not None for v in (r[4][0], r[4][1])]
    span = diffs_all + ci_all + [0.0]
    pad = (max(span) - min(span)) * 0.18 + 0.01
    ax.set_ylim(min(span) - pad, max(span) + pad)
    for i, diff in enumerate(diffs_all):
        ax.text(xs[i], diff, f"{diff:+.4f}", ha="center",
                va="bottom" if diff >= 0 else "top", fontsize=6.5)
    axs[0].set_ylabel("값")
    handles = [plt.Line2D([0], [0], color="#111111", linewidth=1.4,
                          label="⑥ 원래 GF 배선 (같은 공)"),
               plt.Rectangle((0, 0), 1, 1, color="#4878a8", label="커넥톰을 쓰지 않는 팔"),
               plt.Rectangle((0, 0), 1, 1, color="#7a7a7a", label="섞은 배선"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#2f8f5b",
                             edgecolor="#17432c", linewidth=1.6,
                             label="신규: 입력량 보존 교차 (구간은 실현 단위 t)")]
    fig.legend(handles=handles, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.10))


    missing = [a for a in GFIO if a not in gfio_done]
    note = ("[확실] 왼쪽 네 칸: 막대는 그 팔, 검은 눈금은 **그 팔과 같은 공을 본** "
            "⑥의 값이다. 방향 정확도·선행은 경보가 켜진 공이 분모이고 헛경보는 공 "
            "없는 에피소드가 분모다. 오른쪽 칸: 효과 크기는 짝 **칸 평균**(D311 "
            "가중)이고 양수면 ⑥이 더 피한다 — 구간은 실현이 하나인 팔은 **공 단위** "
            "부트스트랩, 테두리를 두른 (g)는 **실현 단위** t 구간(자유도 4)이며 "
            "0을 포함한다. 두 구간은 폭의 뜻이 달라 서로 비교하지 않는다. 재계산 없음")
    if missing:
        note += f" · 결과 대기: {', '.join(missing)}"
        inputs.missing.append(f"(g) 실현 {len(missing)}개 폐루프 결과 대기")
    common.save(fig, NAME, caption=(
        "1차 심사 뒤의 비교 — 같은 공에서 잰 네 축과 효과 크기. ⑧ 좌우 전용 "
        "기준선은 좌우를 ⑥보다 더 정확히 알고 헛경보도 적지만 경보가 늦고 회피율이 "
        "낮다. 신규 대조군 (g)는 GF 입력 합을 정확히 보존하며 좌우를 교차시킨 "
        "것으로, 방향 정확도가 크게 떨어지는데도 회피율은 조금만 내려가고 효과 "
        "크기의 실현 단위 구간이 0을 포함한다."),
        inputs=inputs, note=note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
